# src/mist/sim.py - Complete simulation code with proper water tracking
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SimulationState:
    """Container for all simulation state variables"""
    T: np.ndarray  # Temperature field
    T_prev: np.ndarray  # Previous temperature
    u: np.ndarray  # X-velocity
    v: np.ndarray  # Y-velocity
    mist_density: np.ndarray  # Mist concentration
    Q_fire: np.ndarray  # Fire heat source
    Q_cooling: np.ndarray  # Cooling from mist
    Q_prev: np.ndarray  # Previous heat source
    
    # Control system state
    integral_error: float = 0.0
    previous_error: float = 0.0
    control_output: float = 0.0
    
    # Water tracking
    water_used: float = 0.0  # Total water consumed in liters
    flow_rate: float = 0.0   # Current flow rate in ml/s

def initialize_simulation(config: Dict[str, Any]) -> SimulationState:
    """Initialize all simulation arrays and state"""
    
    # Debug: Check config structure
    logger.info(f"Initializing with config keys: {list(config.keys())}")
    
    try:
        # Grid parameters
        grid = config['grid']
        logger.info(f"Grid config type: {type(grid)}, content: {grid}")
        
        nx = grid['nx']
        ny = grid['ny']
        logger.info(f"Grid dimensions: {nx}x{ny}")
        
        # Physics parameters
        physics = config['physics']
        ambient_temp = physics['ambient_temp']
        logger.info(f"Ambient temperature: {ambient_temp}")
        
    except KeyError as e:
        logger.error(f"Error accessing config in initialization: {e}")
        logger.error(f"Config structure: {config}")
        raise
    
    # Initialize temperature field
    T = np.full((ny, nx), ambient_temp, dtype=np.float64)
    T_prev = T.copy()
    
    # Initialize velocity fields
    u = np.zeros((ny, nx), dtype=np.float64)
    v = np.zeros((ny, nx), dtype=np.float64)
    
    # Initialize mist field
    mist_density = np.zeros((ny, nx), dtype=np.float64)
    
    # Initialize heat sources
    Q_fire = np.zeros((ny, nx), dtype=np.float64)
    Q_cooling = np.zeros((ny, nx), dtype=np.float64)
    Q_prev = np.zeros((ny, nx), dtype=np.float64)
    
    # Initialize fire source
    fire_config = config['fire']
    fire_location = fire_config['location']
    fire_intensity = fire_config['intensity']
    
    dx = grid['dx']
    dy = grid['dy']
    
    # Convert fire location to grid coordinates
    fire_i = int(fire_location[0] / dx)
    fire_j = int(fire_location[1] / dy)
    
    # Add fire source with concentrated gaussian distribution
    fire_radius = 1.0  # Radius in grid cells
    for i in range(max(0, fire_i-3), min(nx, fire_i+4)):
        for j in range(max(0, fire_j-3), min(ny, fire_j+4)):
            distance = np.sqrt((i - fire_i)**2 + (j - fire_j)**2)
            if distance <= fire_radius * 2:
                intensity = fire_intensity * np.exp(-(distance / fire_radius)**2)
                Q_fire[j, i] = intensity  # Note: arrays indexed as [y, x]
    
    logger.info(f"Fire initialized at grid ({fire_i}, {fire_j}) with max intensity {fire_intensity} W/m²")
    
    return SimulationState(
        T=T, T_prev=T_prev, u=u, v=v, mist_density=mist_density,
        Q_fire=Q_fire, Q_cooling=Q_cooling, Q_prev=Q_prev,
        integral_error=0.0, previous_error=0.0, control_output=0.0,
        water_used=0.0, flow_rate=0.0
    )

def apply_diffusion(T: np.ndarray, alpha: float, dt: float, dx: float, dy: float) -> np.ndarray:
    """Apply thermal diffusion using explicit finite differences"""
    T_new = T.copy()
    
    # Interior points - 2nd order central differences
    T_new[1:-1, 1:-1] = (T[1:-1, 1:-1] + 
                         alpha * dt * ((T[1:-1, 2:] - 2*T[1:-1, 1:-1] + T[1:-1, :-2]) / dx**2 +
                                      (T[2:, 1:-1] - 2*T[1:-1, 1:-1] + T[:-2, 1:-1]) / dy**2))
    
    # Boundary conditions (Neumann - zero gradient)
    T_new[0, :] = T_new[1, :]      # Bottom
    T_new[-1, :] = T_new[-2, :]    # Top  
    T_new[:, 0] = T_new[:, 1]      # Left
    T_new[:, -1] = T_new[:, -2]    # Right
    
    return T_new

def update_temperature(state: SimulationState, config: Dict[str, Any], step: int = 0):
    """Update temperature field using heat equation with sources"""
    physics = config['physics']
    grid = config['grid']
    dt = config['simulation']['dt']
    dx = grid['dx']
    dy = grid['dy']
    
    # Reset cooling array
    state.Q_cooling.fill(0.0)
    
    # Total heat source with minimal smoothing to preserve fire intensity
    alpha_smooth = 0.1  # Much less smoothing
    total_Q = alpha_smooth * state.Q_prev + (1 - alpha_smooth) * (state.Q_fire - state.Q_cooling)
    state.Q_prev[:] = total_Q
    
    # Apply thermal diffusion first
    state.T = apply_diffusion(state.T, physics['thermal_diffusivity'], dt, dx, dy)
    
    # Add heat sources (convert W/m² to K/s)
    rho_cp = physics['density'] * physics['specific_heat']
    heat_rate = dt * total_Q / rho_cp
    
    state.T += heat_rate
    
    # Ensure finite values and reasonable bounds
    state.T = np.clip(state.T, physics['ambient_temp'], 1000.0)
    
    # Check for any non-finite values
    if not np.all(np.isfinite(state.T)):
        logger.error("Non-finite values detected in temperature field!")
        state.T = np.nan_to_num(state.T, nan=physics['ambient_temp'])

def update_control_system(state: SimulationState, config: Dict[str, Any]) -> float:
    """Update PI controller and return flow rate"""
    control_config = config['control']
    
    # Current temperature (maximum in domain)
    current_temp = state.T.max()
    
    # Control error
    error = current_temp - control_config['setpoint']
    
    # PI controller
    proportional = control_config['kp'] * error
    
    # Update integral with anti-windup
    if abs(state.control_output) < control_config['max_output']:
        state.integral_error += error * config['simulation']['dt']
    
    integral = control_config['ki'] * state.integral_error
    
    # Control output (flow rate in ml/s)
    state.control_output = proportional + integral
    
    # Clamp output to physical limits
    flow_rate = np.clip(state.control_output, 0.0, control_config['max_output'])
    
    # Store for state tracking
    state.flow_rate = flow_rate
    
    return flow_rate

def update_mist_field(state: SimulationState, config: Dict[str, Any], flow_rate: float):
    """Update mist density and distribution"""
    if flow_rate <= 0:
        return
    
    # Get nozzle configuration
    nozzle_config = config['nozzles']
    grid = config['grid']
    dt = config['simulation']['dt']
    dx = grid['dx']
    dy = grid['dy']
    
    # Add mist at nozzle locations
    for nozzle_pos in nozzle_config['positions']:
        # Convert to grid coordinates
        i = int(nozzle_pos[0] / dx)
        j = int(nozzle_pos[1] / dy)
        
        # Ensure within bounds
        if 0 <= i < grid['nx'] and 0 <= j < grid['ny']:
            # Add mist density (proportional to flow rate)
            mist_radius = 2  # Grid cells
            
            for ii in range(max(0, i-mist_radius), min(grid['nx'], i+mist_radius+1)):
                for jj in range(max(0, j-mist_radius), min(grid['ny'], j+mist_radius+1)):
                    distance = np.sqrt((ii - i)**2 + (jj - j)**2)
                    if distance <= mist_radius:
                        # Gaussian distribution
                        density_factor = np.exp(-(distance / mist_radius)**2)
                        state.mist_density[jj, ii] += flow_rate * density_factor * dt * 0.001

def apply_mist_cooling(state: SimulationState, config: Dict[str, Any], flow_rate: float, step: int = 0):
    """Apply cooling from mist droplets and track water consumption"""
    if flow_rate <= 0:
        return
    
    # Get configuration
    droplet_config = config['droplets']
    physics = config['physics']
    grid = config['grid']
    dt = config['simulation']['dt']
    dx = grid['dx']
    dy = grid['dy']
    
    # Droplet properties
    droplet_temp = droplet_config['temp_initial']  # K
    water_density = droplet_config['density']  # kg/m³
    
    # Heat capacity of water
    cp_water = 4180  # J/(kg·K) - specific heat of water
    latent_heat = 2.26e6  # J/kg - latent heat of vaporization
    
    # Convert flow rate to volume per second per nozzle
    flow_volume_per_nozzle = (flow_rate * 1e-6) / len(config['nozzles']['positions'])  # ml/s to m³/s per nozzle
    
    # Track total water consumption this step
    total_water_this_step = 0.0
    
    # Apply cooling at each nozzle location
    for nozzle_pos in config['nozzles']['positions']:
        # Convert to grid coordinates
        i = int(nozzle_pos[0] / dx)
        j = int(nozzle_pos[1] / dy)
        
        # Ensure within bounds
        if 0 <= i < grid['nx'] and 0 <= j < grid['ny']:
            
            # Cooling region radius
            cooling_radius = 0.4  # meters
            cooling_cells = int(cooling_radius / dx)
            
            # Apply cooling in a region around the nozzle
            for ii in range(max(0, i-cooling_cells), min(grid['nx'], i+cooling_cells)):
                for jj in range(max(0, j-cooling_cells), min(grid['ny'], j+cooling_cells)):
                    # Distance from nozzle center
                    dist_x = (ii * dx) - nozzle_pos[0]
                    dist_y = (jj * dy) - nozzle_pos[1]
                    distance = np.sqrt(dist_x**2 + dist_y**2)
                    
                    if distance <= cooling_radius:
                        # Gaussian distribution of droplets
                        droplet_density_factor = np.exp(-(distance / cooling_radius)**2)
                        
                        # Current temperature at this cell
                        cell_temp = state.T[jj, ii]
                        
                        if cell_temp > droplet_temp:
                            # Temperature difference
                            delta_temp = cell_temp - droplet_temp
                            
                            # Mass of water delivered to this cell this timestep
                            cell_water_mass = flow_volume_per_nozzle * water_density * droplet_density_factor * dt
                            
                            # Sensible heat removal (heating droplets to local temperature)
                            max_sensible_temp_rise = min(delta_temp, 80.0)  # Limit to 80K rise
                            sensible_cooling = cell_water_mass * cp_water * max_sensible_temp_rise
                            
                            # Evaporative cooling (if temperature is high enough)
                            evaporation_cooling = 0.0
                            if cell_temp > 373.15:  # Above 100°C
                                # Fraction that evaporates (more at higher temperatures)
                                evap_fraction = min(0.3, (cell_temp - 373.15) / 100.0)
                                evaporation_cooling = cell_water_mass * evap_fraction * latent_heat
                            
                            # Total cooling power for this cell
                            total_cooling = sensible_cooling + evaporation_cooling
                            
                            # Convert to temperature reduction per unit area
                            cooling_power_per_area = total_cooling / (dx * dy)  # W/m²
                            state.Q_cooling[jj, ii] += cooling_power_per_area
                            
                            # Track water consumption (accumulate for this timestep)
                            total_water_this_step += cell_water_mass
    
    # Update total water consumption (convert kg to L)
    water_consumed_L = total_water_this_step / 1000.0  # kg to L (1000 kg/m³ = 1000 L/m³)
    state.water_used += water_consumed_L
    
    # Debug water tracking every 50 steps
    if step % 50 == 0 and flow_rate > 0:
        logger.debug(f"Step {step}: Flow={flow_rate:.2f} ml/s, "
                    f"Water this step={water_consumed_L*1000:.2f} ml, "
                    f"Total water={state.water_used*1000:.1f} ml")

def run_sim(grid_cfg=None, fire_cfg=None, control_cfg=None, nozzle_cfg=None, 
           droplet_cfg=None, sim_cfg=None, config=None, steps: int = 1000, plot_interval: int = 100) -> Dict[str, Any]:
    """Main simulation function with proper water tracking"""
    
    # Handle different ways config can be passed
    if config is None:
        # Build config from individual components (your original structure)
        try:
            # Convert config objects to dictionaries
            config = {}
            
            # Handle each config type
            for name, cfg in [('grid', grid_cfg), ('fire', fire_cfg), ('control', control_cfg), 
                            ('nozzles', nozzle_cfg), ('droplets', droplet_cfg), ('simulation', sim_cfg)]:
                if cfg is not None:
                    if hasattr(cfg, '__dict__'):
                        config[name] = cfg.__dict__.copy()
                    elif isinstance(cfg, dict):
                        config[name] = cfg.copy()
                    elif isinstance(cfg, str):
                        logger.warning(f"Unknown config type: {type(cfg)} = {cfg}")
                        config[name] = {}
                    else:
                        config[name] = {}
                else:
                    config[name] = {}
            
            # Add physics defaults
            config['physics'] = {
                'ambient_temp': 293.15,
                'thermal_diffusivity': 0.001,  # Very low to prevent heat loss
                'density': 1.225,
                'specific_heat': 500  # Lower heat capacity for faster heating
            }
            
            # Fill in defaults for empty configs
            if not config['grid']:
                logger.warning("Grid config is empty, using defaults from diagnostics")
                config['grid'] = {
                    'nx': 40, 'ny': 40, 'dx': 0.075, 'dy': 0.075,
                    'width': 3.0, 'height': 3.0
                }
            
            if not config['fire']:
                logger.warning("Fire config is empty, using defaults")
                config['fire'] = {
                    'location': (1.5, 1.5),
                    'intensity': 10000.0  # High intensity for visible effect
                }
            
            if not config['control']:
                logger.warning("Control config is empty, using defaults")
                config['control'] = {
                    'setpoint': 295.0,  # Low setpoint for quick activation
                    'kp': 2.0, 'ki': 0.5,
                    'max_output': 100.0,
                    'update_interval': 10
                }
            
            if not config['nozzles']:
                logger.warning("Nozzles config is empty, using defaults")
                config['nozzles'] = {
                    'positions': [(1.2, 1.8), (1.8, 1.2)],
                    'max_flow_rate': 100.0
                }
            
            if not config['droplets']:
                logger.warning("Droplets config is empty, using defaults")
                config['droplets'] = {
                    'diameter': 0.001, 'density': 1000.0,
                    'temp_initial': 293.15
                }
            
            # Make sure simulation config has the right key names
            sim_config = config['simulation']
            if 'dt_pde' in sim_config and 'dt' not in sim_config:
                sim_config['dt'] = sim_config['dt_pde']
            if 'dt_control' not in sim_config:
                sim_config['dt_control'] = 0.1
            if 'steps' not in sim_config:
                sim_config['steps'] = steps
            
            # Debug: Print final config structure
            logger.info("Configuration loaded:")
            for key, value in config.items():
                if isinstance(value, dict):
                    logger.info(f"  {key}: {list(value.keys())}")
                else:
                    logger.info(f"  {key}: {value}")
            
        except Exception as e:
            logger.error(f"Error building config: {e}")
            return {'success': False, 'error': str(e)}
    
    # Initialize simulation
    try:
        state = initialize_simulation(config)
        logger.info(f"Starting simulation with {steps} steps")
    except Exception as e:
        logger.error(f"Failed to initialize simulation: {e}")
        return {'success': False, 'error': str(e)}
    
    # Data collection for analysis
    results = {
        'time': [],
        'temperature': [],
        'flow_rate': [],
        'water_used': [],
        'temperature_fields': [],
        'success': False
    }
    
    # Initialize flow rate
    flow_rate = 0.0
    
    # Simulation loop
    try:
        for step in range(steps):
            # Control system update
            if step % config['control']['update_interval'] == 0:
                flow_rate = update_control_system(state, config)
            
            # Update mist field and apply cooling
            if flow_rate > 0:
                update_mist_field(state, config, flow_rate)
                apply_mist_cooling(state, config, flow_rate, step)
            
            # Update temperature
            update_temperature(state, config, step)
            
            # Collect data every 10 steps
            if step % 10 == 0:
                current_time = step * config['simulation']['dt']
                results['time'].append(current_time)
                results['temperature'].append(state.T.max())
                results['flow_rate'].append(flow_rate)
                results['water_used'].append(state.water_used)
                
                # Store temperature field every 50 steps
                if step % 50 == 0:
                    results['temperature_fields'].append(state.T.copy())
            
            # Progress logging
            if step % 50 == 0:
                logger.info(f"Step {step}/{steps}: T_max={state.T.max():.1f}K, "
                           f"Flow={flow_rate:.2f} ml/s, Water={state.water_used:.3f}L")
        
        logger.info(f"Simulation completed successfully")
        logger.info(f"Final max temperature: {state.T.max():.1f} K")
        logger.info(f"Total water used: {state.water_used:.3f} L")
        
        results['success'] = True
        
        # Import visualization functions if available
        try:
            from src.mist.visualization import (
                create_fire_suppression_dashboard,
                print_simulation_summary
            )
            
            # Create visualizations
            logger.info("Creating visualization dashboard...")
            create_fire_suppression_dashboard(results)
            print_simulation_summary(results)
            
        except ImportError as e:
            logger.warning(f"Visualization not available: {e}")
        
        return results
        
    except Exception as e:
        logger.error(f"Simulation failed at step {step}: {e}")
        return {'success': False, 'error': str(e), 'step': step}

def quick_diagnostic_test(grid_cfg=None, fire_cfg=None, control_cfg=None, nozzle_cfg=None, 
                         droplet_cfg=None, sim_cfg=None, config=None) -> bool:
    """Run a quick diagnostic test with 500 steps"""
    try:
        logger.info("Running extended diagnostic test (500 steps)...")
        results = run_sim(grid_cfg=grid_cfg, fire_cfg=fire_cfg, control_cfg=control_cfg,
                         nozzle_cfg=nozzle_cfg, droplet_cfg=droplet_cfg, sim_cfg=sim_cfg,
                         config=config, steps=500, plot_interval=100)
        
        if results and results.get('success', False):
            # Check if results make sense
            temps = results.get('temperature', [])
            water = results.get('water_used', [])
            flows = results.get('flow_rate', [])
            
            if len(temps) > 0:
                max_temp = max(temps)
                final_water = water[-1] if len(water) > 0 else 0
                max_flow = max(flows) if len(flows) > 0 else 0
                
                logger.info(f"✅ Quick test passed!")
                logger.info(f"   Max temp: {max_temp:.1f} K")
                logger.info(f"   Water used: {final_water:.3f} L")
                logger.info(f"   Max flow: {max_flow:.1f} ml/s")
                return True
            else:
                logger.error("❌ Quick test failed: No data collected")
                return False
        else:
            logger.error("❌ Quick test failed: Simulation error")
            return False
            
    except Exception as e:
        logger.error(f"❌ Simulation crashed: {e}")
        return False