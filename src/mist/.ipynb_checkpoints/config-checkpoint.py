# Let's diagnose and fix the main issues in your fire suppression simulation

# ISSUE 1: Temperature exploding (1e+44) - Fix PDE stability
# ISSUE 2: Control logic not responding properly
# ISSUE 3: Droplet physics may not be realistic

# Here's an improved version of the key files:

# =============================================================================
# IMPROVED src/mist/config.py
# =============================================================================

from dataclasses import dataclass

@dataclass
class GridConfig:
    Lx: float = 3.0      # meters
    Ly: float = 3.0
    Nx: int = 40         # REDUCED grid size for stability
    Ny: int = 40
    k: float = 0.02      # REDUCED thermal diffusivity for stability
    u_adv: float = 0.0
    v_adv: float = 0.0

@dataclass
class FireConfig:
    x: float = 1.5       # center fire for symmetry
    y: float = 1.5
    sigma: float = 0.2   # slightly wider fire spread
    q_peak: float = 800.0  # moderate fire intensity

@dataclass
class ControlConfig:
    T_set: float = 320.0   # LOWER setpoint (more realistic)
    Q_min: float = 0.0
    Q_max: float = 1.0e-4  # REDUCED max flow
    kp: float = 2e-6       # TUNED proportional gain
    ki: float = 1e-6       # TUNED integral gain
    hold_time: float = 5.0  # shorter hold time

@dataclass
class NozzleConfig:
    x: float = 1.5
    y: float = 2.5       # closer to fire
    d_orifice: float = 1e-3  # larger orifice

@dataclass
class DropletConfig:
    rho_l: float = 1000.0
    sigma: float = 0.072
    gamma: float = 1e-9    # REDUCED shrinkage rate
    kappa_th: float = 2e-6  # REDUCED thermal steering
    D32_init: float = 100e-6
    n1: float = 0.4
    n2: float = 0.3
    b0: float = 1.2e-3
    d_min: float = 20e-6   # larger minimum size

@dataclass
class SimConfig:
    dt_pde: float = 0.002   # MUCH SMALLER timestep for stability
    dt_control: float = 0.1  # faster control updates
    steps: int = 2000       # more steps to compensate
    emit_rate_hz: float = 20.0  # more droplets
    seed: int = 42
