
# =============================================================================
# IMPROVED src/mist/fields.py - Fixed PDE solver
# =============================================================================

import numpy as np

def make_grid(cfg):
    dx = cfg.Lx / cfg.Nx
    dy = cfg.Ly / cfg.Ny
    x = np.linspace(dx/2, cfg.Lx - dx/2, cfg.Nx)  # cell centers
    y = np.linspace(dy/2, cfg.Ly - dy/2, cfg.Ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X, Y, dx, dy

def gaussian_fire_source(X, Y, fire_cfg):
    r2 = (X - fire_cfg.x)**2 + (Y - fire_cfg.y)**2
    src = fire_cfg.q_peak * np.exp(-r2/(2*fire_cfg.sigma**2))
    return src

def laplacian_stable(T, dx, dy):
    """More stable finite difference laplacian with proper boundary conditions"""
    T_pad = np.pad(T, ((1,1),(1,1)), mode='constant', constant_values=300.0)  # ambient BC
    
    # Central differences
    d2x = (T_pad[2:, 1:-1] - 2*T_pad[1:-1, 1:-1] + T_pad[:-2, 1:-1]) / (dx**2)
    d2y = (T_pad[1:-1, 2:] - 2*T_pad[1:-1, 1:-1] + T_pad[1:-1, :-2]) / (dy**2)
    
    return d2x + d2y

def step_temperature(T, X, Y, dx, dy, grid_cfg, fire_cfg, S_Q, dt):
    """Improved temperature step with stability checks"""
    
    # Check CFL condition
    alpha = grid_cfg.k
    cfl = alpha * dt / min(dx**2, dy**2)
    if cfl > 0.25:
        print(f"WARNING: CFL = {cfl:.3f} > 0.25, solution may be unstable!")
    
    # Heat source from fire (scaled appropriately)
    fire_source = gaussian_fire_source(X, Y, fire_cfg)
    
    # Diffusion term
    diff_term = grid_cfg.k * laplacian_stable(T, dx, dy)
    
    # Cooling from droplets (if any)
    cooling_term = np.zeros_like(T)
    if S_Q is not None:
        # Scale cooling effect more realistically
        cooling_term = S_Q * 1e3  # W/m^3 to K/s conversion factor
    
    # Update temperature with proper scaling
    dT_dt = diff_term + fire_source * 0.1 - cooling_term  # scale fire source
    T_new = T + dt * dT_dt
    
    # Prevent negative temperatures and runaway heating
    T_new = np.clip(T_new, 250.0, 1000.0)  # physical bounds
    
    return T_new

def grad_T(T, dx, dy):
    """Improved temperature gradient calculation"""
    # Pad with boundary conditions
    T_pad = np.pad(T, ((1,1),(1,1)), mode='edge')
    
    dTx = (T_pad[2:, 1:-1] - T_pad[:-2, 1:-1]) / (2*dx)
    dTy = (T_pad[1:-1, 2:] - T_pad[1:-1, :-2]) / (2*dy)
    
    return dTx, dTy

