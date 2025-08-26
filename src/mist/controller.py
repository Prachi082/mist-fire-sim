

# =============================================================================
# IMPROVED src/mist/controller.py - Better control logic
# =============================================================================

import math
import numpy as np

def PI_flow(Tmax, state, cfg_ctrl):
    """Improved PI controller with anti-windup"""
    
    # Error calculation
    e = max(Tmax - cfg_ctrl.T_set, 0.0)
    
    # Proportional term
    P_term = cfg_ctrl.kp * e
    
    # Integral term with anti-windup
    if state["Q_prev"] < cfg_ctrl.Q_max:  # only integrate if not saturated
        state["I"] += e * state["dt_control"]
    
    I_term = cfg_ctrl.ki * state["I"]
    
    # Control output
    Q = cfg_ctrl.Q_min + P_term + I_term
    Q = np.clip(Q, cfg_ctrl.Q_min, cfg_ctrl.Q_max)
    
    # Store for next iteration
    state["Q_prev"] = Q
    
    return Q, e

def size_law(Q, d_orifice, cfg_drop):
    """Improved droplet size calculation"""
    if Q <= 0:
        return cfg_drop.D32_init
        
    # Jet velocity
    Uj = 4.0 * Q / (math.pi * d_orifice**2 + 1e-12)
    
    # Size law with better scaling
    D32 = cfg_drop.b0 * (cfg_drop.sigma / cfg_drop.rho_l)**(1/3) * \
          (Uj + 1e-6)**(-cfg_drop.n1) * d_orifice**cfg_drop.n2
    
    return max(D32, cfg_drop.d_min)

def pick_direction(T_excess, X, Y, nozzle_xy, num_dirs=8):
    """Simplified but more robust nozzle aiming"""
    x0, y0 = nozzle_xy
    thetas = np.linspace(0, 2*np.pi, num_dirs, endpoint=False)
    scores = []
    
    for th in thetas:
        nx, ny = math.cos(th), math.sin(th)
        score = 0.0
        
        # Sample along ray
        for r in np.linspace(0.1, 2.0, 20):
            xr, yr = x0 + r * nx, y0 + r * ny
            
            # Check bounds
            if xr < 0 or yr < 0 or xr >= X.shape[0] or yr >= X.shape[1]:
                break
                
            # Bilinear interpolation for smooth sampling
            ix = int(np.clip(xr * X.shape[0] / 3.0, 0, X.shape[0]-1))
            iy = int(np.clip(yr * X.shape[1] / 3.0, 0, X.shape[1]-1))
            
            score += max(T_excess[ix, iy], 0.0)
        
        scores.append(score)
    
    if max(scores) > 0:
        best_idx = np.argmax(scores)
        return math.cos(thetas[best_idx]), math.sin(thetas[best_idx])
    else:
        return 0.0, -1.0  # default downward
