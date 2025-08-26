import numpy as np

class Parcel:
    __slots__ = ("x","y","ux","uy","d","Tp","alive")
    def __init__(self, x, y, ux, uy, d_init, Tp=300.0):
        self.x, self.y = x, y
        self.ux, self.uy = ux, uy
        self.d = d_init
        self.Tp = Tp
        self.alive = True

def interpolate_field(X, Y, F, x, y):
    # nearest-neighbor for speed
    ix = np.clip(np.searchsorted(X[:,0], x)-1, 0, X.shape[0]-1)
    iy = np.clip(np.searchsorted(Y[0,:], y)-1, 0, Y.shape[1]-1)
    return F[ix, iy]

def integrate_parcels(parcels, X, Y, T, dTx, dTy, dt, cfg_grid, cfg_drop):
    for p in parcels:
        if not p.alive: 
            continue
        # sample local fields
        Tg = interpolate_field(X, Y, T, p.x, p.y)
        gx = interpolate_field(X, Y, dTx, p.x, p.y)
        gy = interpolate_field(X, Y, dTy, p.x, p.y)
        # very simplified drag towards local advective field (here zero unless set)
        ug = cfg_grid.u_adv; vg = cfg_grid.v_adv
        # drag-like relaxation
        tau = 0.5  # s (illustrative)
        p.ux += (ug - p.ux) * dt / tau - cfg_drop.kappa_th * gx * dt
        p.uy += (vg - p.uy) * dt / tau - cfg_drop.kappa_th * gy * dt
        # position
        p.x += p.ux * dt
        p.y += p.uy * dt
        # boundary clamp
        p.x = np.clip(p.x, 0.0, cfg_grid.Lx)
        p.y = np.clip(p.y, 0.0, cfg_grid.Ly)
        # diameter shrink
        p.d += -cfg_drop.gamma * max(Tg - p.Tp, 0.0) * dt
        if p.d <= cfg_drop.d_min:
            p.alive = False
        # droplet warming (very simplified)
        p.Tp += 0.4 * (Tg - p.Tp) * dt

def accumulate_sources(parcels, X, Y, cell_vol=1.0):
    # very lightweight cooling proxy proportional to (Tg - Tp)*surface area
    S_Q = np.zeros_like(X)
    for p in parcels:
        if not p.alive:
            continue
        # map to cell
        ix = np.clip(np.searchsorted(X[:,0], p.x)-1, 0, X.shape[0]-1)
        iy = np.clip(np.searchsorted(Y[0,:], p.y)-1, 0, Y.shape[1]-1)
        area = np.pi * (p.d**2)
        S_Q[ix, iy] += area  # proportional; constants folded in elsewhere
    return S_Q
