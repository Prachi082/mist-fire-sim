import numpy as np
from .particles import Parcel

def emit_parcels(Q, D32, nozzle_xy, n_hat, cfg_drop, rate_hz, dt):
    # compute how many parcels to emit this substep (Poisson approx)
    expected = rate_hz * dt
    num = np.random.poisson(expected)
    parcels = []
    for _ in range(num):
        # small angular spread inside cone
        spread = 0.2
        nx = n_hat[0] + np.random.uniform(-spread, spread)
        ny = n_hat[1] + np.random.uniform(-spread, spread)
        # normalize
        norm = (nx**2 + ny**2)**0.5 + 1e-12
        nx, ny = nx/norm, ny/norm
        # initial speed proportional to size law inverse (toy)
        speed = 3.0
        parcels.append(Parcel(nozzle_xy[0], nozzle_xy[1], speed*nx, speed*ny, D32, Tp=300.0))
    return parcels
