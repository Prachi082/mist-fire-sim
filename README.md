# Smart Mist Fire Suppression — Python Simulation (from scratch to deploy)

This repository implements a **from-scratch** Python simulation of an automated, sensor-driven
water-mist fire suppression model. It follows the equations and pseudocode outlined in your spec:
shrinking droplets, thermal steering, PI flow control, nozzle aiming, and coupling to a 2D heat field.

## Quick start (local)

```bash
# 1) Create & activate a virtualenv (Windows PowerShell shown; adjust for your OS)
python -m venv .venv
. .venv/Scripts/Activate.ps1   # (Windows)  OR  source .venv/bin/activate (Linux/Mac)

# 2) Install deps
pip install -r requirements.txt

# 3) Run a sample simulation and generate plots in ./runs/latest/
python main.py --steps 800 --render-every 40
```

Outputs:
- `runs/latest/metrics.json` — time-to-safe, water used, etc.
- `runs/latest/plots/` — figures: Tmax over time, Q(t), droplet sizes, and heatmaps (pngs).

## REST API (Flask)

```bash
# dev server (debug)
python -m api.app

# production-ish (gunicorn)
gunicorn -w 2 -b 0.0.0.0:8000 api.app:app
```

Then POST:
```bash
curl -X POST http://localhost:8000/run -H "Content-Type: application/json" -d '{"steps": 600}'
```

## Docker (local build & run)

```bash
docker build -t mist-sim:latest .
docker run --rm -p 8000:8000 mist-sim:latest
```

## Deploy (Render/Railway/Any container platform)

1. Create a new **containerized web service**.
2. Set build command: `pip install -r requirements.txt` (or none if auto-detected).
3. Set run command: `gunicorn -w 2 -b 0.0.0.0:8000 api.app:app`.
4. Expose port **8000**.

## Project structure

```
mist_fire_sim/
  ├─ api/
  │   └─ app.py           # Flask API to run simulations
  ├─ src/mist/
  │   ├─ __init__.py
  │   ├─ config.py        # Parameters and defaults
  │   ├─ fields.py        # 2D heat/advection/diffusion + sources
  │   ├─ particles.py     # Droplet parcels + shrink/evap + thermal steering
  │   ├─ controller.py    # PI flow + aiming + size law
  │   ├─ emitter.py       # Parcel emission logic
  │   ├─ sim.py           # Orchestrates one full simulation run
  │   └─ visualize.py     # Matplotlib plots
  ├─ tests/
  │   └─ test_basic.py
  ├─ main.py              # CLI entry to run a sim and save results
  ├─ requirements.txt
  ├─ Dockerfile
  └─ README.md
```

## Notes

- The PDE is a **lightweight finite-difference** heat/advection/diffusion model to keep dependencies small.
- Numbers are set for a **simple 3m x 3m** 2D room, demonstrative only.
- Tune constants in `src/mist/config.py` as you iterate.

