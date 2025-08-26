from flask import Flask, request, jsonify
import os, time
from src.mist.sim import run_sim
from src.mist.config import SimConfig

app = Flask(__name__)

@app.post("/run")
def run():
    data = request.get_json(force=True, silent=True) or {}
    steps = int(data.get("steps", 600))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("runs", f"api_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    metrics = run_sim(out_dir, sim_cfg=SimConfig(steps=steps))
    return jsonify({"ok": True, "out_dir": out_dir, "metrics": metrics})

@app.get("/health")
def health():
    return jsonify({"ok": True})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
