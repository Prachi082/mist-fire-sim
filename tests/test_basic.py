from src.mist.sim import run_sim
from src.mist.config import SimConfig

def test_smoke_run(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    metrics = run_sim(str(out), sim_cfg=SimConfig(steps=60))
    assert "final_Tmax" in metrics
