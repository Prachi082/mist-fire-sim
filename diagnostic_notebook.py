# Diagnostic Notebook for Fire Suppression Simulation
# Save this as diagnostic_notebook.py and run in Jupyter

import numpy as np
import matplotlib.pyplot as plt
from src.mist.config import GridConfig, FireConfig, ControlConfig, NozzleConfig, DropletConfig, SimConfig
from src.mist.sim import run_sim
import os

# Create output directory
out_dir = "runs/diagnostic"
os.makedirs(out_dir, exist_ok=True)

def check_stability_params():
    """Check if current parameters are stable"""
    cfg_grid = GridConfig()
    cfg_sim = SimConfig()
    
    dx = cfg_grid.Lx / cfg_grid.Nx
    dy = cfg_grid.Ly / cfg_grid.Ny
    cfl = cfg_grid.k * cfg_sim.dt_pde / min(dx**2, dy**2)
    
    print(f"Current CFL number: {cfl:.6f}")
    print(f"Stable if CFL < 0.25: {'✅ YES' if cfl < 0.25 else '❌ NO'}")
    
    if cfl >= 0.25:
        safe_dt = 0.2 * min(dx**2, dy**2) / cfg_grid.k
        print(f"Recommended dt: {safe_dt:.6f} (current: {cfg_sim.dt_pde:.6f})")
    
    return cfl < 0.25

def test_fire_only():
    """Test just fire heating without mist (to isolate fire physics)"""
    print("Testing fire-only heating...")
    
    # Disable mist for this test
    ctrl_cfg = ControlConfig(Q_max=0.0)  # No mist
    sim_cfg = SimConfig(steps=200, dt_pde=0.001)  # Short, stable run
    
    metrics = run_sim(out_dir, ctrl_cfg=ctrl_cfg, sim_cfg=sim_cfg)
    
    print(f"Fire-only final temperature: {metrics['final_Tmax']:.1f} K")
    
    if metrics['final_Tmax'] > 1000:
        print("⚠️ Fire is too strong - reduce q_peak")
    elif metrics['final_Tmax'] < 350:
        print("⚠️ Fire is too weak - increase q_peak")
    else:
        print("✅ Fire strength looks reasonable")
    
    return metrics

def test_mist_response():
    """Test mist activation and cooling"""
    print("\nTesting mist response...")
    
    # Use default settings but shorter run
    sim_cfg = SimConfig(steps=500)
    fire_cfg = FireConfig(q_peak=1000)  # Strong fire to trigger mist
    
    metrics = run_sim(out_dir, fire_cfg=fire_cfg, sim_cfg=sim_cfg)
    
    water_used = metrics.get('water_used_est_m3', 0)
    t_safe = metrics.get('t_safe')
    
    print(f"Water used: {water_used*1000:.1f} liters")
    print(f"Time to safety: {t_safe if t_safe else 'Not achieved'}")
    print(f"Final temperature: {metrics['final_Tmax']:.1f} K")
    
    if water_used == 0:
        print("⚠️ Mist never activated - check T_set and controller gains")
    elif t_safe:
        print("✅ Mist successfully suppressed fire")
    else:
        print("⚠️ Mist activated but didn't fully suppress fire")
    
    return metrics

def plot_parameter_sweep():
    """Quick parameter sweep to find good settings"""
    print("\nRunning parameter sweep...")
    
    # Test different fire intensities
    q_peaks = [500, 1000, 1500, 2000]
    results = []
    
    for q in q_peaks:
        print(f"Testing q_peak = {q}")
        fire_cfg = FireConfig(q_peak=q)
        sim_cfg = SimConfig(steps=300, dt_pde=0.001)  # Quick runs
        
        try:
            metrics = run_sim(out_dir, fire_cfg=fire_cfg, sim_cfg=sim_cfg)
            results.append({
                'q_peak': q,
                'final_temp': metrics['final_Tmax'],
                'water_used': metrics.get('water_used_est_m3', 0) * 1000,  # convert to L
                'suppressed': metrics.get('t_safe') is not None
            })
        except:
            results.append({
                'q_peak': q,
                'final_temp': np.nan,
                'water_used': 0,
                'suppressed': False
            })
    
    # Plot results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    q_vals = [r['q_peak'] for r in results]
    temps = [r['final_temp'] for r in results]
    waters = [r['water_used'] for r in results]
    
    ax1.plot(q_vals, temps, 'ro-')
    ax1.axhline(y=350, color='g', linestyle='--', label='Safe temp (350K)')
    ax1.set_xlabel('Fire Intensity (W/m²)')
    ax1.set_ylabel('Final Temperature (K)')
    ax1.set_title('Temperature vs Fire Intensity')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(q_vals, waters, 'bo-')
    ax2.set_xlabel('Fire Intensity (W/m²)')
    ax2.set_ylabel('Water Used (L)')
    ax2.set_title('Water Usage vs Fire Intensity')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "parameter_sweep.png"))
    plt.show()
    
    return results

# Main diagnostic sequence
print("🔥 FIRE SUPPRESSION SIMULATION DIAGNOSTICS")
print("=" * 50)

# 1. Check stability
print("1. Checking numerical stability...")
stable = check_stability_params()

if not stable:
    print("❌ Current parameters are unstable! Fix before continuing.")
else:
    print("✅ Parameters are numerically stable.\n")
    
    # 2. Test fire physics
    print("2. Testing fire physics...")
    fire_metrics = test_fire_only()
    
    # 3. Test mist response  
    print("3. Testing mist response...")
    mist_metrics = test_mist_response()
    
    # 4. Parameter sweep
    print("4. Running parameter sweep...")
    sweep_results = plot_parameter_sweep()
    
    print("\n" + "="*50)
    print("DIAGNOSTIC SUMMARY:")
    print(f"Fire-only max temp: {fire_metrics['final_Tmax']:.1f} K")
    print(f"With mist max temp: {mist_metrics['final_Tmax']:.1f} K") 
    print(f"Water usage: {mist_metrics.get('water_used_est_m3', 0)*1000:.1f} L")
    
    if mist_metrics.get('t_safe'):
        print(f"✅ SUCCESS: Fire suppressed in {mist_metrics['t_safe']:.1f}s")
    else:
        print("⚠️  Fire not fully suppressed - tune parameters")

print(f"\n📊 Diagnostic plots saved in: {out_dir}")