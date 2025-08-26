import argparse, os, time, webbrowser
import numpy as np
import matplotlib.pyplot as plt
from src.mist.sim import run_sim, quick_diagnostic_test
from src.mist.config import GridConfig, FireConfig, ControlConfig, NozzleConfig, DropletConfig, SimConfig
def diagnose_simulation():
    """Run diagnostic checks on simulation parameters"""
    cfg_grid = GridConfig()
    cfg_sim = SimConfig()
    
    dx = cfg_grid.Lx / cfg_grid.Nx
    dy = cfg_grid.Ly / cfg_grid.Ny
    
    # Check CFL condition for stability
    cfl = cfg_grid.k * cfg_sim.dt_pde / min(dx**2, dy**2)
    
    print("=== SIMULATION DIAGNOSTICS ===")
    print(f"Grid resolution: {cfg_grid.Nx}x{cfg_grid.Ny}")
    print(f"Cell size: dx={dx:.4f}m, dy={dy:.4f}m") 
    print(f"Time step: dt={cfg_sim.dt_pde:.6f}s")
    print(f"CFL number: {cfl:.6f} (should be < 0.25)")
    print(f"Thermal diffusivity: {cfg_grid.k:.4f} m²/s")
    print(f"Total simulation time: {cfg_sim.steps * cfg_sim.dt_pde:.2f}s")
    
    # Stability check
    stable = True
    if cfl > 0.25:
        recommended_dt = 0.2 * min(dx**2, dy**2) / cfg_grid.k
        print(f"⚠️  UNSTABLE! CFL > 0.25. Reduce dt to < {recommended_dt:.6f}")
        stable = False
    else:
        print("✅ Stability condition satisfied")
    
    # Physical reasonableness checks
    fire_cfg = FireConfig()
    ctrl_cfg = ControlConfig()
    
    print(f"\n=== PHYSICAL PARAMETERS ===")
    print(f"Fire location: ({fire_cfg.x:.1f}, {fire_cfg.y:.1f}) m")
    print(f"Fire intensity: {fire_cfg.q_peak:.0f} W/m²")
    print(f"Temperature setpoint: {ctrl_cfg.T_set:.0f} K ({ctrl_cfg.T_set-273:.0f}°C)")
    print(f"Max flow rate: {ctrl_cfg.Q_max*1e6:.1f} ml/s")
    
    return stable

def run_quick_test():
    """Run a very short simulation to check for obvious issues"""
    print("\n=== RUNNING QUICK TEST (50 steps) ===")
    
    out_dir = os.path.join("runs", "test")
    os.makedirs(out_dir, exist_ok=True)
    
    # Short test run
    sim_cfg = SimConfig(steps=50)
    try:
        metrics = run_sim(out_dir, sim_cfg=sim_cfg)
        
        final_temp = metrics.get('final_Tmax', 0)
        
        print(f"Final temperature: {final_temp:.1f} K")
        
        # Check for common issues
        if final_temp > 1e10:
            print("❌ Temperature exploded! PDE solver is unstable.")
            return False
        elif final_temp < 250:
            print("❌ Temperature too low. Check fire source.")
            return False
        elif final_temp > 2000:
            print("⚠️  Temperature very high. May need better cooling.")
            return True  # Not fatal, just hot
        else:
            print("✅ Quick test passed!")
            return True
            
    except Exception as e:
        print(f"❌ Simulation crashed: {e}")
        return False

def plot_temperature_profile(out_dir):
    """Create a simple temperature profile plot"""
    try:
        import json
        with open(os.path.join(out_dir, "metrics.json")) as f:
            metrics = json.load(f)
        
        # Find the latest heatmap
        import glob
        heatmaps = glob.glob(os.path.join(out_dir, "plots", "heatmap_*.png"))
        if heatmaps:
            latest = max(heatmaps)
            print(f"Latest heatmap: {os.path.basename(latest)}")
            
    except:
        pass

def main():
    p = argparse.ArgumentParser(description="Smart Mist Fire Suppression Simulation")
    p.add_argument('--steps', type=int, default=1000, help="Number of simulation steps")
    p.add_argument('--skip-diagnostics', action='store_true', help="Skip stability checks")
    p.add_argument('--quick-test', action='store_true', help="Run quick test only")
    p.add_argument('--no-plots', action='store_true', help="Don't auto-open plots")
    args = p.parse_args()

    # Run diagnostics unless skipped
    if not args.skip_diagnostics:
        if not diagnose_simulation():
            response = input("\n⚠️  Stability issues detected. Continue anyway? (y/N): ")
            if response.lower() != 'y':
                print("Exiting. Fix config.py parameters first.")
                return

    # Quick test mode
    if args.quick_test:
        if run_quick_test():
            print("\n✅ Quick test successful. Ready for full simulation.")
        else:
            print("\n❌ Quick test failed. Check your configuration.")
        return

    # Full simulation
    print(f"\n=== RUNNING FULL SIMULATION ({args.steps} steps) ===")
    
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("runs", "latest")
    os.makedirs(out_dir, exist_ok=True)

    sim_cfg = SimConfig(steps=args.steps)
    
    try:
        start_time = time.time()
        metrics = run_sim(out_dir, sim_cfg=sim_cfg)
        elapsed = time.time() - start_time
        
        print("\n=== SIMULATION COMPLETE ===")
        print(f"Runtime: {elapsed:.1f} seconds")
        
        for k, v in metrics.items():
            if isinstance(v, float):
                if v > 1e6:
                    print(f"{k}: {v:.2e}")
                else:
                    print(f"{k}: {v:.3f}")
            else:
                print(f"{k}: {v}")
        
        # Check results quality
        final_temp = metrics.get('final_Tmax', 0)
        if final_temp > 1e6:
            print("\n⚠️  WARNING: Temperature seems unrealistically high!")
        elif metrics.get('t_safe') is not None:
            print(f"\n✅ SUCCESS: Fire suppressed in {metrics['t_safe']:.1f} seconds")
        
        # Auto-open plots unless disabled
        if not args.no_plots:
            plot_path = os.path.join(out_dir, "plots", "tmax.png")
            if os.path.exists(plot_path):
                try:
                    webbrowser.open("file://" + os.path.abspath(plot_path))
                    print(f"\n📊 Opening plot: {plot_path}")
                except:
                    print(f"\n📊 Plot saved: {plot_path}")
        
        print(f"\n📂 Results saved in: {out_dir}")
        
    except Exception as e:
        print(f"\n❌ Simulation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()