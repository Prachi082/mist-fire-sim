# src/mist/visualization.py - Fixed visualization with proper spacing
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from typing import Dict, Any, List, Tuple
import logging
import os

logger = logging.getLogger(__name__)

def create_fire_suppression_dashboard(results: Dict[str, Any], save_path: str = None):
    """Create a comprehensive dashboard showing fire suppression dynamics"""
    
    # Extract data
    time_data = results.get('time', [])
    temp_data = results.get('temperature', [])
    flow_data = results.get('flow_rate', [])
    water_data = results.get('water_used', [])
    temp_fields = results.get('temperature_fields', [])
    
    # Convert time to seconds and temperature to Celsius
    time_sec = np.array(time_data)
    temp_celsius = np.array(temp_data) - 273.15  # Convert K to °C
    flow_ml_s = np.array(flow_data)
    water_ml = np.array(water_data) * 1000  # Convert L to ml
    
    # Create the dashboard with MAXIMUM SPACING
    fig = plt.figure(figsize=(22, 16))  # Even larger figure size
    fig.suptitle('🔥 Smart Mist Fire Suppression System Dashboard', 
                 fontsize=20, fontweight='bold', y=0.97)  # Higher title position
    
    # Create subplots with MAXIMUM SPACING
    gs = fig.add_gridspec(2, 3, 
                         height_ratios=[1, 1],
                         width_ratios=[1, 1, 1],
                         hspace=0.45,      # Maximum vertical spacing
                         wspace=0.3,       # Maximum horizontal spacing
                         left=0.06,        # Left margin
                         right=0.96,       # Right margin
                         top=0.88,         # Lower top margin (more space below title)
                         bottom=0.06)      # Bottom margin
    
    # 1. Temperature vs Time (Top Left)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(time_sec, temp_celsius, 'r-', linewidth=2.5, label='Max Temperature')
    ax1.axhline(y=47, color='orange', linestyle='--', alpha=0.8, linewidth=2, label='Setpoint (47°C)')
    ax1.axhline(y=20, color='blue', linestyle=':', alpha=0.6, linewidth=1.5, label='Ambient (20°C)')
    ax1.set_xlabel('Time (seconds)', fontsize=11)
    ax1.set_ylabel('Temperature (°C)', fontsize=11)
    ax1.set_title('🌡️ Temperature Response', fontsize=15, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10, loc='best')
    
    # Add annotations for key phases
    if len(temp_celsius) > 0:
        max_temp = np.max(temp_celsius)
        max_time = time_sec[np.argmax(temp_celsius)]
        ax1.annotate(f'Peak: {max_temp:.1f}°C', 
                    xy=(max_time, max_temp), xytext=(max_time + 0.2, max_temp + 2),
                    arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
                    fontsize=10, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
    
    # 2. Mist Flow Rate vs Time (Top Middle)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(time_sec, flow_ml_s, 'b-', linewidth=2.5, label='Mist Flow Rate')
    ax2.fill_between(time_sec, flow_ml_s, alpha=0.4, color='blue')
    ax2.set_xlabel('Time (seconds)', fontsize=11)
    ax2.set_ylabel('Flow Rate (ml/s)', fontsize=11)
    ax2.set_title('💧 Mist System Response', fontsize=15, fontweight='bold', pad=20)
    ax2.grid(True, alpha=0.3)
    
    # Find activation point
    if len(flow_ml_s) > 0:
        activation_idx = np.where(flow_ml_s > 0.1)[0]
        if len(activation_idx) > 0:
            activation_time = time_sec[activation_idx[0]]
            ax2.axvline(x=activation_time, color='green', linestyle='--', alpha=0.8, linewidth=2,
                       label=f'Activation: {activation_time:.2f}s')
            ax2.legend(fontsize=10, loc='best')
        
        # Add peak flow annotation
        max_flow = np.max(flow_ml_s)
        ax2.text(0.98, 0.95, f'Peak: {max_flow:.1f} ml/s', 
                transform=ax2.transAxes, ha='right', va='top', fontsize=11,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
    
    # 3. Water Usage vs Time (Top Right)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(time_sec, water_ml, 'g-', linewidth=2.5, label='Cumulative Water')
    ax3.fill_between(time_sec, water_ml, alpha=0.4, color='green')
    ax3.set_xlabel('Time (seconds)', fontsize=11)
    ax3.set_ylabel('Water Used (ml)', fontsize=11)
    ax3.set_title('💦 Water Consumption', fontsize=15, fontweight='bold', pad=20)
    ax3.grid(True, alpha=0.3)
    
    if len(water_ml) > 0 and water_ml[-1] > 0:
        ax3.text(0.05, 0.95, f'Total: {water_ml[-1]:.1f} ml', 
                transform=ax3.transAxes, fontsize=12, ha='left', va='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))
    
    # 4. Temperature Field Visualization (Bottom Left)
    ax4 = fig.add_subplot(gs[1, 0])
    if temp_fields and len(temp_fields) > 0:
        # Show final temperature field
        final_field = temp_fields[-1] - 273.15  # Convert to Celsius
        
        # Create custom colormap for temperature
        colors = ['blue', 'cyan', 'yellow', 'orange', 'red']
        n_bins = 100
        cmap = LinearSegmentedColormap.from_list('temp', colors, N=n_bins)
        
        im = ax4.imshow(final_field, origin='lower', cmap=cmap, 
                       extent=[0, 3, 0, 3], interpolation='bilinear')
        
        # Add fire location marker
        fire_x, fire_y = 1.5, 1.5  # From config
        ax4.plot(fire_x, fire_y, 'k*', markersize=15, label='Fire Source')
        
        # Add nozzle positions
        nozzle_positions = [(1.2, 1.8), (1.8, 1.2)]  # From config
        for i, (nx, ny) in enumerate(nozzle_positions):
            ax4.plot(nx, ny, 'wo', markersize=8, markeredgecolor='black', 
                    markeredgewidth=2, label='Nozzles' if i == 0 else "")
        
        ax4.set_xlabel('X Position (m)', fontsize=11)
        ax4.set_ylabel('Y Position (m)', fontsize=11)
        ax4.set_title('🔥 Temperature Field (Final)', fontsize=15, fontweight='bold', pad=20)
        ax4.legend(fontsize=10, loc='best')
        
        # Add colorbar with proper positioning
        cbar = plt.colorbar(im, ax=ax4, shrink=0.8, pad=0.02)
        cbar.set_label('Temperature (°C)', fontsize=10)
    else:
        ax4.text(0.5, 0.5, 'No temperature field data available', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=12,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
        ax4.set_title('🔥 Temperature Field', fontsize=15, fontweight='bold', pad=20)
        ax4.set_xlabel('X Position (m)', fontsize=11)
        ax4.set_ylabel('Y Position (m)', fontsize=11)
    
    # 5. System Status Panel (Bottom Middle) - FIXED LAYOUT
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis('off')
    
    # Calculate key metrics
    if len(temp_celsius) > 0 and len(flow_ml_s) > 0 and len(water_ml) > 0:
        max_temp = np.max(temp_celsius)
        final_temp = temp_celsius[-1]
        max_flow = np.max(flow_ml_s)
        total_water = water_ml[-1] if water_ml[-1] > 0 else 0
        
        # Determine system status
        if final_temp > 47:  # Above setpoint
            status = "🔴 SUPPRESSING"
            status_color = 'red'
        elif 25 < final_temp <= 47:  # Controlled
            status = "🟡 CONTROLLED"
            status_color = 'orange'
        else:
            status = "🟢 SAFE"
            status_color = 'green'
        
        # Create status display with COMPACT FORMATTING
        status_text = f"""{status}

📊 METRICS:
🌡️ Peak: {max_temp:.1f}°C
🏁 Final: {final_temp:.1f}°C  
💧 Flow: {max_flow:.1f} ml/s
💦 Water: {total_water:.1f} ml
⏱️ Time: {time_sec[-1]:.1f} sec

🎯 STATUS:
Temp: {'✅ GOOD' if final_temp < 50 else '⚠️ HIGH'}
Speed: {'✅ FAST' if len(np.where(flow_ml_s > 0)[0]) > 0 else '❌ SLOW'}
H2O: {'✅ GOOD' if total_water < 500 else '⚠️ HIGH'}"""
        
        ax5.text(0.05, 0.95, status_text, transform=ax5.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.4", facecolor="lightgray", alpha=0.95))
    
    # 6. Phase Analysis (Bottom Right) - FIXED DUAL AXIS
    ax6 = fig.add_subplot(gs[1, 2])
    
    # Primary axis - Temperature
    line1 = ax6.plot(time_sec, temp_celsius, 'r-', linewidth=2.5, label='Temperature (°C)')
    ax6.set_xlabel('Time (seconds)', fontsize=11)
    ax6.set_ylabel('Temperature (°C)', fontsize=11, color='red')
    ax6.tick_params(axis='y', labelcolor='red', labelsize=10)
    ax6.set_title('📈 System Phase Analysis', fontsize=14, fontweight='bold', pad=15)
    
    # Secondary axis - Flow Rate with PROPER POSITIONING
    ax6_twin = ax6.twinx()
    line2 = ax6_twin.plot(time_sec, flow_ml_s, 'b-', linewidth=2.5, alpha=0.8, label='Flow Rate (ml/s)')
    ax6_twin.set_ylabel('Flow Rate (ml/s)', fontsize=11, color='blue')
    ax6_twin.tick_params(axis='y', labelcolor='blue', labelsize=10)
    
    # Add phase annotations
    if len(temp_celsius) > 0:
        # Heating phase
        heating_end = len(temp_celsius) // 3
        ax6.axvspan(0, time_sec[heating_end], alpha=0.15, color='red', label='Heating')
        
        # Suppression phase
        if heating_end < len(temp_celsius) - 1:
            ax6.axvspan(time_sec[heating_end], time_sec[-1], alpha=0.15, color='blue', 
                       label='Suppression')
    
    ax6.grid(True, alpha=0.3)
    
    # Combined legend with BETTER POSITIONING
    lines1, labels1 = ax6.get_legend_handles_labels()
    lines2, labels2 = ax6_twin.get_legend_handles_labels()
    ax6.legend(lines1 + lines2, labels1 + labels2, 
              loc='upper left', fontsize=9, bbox_to_anchor=(0.02, 0.98))
    
    # SAVE WITH HIGH QUALITY
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        logger.info(f"Dashboard saved to: {save_path}")
        print(f"📊 Dashboard saved: {save_path}")
    
    plt.show()
    plt.close()  # Close to free memory
    
    return fig

def create_simple_analysis_plots(results: Dict[str, Any], save_path: str = None):
    """Create simple, clean analysis plots with FIXED SPACING"""
    
    time_data = np.array(results.get('time', []))
    temp_data = np.array(results.get('temperature', [])) - 273.15  # Convert to Celsius
    flow_data = np.array(results.get('flow_rate', []))
    water_data = np.array(results.get('water_used', [])) * 1000  # Convert to ml
    
    # FIXED FIGURE SIZE AND MAXIMUM SPACING
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14))
    fig.suptitle('Fire Suppression System Analysis', fontsize=18, fontweight='bold', y=0.97)
    
    # MAXIMUM SPACING BETWEEN SUBPLOTS
    plt.subplots_adjust(hspace=0.4, left=0.08, right=0.95, top=0.90, bottom=0.08)
    
    # Temperature plot
    ax1.plot(time_data, temp_data, 'r-', linewidth=3, label='Temperature')
    ax1.axhline(y=47, color='orange', linestyle='--', alpha=0.8, linewidth=2, label='Target (47°C)')
    ax1.axhline(y=20, color='blue', linestyle=':', alpha=0.6, linewidth=1.5, label='Ambient (20°C)')
    ax1.set_ylabel('Temperature (°C)', fontsize=12)
    ax1.set_title('🌡️ Temperature Response', fontsize=15, fontweight='bold', pad=18)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=11, loc='best')
    
    # Flow rate plot
    ax2.plot(time_data, flow_data, 'b-', linewidth=3, label='Mist Flow')
    ax2.fill_between(time_data, flow_data, alpha=0.4, color='blue')
    ax2.set_ylabel('Flow Rate (ml/s)', fontsize=12)
    ax2.set_title('💧 Mist System Activation', fontsize=15, fontweight='bold', pad=18)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11, loc='best')
    
    # Water usage plot
    ax3.plot(time_data, water_data, 'g-', linewidth=3, label='Water Used')
    ax3.fill_between(time_data, water_data, alpha=0.4, color='green')
    ax3.set_xlabel('Time (seconds)', fontsize=12)
    ax3.set_ylabel('Water Used (ml)', fontsize=12)
    ax3.set_title('💦 Cumulative Water Consumption', fontsize=15, fontweight='bold', pad=18)
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=11, loc='best')
    
    # Add summary text to water plot
    if len(water_data) > 0:
        total_water = water_data[-1]
        efficiency = "Excellent" if total_water < 1 else "Good" if total_water < 5 else "Fair"
        ax3.text(0.98, 0.05, f'Total: {total_water:.2f} ml\nEfficiency: {efficiency}', 
                transform=ax3.transAxes, ha='right', va='bottom', fontsize=11,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))
    
    if save_path:
        simple_path = save_path.replace('.png', '_simple.png')
        plt.savefig(simple_path, dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"📈 Simple plots saved: {simple_path}")
    
    plt.show()
    plt.close()  # Close to free memory
    return fig

def print_simulation_summary(results: Dict[str, Any]):
    """Print a comprehensive text summary of the simulation"""
    
    time_data = np.array(results.get('time', []))
    temp_data = np.array(results.get('temperature', []))
    flow_data = np.array(results.get('flow_rate', []))
    water_data = np.array(results.get('water_used', []))
    
    if len(temp_data) == 0:
        print("❌ No simulation data available for analysis")
        return
    
    # Convert units
    temp_celsius = temp_data - 273.15
    water_ml = water_data * 1000
    
    # Calculate metrics
    initial_temp = temp_celsius[0]
    final_temp = temp_celsius[-1]
    max_temp = np.max(temp_celsius)
    max_temp_time = time_data[np.argmax(temp_celsius)]
    
    max_flow = np.max(flow_data)
    total_water = water_ml[-1] if len(water_ml) > 0 else 0
    
    # Find activation time
    activation_indices = np.where(flow_data > 0.1)[0]
    activation_time = time_data[activation_indices[0]] if len(activation_indices) > 0 else None
    
    print("\n" + "="*70)
    print("🔥 FIRE SUPPRESSION SIMULATION SUMMARY")
    print("="*70)
    
    print(f"\n📊 TEMPERATURE ANALYSIS:")
    print(f"   Initial Temperature:    {initial_temp:.1f}°C")
    print(f"   Peak Temperature:       {max_temp:.1f}°C (at {max_temp_time:.2f}s)")
    print(f"   Final Temperature:      {final_temp:.1f}°C")
    print(f"   Temperature Rise:       {max_temp - initial_temp:.1f}°C")
    
    print(f"\n💧 SUPPRESSION SYSTEM:")
    if activation_time is not None:
        print(f"   Activation Time:        {activation_time:.2f} seconds")
        print(f"   Response Delay:         {activation_time:.2f}s after start")
    else:
        print(f"   Activation Time:        System did not activate")
    
    print(f"   Maximum Flow Rate:      {max_flow:.1f} ml/s")
    print(f"   Total Water Used:       {total_water:.2f} ml")
    
    print(f"\n⚡ PERFORMANCE ASSESSMENT:")
    
    # Temperature control assessment
    if final_temp < 50:
        temp_status = "✅ EXCELLENT - Well controlled"
    elif final_temp < 60:
        temp_status = "⚠️  GOOD - Acceptable control"
    else:
        temp_status = "❌ POOR - Temperature too high"
    
    print(f"   Temperature Control:    {temp_status}")
    
    # Response time assessment
    if activation_time is not None and activation_time < 0.5:
        response_status = "✅ FAST - Quick response"
    elif activation_time is not None and activation_time < 1.0:
        response_status = "⚠️  MODERATE - Reasonable response"
    elif activation_time is not None:
        response_status = "❌ SLOW - Delayed response"
    else:
        response_status = "❌ NO RESPONSE - System failed to activate"
    
    print(f"   Response Time:          {response_status}")
    
    # Water efficiency assessment
    if total_water < 5:
        water_status = "✅ EXCELLENT - Very efficient"
    elif total_water < 20:
        water_status = "⚠️  GOOD - Reasonable usage"
    else:
        water_status = "❌ HIGH - Consider optimization"
    
    print(f"   Water Efficiency:       {water_status}")
    
    print(f"\n🎯 OVERALL SYSTEM STATUS: ", end="")
    if temp_status.startswith("✅") and response_status.startswith("✅"):
        print("🟢 EXCELLENT PERFORMANCE")
        grade = "A+"
    elif temp_status.startswith("✅") or response_status.startswith("✅"):
        print("🟡 GOOD PERFORMANCE")  
        grade = "B+"
    else:
        print("🔴 NEEDS IMPROVEMENT")
        grade = "C"
    
    print(f"\n🏆 SYSTEM GRADE: {grade}")
    print("="*70)

def analyze_control_performance(results: Dict[str, Any]):
    """Analyze the PI controller performance"""
    
    time_data = np.array(results.get('time', []))
    temp_data = np.array(results.get('temperature', [])) - 273.15
    flow_data = np.array(results.get('flow_rate', []))
    
    if len(temp_data) < 10:
        print("❌ Insufficient data for control analysis")
        return
    
    setpoint = 47  # °C (from 320K)
    
    print(f"\n🎛️ CONTROL SYSTEM ANALYSIS:")
    print(f"   Setpoint:               {setpoint}°C")
    
    # Find steady-state period (last 20% of simulation)
    steady_start = int(len(temp_data) * 0.8)
    steady_temp = temp_data[steady_start:]
    
    if len(steady_temp) > 0:
        steady_state_error = np.mean(steady_temp) - setpoint
        steady_state_std = np.std(steady_temp)
        
        print(f"   Steady-State Error:     {steady_state_error:.1f}°C")
        print(f"   Temperature Stability:  ±{steady_state_std:.1f}°C")
        
        if abs(steady_state_error) < 2:
            error_status = "✅ EXCELLENT"
        elif abs(steady_state_error) < 5:
            error_status = "⚠️  ACCEPTABLE"
        else:
            error_status = "❌ POOR"
        
        print(f"   Control Accuracy:       {error_status}")
    
    # Overshoot analysis
    max_temp = np.max(temp_data)
    overshoot = max(0, max_temp - setpoint)
    
    print(f"   Maximum Overshoot:      {overshoot:.1f}°C")
    
    if overshoot < 5:
        overshoot_status = "✅ LOW"
    elif overshoot < 15:
        overshoot_status = "⚠️  MODERATE"
    else:
        overshoot_status = "❌ HIGH"
    
    print(f"   Overshoot Assessment:   {overshoot_status}")

# Enhanced visualization function that combines all analysis
def visualize_results(results: Dict[str, Any], save_dir: str = "runs/latest"):
    """Main function to create all visualizations and analysis"""
    
    print("\n🎨 Creating comprehensive visualizations...")
    
    # Ensure directories exist
    plots_dir = os.path.join(save_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Create all visualizations
    dashboard_path = os.path.join(plots_dir, "fire_suppression_dashboard.png")
    create_fire_suppression_dashboard(results, dashboard_path)
    
    simple_path = os.path.join(plots_dir, "fire_suppression_analysis.png")
    create_simple_analysis_plots(results, simple_path)
    
    # Print text analysis
    print_simulation_summary(results)
    analyze_control_performance(results)
    
    print(f"\n🎉 Visualization complete!")
    print(f"📊 Dashboard: {dashboard_path}")
    print(f"📈 Analysis plots: {simple_path}")
    print(f"📂 Results saved in: {save_dir}")
    
    return {
        'dashboard': dashboard_path,
        'analysis': simple_path,
        'save_dir': save_dir
    }