"""
Integrated Graph Saving Utility
Combines standalone graph saving with base64 rendering
Integrates logic from: pupilgraph.py
"""

import os
import base64
import io
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from datetime import datetime
import platform

# Determine save directory based on platform
if platform.system() == "Windows":
    SAVE_DIR = "pupil_plots"
else:
    SAVE_DIR = "/home/parag/pupil_plots"

os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================================
# BASE64 GRAPH RENDERING (from pupilgraph.py)
# ============================================================================

def render_graph_b64(timestamps, sizes, title="Pupil Dynamics"):
    """
    Renders a graph and returns it as a base64-encoded PNG string.
    Matches logic from pupilgraph.py including dark theme and layout.
    """
    if not timestamps or not sizes:
        return None
    
    try:
        # Dark theme for matplotlib to match the UI
        plt.style.use('dark_background')
        fig = plt.figure(figsize=(6, 4), dpi=150)
        ax = fig.add_subplot(111)
        
        # Plot the data
        ax.plot(timestamps, sizes, color='#0D6EFD', linewidth=2)
        
        # Styling
        ax.set_xlabel("Time (s)", color='#E0E0E0')
        ax.set_ylabel("Pupil Size (mm)", color='#E0E0E0')
        ax.set_title(title, color='#FFFFFF', fontweight='bold')
        ax.grid(True, color='#333333', linestyle='--', alpha=0.5)
        
        # Remove top and right spines - logic from pupilgraph.py
        ax.spines['left'].set_position('zero')
        ax.spines['bottom'].set_position('zero')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#555555')
        ax.spines['left'].set_color('#555555')
        
        ax.autoscale(enable=True, axis='y', tight=False)
        fig.tight_layout()
        
        # Render to buffer
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor='#0B0F19', edgecolor='none')
        plt.close(fig)
        buf.seek(0)
        
        return "data:image/png;base64," + base64.b64encode(buf.read()).decode()
    
    except Exception as e:
        print("render_graph_b64 failed:", e)
        return None


def showpupilgraph(pupil_sizes):
    """
    Shows a pupil graph in a matplotlib window.
    Used for quick visualization during testing.
    Matches pupilgraph.py
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(pupil_sizes, color='green', linewidth=2, marker='o', markersize=2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Formatting
    ax.set_title("Pupil Data Over Time")
    ax.set_xlabel("Frame Number")
    ax.set_ylabel("Pupil Size")
    ax.grid(True, linestyle='--', alpha=0.7)

    plt.show()


# ============================================================================
# FILE-BASED GRAPH SAVING (original savegraph.py)
# ============================================================================

def save_pupil_graph(time_stamps, pupil_sizes, metrics=None, eye=None, filename=None):
    """
    Save a pupil dynamics graph to a PNG file.
    """
    if not time_stamps or not pupil_sizes:
        print("Error: No data to plot")
        return None
    
    if filename is None:
        eye_str = f"_{eye}" if eye else ""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"pupil_graph{eye_str}_{timestamp}.png"
    
    filepath = os.path.join(SAVE_DIR, filename)
    
    fig = plt.figure(figsize=(9, 5), facecolor='black')
    ax = fig.add_subplot(111, facecolor='black')
    
    if eye and eye.lower().startswith('l'):
        line_color = 'yellow'
    elif eye and eye.lower().startswith('r'):
        line_color = 'lime'
    else:
        line_color = 'cyan'
    
    ax.plot(time_stamps, pupil_sizes, 
            label=f"{eye or 'Pupil'} Size",
            color=line_color, linewidth=2, marker='o', markersize=2)
    
    if metrics:
        min_size = metrics.get('min_size', 0)
        max_size = metrics.get('max_size', 0)
        
        if min_size > 0:
            ax.axhline(min_size, linestyle="--", linewidth=1,
                      color='red', label=f"Min: {min_size:.2f} mm")
        if max_size > 0:
            ax.axhline(max_size, linestyle="--", linewidth=1,
                      color='green', label=f"Max: {max_size:.2f} mm")
    
    ax.set_title("Pupil Size Over Time", color='white', fontsize=16, fontweight='bold')
    ax.set_xlabel("Time (s)", color='white', fontsize=12)
    ax.set_ylabel("Pupil Diameter (mm)", color='white', fontsize=12)
    ax.set_ylim(0, 10.0)
    ax.grid(True, color='#555555', alpha=0.5)
    ax.tick_params(colors='white')
    
    for spine in ax.spines.values():
        spine.set_color('white')
    
    ax.legend(facecolor='black', edgecolor='white', 
             labelcolor='white', loc='upper right')
    
    fig.tight_layout()
    fig.savefig(filepath, facecolor='black', edgecolor='none', dpi=150)
    plt.close(fig)
    
    print(f"Graph saved to: {filepath}")
    return filepath


def save_metrics_table(metrics, eye=None, filename=None):
    """
    Save a metrics table as a text file.
    """
    if filename is None:
        eye_str = f"_{eye}" if eye else ""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"pupil_metrics{eye_str}_{timestamp}.txt"
    
    filepath = os.path.join(SAVE_DIR, filename)
    
    with open(filepath, 'w') as f:
        f.write("=" * 50 + "\\n")
        f.write(f"PUPIL ANALYSIS METRICS{' - ' + eye if eye else ''}\\n")
        f.write("=" * 50 + "\\n\\n")
        
        for key, value in metrics.items():
            formatted_key = key.replace('_', ' ').title()
            f.write(f"{formatted_key:.<30} {value}\\n")
        
        f.write("\\n" + "=" * 50 + "\\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\\n")
    
    print(f"Metrics saved to: {filepath}")
    return filepath


def save_complete_report(time_stamps, pupil_sizes, metrics, eye=None):
    """
    Saves both graph and metrics table.
    """
    graph_path = save_pupil_graph(time_stamps, pupil_sizes, metrics, eye)
    metrics_path = save_metrics_table(metrics, eye)
    return graph_path, metrics_path

if __name__ == "__main__":
    print("Testing integrated savegraph.py...")
