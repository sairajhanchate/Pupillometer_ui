import os
import time
import cv2
import platform
import numpy as np
import matplotlib
# matplotlib.use('TkAgg')  # Commented out to avoid conflict with main app
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import base64
import io

# ==========================================
# FROM PUPILFUNCTIONS.PY
# ==========================================

# --- Shape-Based Pupil Detection Function ---
def detect_pupil_by_shape(frame):
    """
    Detects the pupil in a frame using contour shape analysis.
    It looks for dark, circular regions within a specific size range.
    """
    MIN_PUPIL_AREA = 400
    MAX_PUPIL_AREA = 10000
    MIN_CIRCULARITY = 0.75

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best_pupil = None
    best_circularity = 0

    # Iterate through different thresholds to find the best pupil candidate
    for threshold_value in range(30, 120, 5):
        _, thresholded_img = cv2.threshold(gray_frame, threshold_value, 255, cv2.THRESH_BINARY_INV)

        # Clean up the binary image
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        morphed_img = cv2.morphologyEx(thresholded_img, cv2.MORPH_OPEN, kernel)
        morphed_img = cv2.morphologyEx(morphed_img, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(morphed_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if MIN_PUPIL_AREA < area < MAX_PUPIL_AREA:
                perimeter = cv2.arcLength(contour, True)
                if perimeter == 0:
                    continue
                circularity = 4 * np.pi * (area / (perimeter * perimeter))
                if circularity > MIN_CIRCULARITY and circularity > best_circularity:
                    best_circularity = circularity
                    ((x, y), radius) = cv2.minEnclosingCircle(contour)
                    best_pupil = ((int(x), int(y)), int(radius))
    return best_pupil


# --- Pupil Size Calculation ---
def calculate_pupil_size_original(pupil_pixel_diameter, distance_mm, sensor_width_mm, resolution_width, focal_length_mm):
    """Calculates the real-world pupil size in mm."""
    if pupil_pixel_diameter is None or pupil_pixel_diameter == 0:
        return 0
    pupil_sensor_size_mm = (pupil_pixel_diameter / resolution_width) * sensor_width_mm
    pupil_real_size_mm = (pupil_sensor_size_mm * distance_mm) / focal_length_mm
    #pupil_real_size_mm = pupil_real_size_mm  * 0.7
    return pupil_real_size_mm

def calculate_pupil_size(pupil_pixel_diameter, distance_mm, sensor_width_mm, resolution_width, focal_length_mm):
    """Calculates the real-world pupil size in mm."""
    # Matched to Sir given file: Returns raw pixel diameter instead of mm conversion
    pupil_real_size_mm = pupil_pixel_diameter
    return pupil_real_size_mm

def reject_and_interpolate_outliers(times, values, jump_frac=10):
    if len(values) < 3:
        return times, values
    t = np.asarray(times, dtype=float)
    y = np.asarray(values, dtype=float)
    good = np.ones_like(y, dtype=bool)
    y_f = y.copy()
    last_good = y_f[0]
    for i in range(1, len(y_f)):
        if last_good <= 0:
            good[i] = False
            continue
        if abs(y_f[i] - last_good) / last_good > jump_frac:
            good[i] = False
        else:
            last_good = y_f[i]
    i = 0
    n = len(y_f)
    # print("Good sizes data:", n)
    while i < n:
        if good[i]:
            i += 1
            continue
        run_start = i
        while i < n and not good[i]:
            i += 1
        run_end = i - 1
        left = run_start - 1
        right = i if i < n else None
        if left >= 0 and right is not None and good[left] and good[right]:
            t0, y0 = t[left], y_f[left]
            t1, y1 = t[right], y_f[right]
            dt = max(t1 - t0, 1e-9)
            for k in range(run_start, run_end + 1):
                alpha = (t[k] - t0) / dt
                y_f[k] = (1 - alpha) * y0 + alpha * y1
        elif left >= 0 and good[left]:
            y_f[run_start:run_end + 1] = y_f[left]
        elif right is not None and good[right]:
            y_f[run_start:run_end + 1] = y_f[right]
        else:
            y_f[:] = np.nan
            break
    
    # Filter out any NaNs that might have been created
    final_mask = ~np.isnan(y_f)
    return t[final_mask].tolist(), y_f[final_mask].tolist()

# --- Pupil Metrics Analysis ---
def analyze_pupil_metrics(time_stamps, pupil_sizes):
    """Analyzes the collected data to find key pupillometry metrics."""
    if not pupil_sizes:
        return (0,) * 7

    initial_diameter = pupil_sizes[0]
    min_diameter = min(pupil_sizes)
    constriction_amplitude = initial_diameter - min_diameter

    min_diameter_index = pupil_sizes.index(min_diameter)
    time_to_min_constriction = time_stamps[min_diameter_index] - time_stamps[0]
    constriction_velocity = (constriction_amplitude / time_to_min_constriction) if time_to_min_constriction > 0 else 0

    latency = 0
    redilation_velocity = 0

    return (
        initial_diameter, min_diameter, constriction_amplitude,
        latency, time_to_min_constriction, constriction_velocity,
        redilation_velocity
    )


# --- helper to compute display metrics ---
def _compute_phase_metrics(times, sizes_mm):
    t = np.asarray(times, dtype=float)
    s = np.asarray(sizes_mm, dtype=float)
    mask = np.isfinite(t) & np.isfinite(s) & (s > 0)
    t, s = t[mask], s[mask]
    if len(s) < 2:
        return {
            "min_size": 0.0, "max_size": 0.0, "pct_change": 0.0,
            "dilation_time": 0.0, "contraction_time": 0.0,
            "dilation_speed": 0.0, "contraction_speed": 0.0
        }

    min_idx = int(np.argmin(s))
    max_idx = int(np.argmax(s))
    min_size = float(s[min_idx]); max_size = float(s[max_idx])

    dilation_time = abs(float(t[max_idx] - t[min_idx]))
    dilation_delta = max_size - min_size
    dilation_speed = (dilation_delta / dilation_time) if dilation_time > 1e-9 else 0.0

    contraction_time = dilation_time
    contraction_delta = max_size - min_size
    contraction_speed = (contraction_delta / contraction_time) if contraction_time > 1e-9 else 0.0

    pct_change = ((max_size - min_size) / max_size * 100.0) if max_size > 1e-9 else 0.0

    return {
        "min_size": round(min_size, 3),
        "max_size": round(max_size, 3),
        "pct_change": round(pct_change, 2),
        "dilation_time": round(dilation_time, 3),
        "contraction_time": round(contraction_time, 3),
        "dilation_speed": round(dilation_speed, 3),
        "contraction_speed": round(contraction_speed, 3),
    }

# Track any figures we show (so your Select button can close them)
LAST_FIGS = []

# --- Separate Figures: GRAPH and TABLE ---
def plot_pupil_dynamics(time_stamps, pupil_sizes, metrics, save_path=None,
                        eye=None, show=True, return_fig=False,
                        plot_graph=True, plot_table=True):
    """
    Draws figures for the graph and/or table.
    - plot_graph: If True, generate the time-series graph.
    - plot_table: If True, generate the metrics table.
    """
    m = _compute_phase_metrics(time_stamps, pupil_sizes)
    created_figs = []
    fig_graph, fig_table = None, None

    # ---------------- Graph Figure ----------------
    if plot_graph:
        fig_graph = plt.figure(figsize=(9, 5), facecolor='black')
        ax = fig_graph.add_subplot(111, facecolor='black')

        # Choose color based on eye side
        line_color = 'yellow' if (eye or '').lower().startswith('l') else 'lime'
        ax.plot(time_stamps, pupil_sizes, label=f"{eye or 'Eye'}",
                color=line_color, linewidth=2)

        # Add min/max horizontal lines
        if m["min_size"] > 0 or m["max_size"] > 0:
            ax.axhline(m["min_size"], linestyle="--", linewidth=1,
                       color='white', label=f"Min: {m['min_size']} mm")
            ax.axhline(m["max_size"], linestyle="--", linewidth=1,
                       color='white', label=f"Max: {m['max_size']} mm")

        # Labels, title, and styling
        ax.set_title("Pupil Size Over Time", color='white')
        ax.set_xlabel("Time (s)", color='white')
        ax.set_ylabel("Pupil Diameter (mm)", color='white')
        ax.grid(True, color='#555555')
        ax.tick_params(colors='white')
        for sp in ax.spines.values():
            sp.set_color('white')

        # Legend with white text
        leg = ax.legend(loc="best", facecolor='black', edgecolor='white')
        for txt in leg.get_texts():
            txt.set_color('white')

        # Keep spacing nice, then **lock y-axis to 0–8 mm**
        fig_graph.tight_layout()
        # ax.set_ylim(0, 8) # Removed to support pixel values (30-50+)
        ax.autoscale(enable=True, axis='y')

        created_figs.append(fig_graph)

    # ---------------- Table Figure ----------------
    if plot_table:
        fig_table = plt.figure(figsize=(7, 5), facecolor='black')
        ax_tbl = fig_table.add_subplot(111, facecolor='black')
        ax_tbl.set_title("Metrics", color='white')
        ax_tbl.axis("off")

        table_rows = [
            ["Min Size (mm)",            f"{m['min_size']:.3f}"],
            ["Max Size (mm)",            f"{m['max_size']:.3f}"],
            ["Percentage Change (%)",    f"{m['pct_change']:.2f}"],
            ["Dilation Time (s)",        f"{m['dilation_time']:.3f}"],
            ["Contraction Time (s)",     f"{m['contraction_time']:.3f}"],
            ["Dilation Speed (mm/s)",    f"{m['dilation_speed']:.3f}"],
            ["Contraction Speed (mm/s)", f"{m['contraction_speed']:.3f}"],
        ]

        table = ax_tbl.table(
            cellText=table_rows,
            colLabels=["Metric", "Value"],
            loc="center",
            colLoc="left",
            cellLoc="left",
            colWidths=[0.6, 0.4],
            edges='closed'
        )
        table.auto_set_font_size(False)
        table.set_fontsize(14)
        table.scale(1.0, 1.35)

        for (r, c), cell in table.get_celld().items():
            cell.set_facecolor('black')
            cell.set_edgecolor('white')
            if r == 0:
                cell.get_text().set_color('white')
                cell.get_text().set_weight('bold')
                cell.set_linewidth(1.2)
            else:
                # Keep value column bright (lime) for readability
                cell.get_text().set_color('lime' if c == 1 else 'white')
                cell.set_linewidth(0.8)

        fig_table.tight_layout()
        created_figs.append(fig_table)

    # ----- Save if path provided -----
    if save_path:
        base, ext = os.path.splitext(save_path)
        if fig_graph:
            fig_graph.savefig(f"{base}_graph{ext or '.png'}",
                              dpi=150, bbox_inches="tight", facecolor='black')
        if fig_table:
            fig_table.savefig(f"{base}_table{ext or '.png'}",
                              dpi=150, bbox_inches="tight", facecolor='black')

    # ----- Show / Return behavior -----
    if show:
        LAST_FIGS.clear()
        LAST_FIGS.extend(created_figs)
        if created_figs:
            plt.show(block=False)
            for fig in created_figs:
                t = fig.canvas.new_timer(interval=5000)  # auto-close after 5 s
                t.add_callback(plt.close, fig)
                t.start()
            plt.pause(0.001)
    elif not return_fig:
        for fig in created_figs:
            plt.close(fig)

    if return_fig:
        return tuple(created_figs)



def close_plot():
    """Close any open plot windows. Returns True if it closed something."""
    closed = False
    try:
        # Close tracked figs first
        global LAST_FIGS
        if LAST_FIGS:
            for f in list(LAST_FIGS):
                if f is not None and plt.fignum_exists(f.number):
                    plt.close(f)
                    closed = True
            LAST_FIGS.clear()

        # Fallback: close any other open figs
        open_figs = plt.get_fignums()
        if open_figs:
            plt.close('all')
            closed = True
    except Exception:
        pass
    return closed

# ==========================================
# FROM PUPILGRAPH.PY
# ==========================================

def render_graph_b64(timestamps, sizes, title="Pupil Dynamics"):
    if not timestamps or not sizes: return None
    try:
        # Dark theme for matplotlib to match the UI
        plt.style.use('dark_background')
        fig = plt.figure(figsize=(6,4), dpi=150)
        ax = fig.add_subplot(111)
        ax.plot(timestamps, sizes, color='#0D6EFD', linewidth=2)
        ax.set_xlabel("Time (s)", color='#E0E0E0')
        ax.set_ylabel("Pupil Size (mm)", color='#E0E0E0')
        ax.set_title(title, color='#FFFFFF', fontweight='bold')
        ax.grid(True, color='#333333', linestyle='--', alpha=0.5)
        # Remove top and right spines
        ax.spines['left'].set_position('zero')
        ax.spines['bottom'].set_position('zero')

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#555555')
        ax.spines['left'].set_color('#555555')
        ax.autoscale(enable=True, axis='y', tight=False)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor='#0B0F19', edgecolor='none')
        plt.close(fig)
        buf.seek(0)
        return "data:image/png;base64," + base64.b64encode(buf.read()).decode()
    except Exception as e:
        print("render_graph_b64 failed:", e)
        return None

def showpupilgraph(pupil_sizes, save_path=None, show=True):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(pupil_sizes, color='green', linewidth=2, marker='o', markersize=2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Formatting
    ax.set_title("Pupil Data Over Time")
    ax.set_xlabel("Frame Number")
    ax.set_ylabel("Pupil Size")
    ax.grid(True, linestyle='--', alpha=0.7)

    if save_path:
        # Don't mangle the path, just use it
        try:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            abs_path = os.path.abspath(save_path)
            print(f"[Saved] Graph saved to {abs_path}")
        except Exception as e:
            print(f"[Error] Failed to save graph to {save_path}: {e}")

    if show:
        plt.show()
    else:
        plt.close(fig)

# ==========================================
# FROM PUPILPROC.PY
# ==========================================

# --- Main Video Processing Function ---
def process_video_and_analyze(video_source, data_queue, stop_event):
    """
    Captures video, detects the pupil, calculates its size,
    sends metrics back to the main process, and saves the raw video
    of the session to local storage.
    """
    is_recording = False
    cap = cv2.VideoCapture(video_source)
    if (video_source!=0):
         is_recording = True
    # Allow the camera sensor to warm up (fixes the "dark frame" issue)

    print("Initializing camera...")
    time.sleep(2.0)
    # 2. Define the exact target size
    width, height = 640, 480
    save_size = (width, height)

    
    # 3. Setup VideoWriter # Using 'XVID' for .avi or 'mp4v' for .mp4
    # === NEW: set up video writer to save the session ===

    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    if not cap.isOpened():
        print(f"Error: Cannot open video source {video_source}")
        return

    
    ts = int(cv2.getTickCount() / cv2.getTickFrequency())
    if platform.system() == "Windows":
        save_dir = "pupil_videos"
        plot_save_dir = "pupil_plots"
        data_save_dir = "pupil_data"
    else:
        save_dir = "/home/parag/pupil_videos"       # <— folder where videos are saved
        plot_save_dir = "/home/parag/pupil_plots"
        data_save_dir = "/home/parag/pupil_data"
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(plot_save_dir, exist_ok=True)
    os.makedirs(data_save_dir, exist_ok=True)

    video_path1 = os.path.join(save_dir, f"{ts}_session.avi")
    video_path2 = os.path.join(save_dir, f"{ts}_session_pro.avi")
    plot_path = os.path.join(plot_save_dir, f"{ts}_graph.png")

    fourcc = cv2.VideoWriter_fourcc(*'XVID')    # codec: XVID → .avi file
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1.0:                               # fallback if FPS not reported
        fps = 60.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_raw = cv2.VideoWriter(video_path1, fourcc, fps, save_size)
    out_timer= cv2.VideoWriter(video_path2, fourcc, fps, save_size)
    print(f"[Video] Saving raw session video to {video_path1}")
    # === END video saving setup ===
    
    start_ticks = 0
    
    frame_count = 0
    if not out_raw.isOpened():
        print("Error: Could not open VideoWriter.")
        exit()
    if not out_timer.isOpened():
        print("Error: Could not open VideoWriter.")
        exit()

    focal_length_mm = 2.45
    sensor_width_mm = 3.6
    resolution_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    distance_mm = 50.8

    time_stamps = []
    pupil_sizes = []
    start_time = cv2.getTickCount()
    if (video_source!=0):
         start_ticks = time.perf_counter()
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip the video upside down (180-degree rotation)
        frame = cv2.flip(frame, 1)      # use -1 for 180 degrees
         # 4. RESIZE FIX: Force the frame to match save_size exactly
        # This prevents the "0KB" or "corrupt file" error
        resized_frame = cv2.resize(frame, save_size, interpolation=cv2.INTER_AREA)
        # --- existing detection logic ---
        pupil_circle = detect_pupil_by_shape(frame)
        pupil_pixel_diameter = 0


        if pupil_circle:
            center, radius = pupil_circle
            
            cv2.circle(frame, center, radius, (0, 255, 0), 2)
            cv2.circle(frame, center, 1, (0, 0, 255), -1)
            cv2.rectangle(frame, (0, 0), (width-1, height-1), (0, 255, 0), 4)
            pupil_pixel_diameter = radius * 2

        display_frame = cv2.resize(frame, save_size, interpolation=cv2.INTER_AREA)
        if is_recording:
            #print("raw", radius)
            pupil_size_mm = calculate_pupil_size(
                pupil_pixel_diameter, distance_mm, sensor_width_mm, resolution_width, focal_length_mm)
            #print("pupilmm",pupil_size_mm)
            if pupil_size_mm > 0:
                current_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
                time_stamps.append(current_time)
                pupil_sizes.append(pupil_size_mm)
                #print("appended", pupil_sizes[-1])
                cv2.putText(display_frame, f"Pupil Size: {pupil_size_mm:.2f} mm", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 127), 2)
                
            elapsed_ms = (time.perf_counter() - start_ticks) * 1000
        
            if elapsed_ms >= 6000:
                is_recording = False
                out_raw.release()
                out_timer.release()
                #print("Recording finished.")
                stop_event.set()
                print("Elaspsed time:", elapsed_ms)
                break
            else:
            
                frame_count += 1
                cv2.putText(display_frame, f"Time: {int(elapsed_ms)}ms", (width-200, 20), 
                                cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 2)
                cv2.putText(display_frame, f"Frame: {frame_count}", (15, height-20), 
                                cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 0), 2)
                out_timer.write(display_frame)
                 # 5. Write the resized frame to the file
                out_raw.write(resized_frame)
        # Show frame preview
        cv2.imshow("Pupil Detection", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') and not is_recording:
            is_recording = True
            start_ticks = time.perf_counter()
            frame_count = 0
           # out_raw = cv2.VideoWriter('original.avi', fourcc, 20.0, save_size)
           # out_timer = cv2.VideoWriter('timer_with_border.avi', fourcc, 20.0, save_size)
           # print("Recording...")
        if key in [ord('q'), 27] or \
           cv2.getWindowProperty("Pupil Detection", cv2.WND_PROP_VISIBLE) < 1:
            stop_event.set()
            break

    # === NEW: clean up and close the saved video file ===
    cap.release()
    #out.release()
    if out_raw: out_raw.release()
    if out_timer: out_timer.release()
    print(f"[Video] Videos saved successfully: {video_path1}, {video_path2}")
    cv2.destroyAllWindows()
    # === END video saving ===

    # [THIS IS THE NEW CODE TO USE]

    # --- NEW processing & existing metrics logic ---
    if not pupil_sizes or not time_stamps:
        print("Could not extract any valid pupil data from the video.")
        data_queue.put(([], [], [])) # Send empty data
        return # Exit early

    print("Analyzing results... Filtering outliers and smoothing data.")
    
    # 1. Reject outliers (from PC code)
    #    !! IMPORTANT: You must copy the reject_and_interpolate_outliers function
    #    !! from your PC code into this RPi file for this line to work.
    time_stamps_proc, pupil_sizes_filtered = reject_and_interpolate_outliers(time_stamps, pupil_sizes, jump_frac=1)
    #time_stamps_proc=time_stamps
    #pupil_sizes_filtered=pupil_sizes
    # 2. Apply 5-point moving average (from PC code)
    # Check if there's still data left after filtering
    if not pupil_sizes_filtered:
        print("No valid data remaining after filtering outliers.")
        data_queue.put(([], [], []))
        return

    unsmoothed_sizes = np.convolve(pupil_sizes_filtered, np.ones(5) / 5, mode='valid').tolist()      #change to valid mode
    smoothed_sizes = [round(x, 4) for x in unsmoothed_sizes]
    del time_stamps_proc[:2]
    del time_stamps_proc[-2:]
    time_stamps_rounded = [round(x, 4) for x in time_stamps_proc]
    # Now, use the SMOOTHED data for metrics, queue, and saving
    metrics = analyze_pupil_metrics(time_stamps_proc, smoothed_sizes)
    m = _compute_phase_metrics(time_stamps_proc, smoothed_sizes)
    
    table_rows = [
        ["Min Size (mm)",            f"{m['min_size']:.3f}"],
        ["Max Size (mm)",            f"{m['max_size']:.3f}"],
        ["Percentage Change (%)",    f"{m['pct_change']:.2f}"],
        ["Dilation Time (s)",        f"{m['dilation_time']:.3f}"],
        ["Contraction Time (s)",     f"{m['contraction_time']:.3f}"],
        ["Dilation Speed (mm/s)",    f"{m['dilation_speed']:.3f}"],
        ["Contraction Speed (mm/s)", f"{m['contraction_speed']:.3f}"],
    ]
    
    # IMPORTANT: Put the SMOOTHED data in the queue
    # Added video_path to the tuple

    #data_queue.put((time_stamps_proc, smoothed_sizes, table_rows, video_path))
    
    print("Video processing complete.")
    print("length", len(smoothed_sizes))
    print(smoothed_sizes)
    #print(time_stamps_rounded)
    print (m)
    # === Save data locally ===
    # Use the data_save_dir defined at the top
    
    # 1. Save Raw Data + Count
    data_file_path = os.path.join(data_save_dir, f"{ts}_pupil_values.txt")
    total_count = len(smoothed_sizes)
    
    with open(data_file_path, "w") as f:
        # Write all data points
        for val in smoothed_sizes:
            f.write(f"{val}\n")
        # Write count at the end
        f.write(f"Count: {total_count}\n")
        
    # 2. Save Metrics Dictionary
    metrics_file_path = os.path.join(data_save_dir, f"{ts}_pupil_metrics.txt")
    
    with open(metrics_file_path, "w") as f:
        for key, value in m.items():
            f.write(f"{key}: {value}\n")
    
    print(f"[Saved] Pupil values saved to {data_file_path}")
    print(f"[Saved] Metrics saved to {metrics_file_path}")

    showpupilgraph(smoothed_sizes, save_path=plot_path)


if __name__ == '__main__':
    class DummyEvent:
        def is_set(self): return False
        def set(self): pass

    class DummyQueue:
        def put(self, data):
            print("Data put in dummy queue.")
            time_stamps, pupil_sizes, metrics = data
            if time_stamps:
                # Show separate Graph + Table windows in standalone mode
                plot_pupil_dynamics(
                    time_stamps, pupil_sizes, metrics,
                    save_path=None, eye='Left', show=True, return_fig=False
                )

    print("Running pupil_processing.py in standalone test mode...")
    video_file_path = 'pupil_videos/eye1.avi'
    video_file_path=0   
    process_video_and_analyze(video_file_path, DummyQueue(), DummyEvent())
