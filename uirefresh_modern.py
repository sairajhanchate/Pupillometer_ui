import tkinter as tk
from tkinter import font, messagebox
import multiprocessing
import time, platform
import os
import base64
import requests
import threading
from datetime import datetime
import io
import matplotlib
matplotlib.use("Agg")  # render off-screen (no popups)
import matplotlib.pyplot as plt
from PIL import Image, ImageTk
import cv2
import pupil_processing
import numpy as np
import os 
import time
from os.path import exists as os_path_exists
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
import math

# --- API endpoint config ---
PATIENTS_API_URL = os.environ.get(
    'PATIENTS_API_URL',
    'http://192.168.0.114:3000/api/active_patient'
)

METRICS_API_URL = os.environ.get(
    "METRICS_API_URL",
    "http://192.168.0.114:3000/api/store_report"
)

def make_metrics_payload(m, eye=None, extra=None):
    payload = {
        "timestamp": int(time.time()),
        "device": {"model": "Raspberry Pi 5", "platform": platform.platform()},
        "metrics": {
            "min_size_mm": float(m["min_size"]),
            "max_size_mm": float(m["max_size"]),
            "percentage_change_pct": float(m["pct_change"]),
            "dilation_time_s": float(m["dilation_time"]),
            "contraction_time_s": float(m["contraction_time"]),
            "dilation_speed_mm_s": float(m["dilation_speed"]),
            "contraction_speed_mm_s": float(m["contraction_speed"]),
        }
    }
    if eye:
        payload["eye"] = eye
    if extra:
        payload.update(extra)
    return payload

def send_metrics_json(payload):
    try:
        resp = requests.post(METRICS_API_URL, json=payload, timeout=10)
        resp.raise_for_status()
        try:
            return resp.json()
        except ValueError:
            return resp.text
    except Exception as e:
        print("Upload failed:", e)
        return {"error": str(e)}

TABLE_API_URL = os.environ.get(
    "TABLE_API_URL",
    "http://192.168.0.114:3000/api/store_report"
)

SAVE_DIR = "pupil_plots"  # Changed to relative path for Windows/testing compatibility
if platform.system() == "Linux":
    SAVE_DIR = "/home/parag/pupil_plots"
os.makedirs(SAVE_DIR, exist_ok=True)

def send_table_rows(table_rows, patient_id=None, eye=None):
    table_dict = {label: value for label, value in table_rows}
    payload = {
        "patient_id": patient_id,
        "eye": eye,
        "table": table_dict,
        "timestamp": int(time.time()),
    }
    try:
        resp = requests.post(TABLE_API_URL, json=payload, timeout=10)
        resp.raise_for_status()
        try:
            return resp.json()
        except ValueError:
            return resp.text
    except Exception as e:
        print("Table upload failed:", e)
        return {"error": str(e)}

# -------- Mock GPIO when not on Raspberry Pi --------
try:
    import RPi.GPIO as GPIO
    import IR
except (ImportError, RuntimeError):
    # print("Warning: RPi.GPIO or IR module not found. Using mock GPIO.")
    class MockGPIO:
        BCM="bcm"; IN="in"; PUD_UP="pud_up"; FALLING="falling"
        def setmode(self,m):pass
        def setup(self,p,d,pull_up_down=None):pass
        def add_event_detect(self,p,e,callback,bouncetime):pass
        def cleanup(self):print("Mock GPIO cleanup")
    GPIO=MockGPIO()
    class MockIRController:
        def setup(self):print("Mock IR setup")
        def turn_on_ir(self):print("Mock IR ON")
        def turn_off_ir(self):print("Mock IR OFF")
        def blink_flash(self,duration=0.1, **kwargs):print("Mock Flash blink")
        def cleanup(self):print("Mock IR cleanup")
    class IR: IRController=MockIRController


def table_rows_to_m(rows):
    label_map={
        "Min Size (mm)":"min_size","Max Size (mm)":"max_size",
        "Percentage Change (%)":"pct_change",
        "Dilation Time (s)":"dilation_time","Contraction Time (s)":"contraction_time",
        "Dilation Speed (mm/s)":"dilation_speed","Contraction Speed (mm/s)":"contraction_speed"}
    m={}
    for label,val in rows:
        key=label_map.get(label)
        if not key: continue
        s=str(val).replace("%","").strip()
        try:m[key]=float(s)
        except: m[key]=None
    return m

def rows_to_dict(table_rows, image_url=None):
    mapping={
        "Min Size (mm)":"Min_Size","Max Size (mm)":"Max_Size",
        "Percentage Change (%)":"Percentage","Dilation Time (s)":"Dilation_Time",
        "Dilation Speed (mm/s)":"Dilation_Speed","Contraction Time (s)":"Contraction_Time",
        "Contraction Speed (mm/s)":"Contraction_Speed"}
    result={}
    for label,value in table_rows:
        key=mapping.get(label)
        if key: result[key]=value
    if image_url: result["image"]=image_url
    return result

def render_graph_b64(timestamps,sizes,title="Pupil Dynamics"):
    if not timestamps or not sizes: return None
    try:
        # Dark theme for matplotlib to match the UI
        plt.style.use('dark_background')
        fig=plt.figure(figsize=(6,4),dpi=150)
        ax=fig.add_subplot(111)
        ax.plot(timestamps,sizes, color='#0D6EFD', linewidth=2)
        ax.set_xlabel("Time (s)", color='#E0E0E0')
        ax.set_ylabel("Pupil Size (mm)", color='#E0E0E0')
        ax.set_title(title, color='#FFFFFF', fontweight='bold')
        ax.grid(True, color='#333333', linestyle='--', alpha=0.5)
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#555555')
        ax.spines['left'].set_color('#555555')
        
        fig.tight_layout()
        buf=io.BytesIO()
        fig.savefig(buf,format="png", facecolor='#0B0F19', edgecolor='none')
        plt.close(fig)
        buf.seek(0)
        return "data:image/png;base64,"+base64.b64encode(buf.read()).decode()
    except Exception as e:
        print("render_graph_b64 failed:",e)
        return None

def _clamp(x,lo=0.0,hi=1.0): return max(lo,min(hi,x))
def _to_float_safe(v):
    try: return float(str(v).replace("%","").strip())
    except: return None

def augment_metrics_with_pri(rows):
    labels=dict(rows)
    pct=_to_float_safe(labels.get("Percentage Change (%)"))
    d_speed=_to_float_safe(labels.get("Dilation Speed (mm/s)"))
    c_speed=_to_float_safe(labels.get("Contraction Speed (mm/s)"))
    d_time=_to_float_safe(labels.get("Dilation Time (s)"))
    c_time=_to_float_safe(labels.get("Contraction Time (s)"))
    comps=[]
    if pct is not None: comps.append(_clamp(pct/50.0))
    sp=[v for v in (d_speed,c_speed) if v is not None]
    if sp: comps.append(_clamp(sum(sp)/len(sp)/3.0))
    tm=[v for v in (d_time,c_time) if v is not None]
    if tm: comps.append(_clamp((2.0-sum(tm)/len(tm))/2.0))
    if not comps: return rows
    pri=round(5.0*sum(comps)/len(comps),1)
    label="Normal" if pri>=3 else "Borderline" if pri>=1 else "Abnormal"
    return rows+[("Reactivity Index (PRI)",f"{pri:.1f} / 5 → {label}")]

# ---------------- Main App ----------------
class PupillometerApp:
    def __init__(self, root):
        self.root=root
        self.root.title("Pupillometer ID-300")
        self.ir_controller=IR.IRController()
        
        # Setup IR controller hardware
        try:
            self.ir_controller.setup()
            print("IR Controller: Hardware initialized successfully")
        except Exception as e:
            print(f"IR Controller: Setup failed (non-critical if on PC): {e}")

        # --- Color Palette ---
        self.colors={
            "bg_primary": "#1A1D2B",    # Dark Navy (Main Background)
            "bg_header": "#144272",     # Header Blue
            "accent_teal": "#1ABC9C",   # Teal (Start / Confirm)
            "accent_green": "#2ECC71",  # Green (Refresh / New)
            "accent_orange": "#E67E22", # Orange (Settings / Back)
            "accent_blue": "#3498DB",   # Blue (Power / Action)
            "accent_red": "#E74C3C",    # Red (Stop / Cancel)
            "text": "#FFFFFF",          # White Text
            "text_gray": "#BDC3C7",     # Gray Text
            "disabled": "#34495E",      # Disabled State
            "accent_secondary": "#95A5A6", # Gray (Secondary actions)
            "bg_secondary": "#2C3E50",  # Alternating rows
            "border": "#34495E",
            "success": "#2ECC71",
            "available": "#3498DB",
            "warning": "#F39C12",
            "danger": "#E74C3C",
            "text_light": "#FFFFFF",
            "text_secondary": "#BDC3C7"
        }

        # --- Typography (Scaled for 480x320) ---
        base_font = "Segoe UI" if platform.system() == "Windows" else "Helvetica"
        self.fonts={
            "header": font.Font(family=base_font, size=20, weight="bold"),
            "subheader": font.Font(family=base_font, size=16, weight="bold"),
            "label": font.Font(family=base_font, size=12),
            "button": font.Font(family=base_font, size=14, weight="bold"),
            "time": font.Font(family=base_font, size=16, weight="bold"),
            "small": font.Font(family=base_font, size=10),
        }

        self.nav_map={}
        self.focused_widget=None
        self.active_frame_widgets=[]
        self.setup_gpio_controls()

        self.process=None
        self.data_queue=multiprocessing.Queue()
        self.stop_event=multiprocessing.Event()

        self.patients=[]
        self.fetch_patients_from_api()
        self.reset_session_state()

        # Camera Persistence
        self.camera = None
        self.camera_loading = False
        # self.init_camera_background() # Old loader

        self.container=tk.Frame(root, bg=self.colors['bg_primary'])
        self.container.pack(fill="both", expand=True)
        self.container.grid_rowconfigure(1,weight=1) 
        self.container.grid_columnconfigure(0,weight=1)

        # Common Header (Reduced height for small screen)
        self.header = Header(self.container, self)
        self.header.grid(row=0, column=0, sticky="ew")

        # Page Container
        self.page_container = tk.Frame(self.container, bg=self.colors['bg_primary'])
        self.page_container.grid(row=1, column=0, sticky="nsew")
        self.page_container.grid_rowconfigure(0, weight=1)
        self.page_container.grid_columnconfigure(0, weight=1)

        self.current_page=None
        self.current_frame=None
        self.frames = {}
        for F in (SelectPatientPage, AssessmentPage, CameraPreviewPage,
                  InterimReportPage, FinalReportPage, GraphPage,
                  SettingsPage, PatientEntryPage):
            f = F(self.page_container, self)
            self.frames[F] = f
            f.grid(row=0, column=0, sticky="nsew")

        self.root.protocol("WM_DELETE_WINDOW",self.on_closing)
        
        # Initialize Camera Service AFTER UI setup
        self.init_camera_service() 
        
        self.show_frame(SelectPatientPage)

    def setup_gpio_controls(self):
        self.bind_keyboard_events()
        self.gpio_buttons = []
        
        try:
            from gpiozero import Button
            # --- New 4-Button Logic Map for Pi 5 ---
            # Pin 5 (Up)    -> 'toggle_row' (Jump between Top/Bottom)
            # Pin 6 (Down)  -> 'select' (Enter/Click)
            # Pin 20 (Left) -> 'left'
            # Pin 21 (Right)-> 'right'
            pin_actions = {5: 'toggle_row', 6: 'select', 20: 'left', 21: 'right'}
            
            print("GPIO: Init Pi 5 (4-Button Simple Mode)")
            print("      Up=Toggle Row, Down=Select, Left/Right=Nav")

            for pin, action in pin_actions.items():
                btn = Button(pin, pull_up=True, bounce_time=0.1)
                # Use simple press handler
                btn.when_pressed = lambda a=action: self.root.after(0, lambda: self.handle_gpio_input(a))
                self.gpio_buttons.append(btn)
                
        except Exception as e:
            print(f"GPIO Init Failed (Using Keyboard Only): {e}")

    def bind_keyboard_events(self):
        self.root.bind("<Left>", lambda e: self.navigate('left') or "break")
        self.root.bind("<Right>", lambda e: self.navigate('right') or "break")
        self.root.bind("<Up>", lambda e: self.navigate('up') or "break")
        self.root.bind("<Down>", lambda e: self.navigate('down') or "break")
        self.root.bind("<Return>", lambda e: self.select_widget() or "break")

    def handle_gpio_input(self, action):
        print(f"GPIO Action: {action}")
        if action == 'select':
            self.select_widget()
        elif action == 'toggle_row':
            self.navigate_vertical_toggle()
        else:
            self.navigate_simple(action)

    def highlight_widget(self):
        """
        Refreshes visual state of all interactive widgets on the current page.
        - Updates 'AppIconBtn' styles (focus ring, colors).
        - Updates Listbox style.
        - Handles standard tk.Button fallback if needed.
        """
        if not self.active_frame_widgets: return

        # Iterate over both active widgets and footer buttons to ensure full coverage
        widgets_to_check = set(self.active_frame_widgets)
        if hasattr(self.current_frame, 'footer_buttons'):
            widgets_to_check.update(self.current_frame.footer_buttons)

        for w in widgets_to_check:
            is_focused = (w == self.focused_widget)
            
            # A. AppIconBtn Handler
            if hasattr(w, 'set_focus'):
                # Only show focus if widget is enabled
                state = w.cget('state') if hasattr(w, 'cget') else 'normal'
                w.set_focus(is_focused and state != 'disabled')
                
            # B. Standard Button Handler (Fallback)
            elif isinstance(w, tk.Button):
                state = str(w['state']) # standard tk way
                if is_focused and state != 'disabled':
                    try: w.config(relief="solid", bd=3, highlightbackground="white")
                    except: pass
                else:
                    try: w.config(relief="flat", bd=0)
                    except: pass
                    
        # 2. Listbox Special Handler
        if isinstance(self.focused_widget, tk.Listbox):
             self.focused_widget.config(bg=self.colors['bg_secondary'])

    def navigate_vertical_toggle(self):
        """
        Special logic for 'Up' button:
        - Toggles focus between the 'Content Area' (Top) and 'Footer Buttons' (Bottom).
        - If the page has NO top content (only footer), Up button does nothing (or could loop).
        """
        if not self.active_frame_widgets: return
        
        # 1. initialize if not focused
        if not self.focused_widget:
            self.focused_widget = next((w for w in self.active_frame_widgets if w.cget('state')!='disabled'), self.active_frame_widgets[0])
            self.highlight_widget(); return

        # 2. Smart Zone Detection
        footer_buttons = getattr(self.current_frame, 'footer_buttons', [])
        
        # Split widgets into Top (not in footer) and Bottom (in footer)
        top_widgets = [w for w in self.active_frame_widgets if w not in footer_buttons]
        bottom_widgets = [w for w in self.active_frame_widgets if w in footer_buttons]
        
        if not top_widgets or not bottom_widgets:
            # Only one zone exists (e.g. AssessmentPage has only footer buttons in nav list)
            # In this case, 'Toggle Row' doesn't make sense. 
            # We can ignore it, or treat it as a wrap-around linear move?
            # User expectation: "using button left and right we can navigate". 
            # So Up (Toggle) should probably do nothing to avoid confusion.
            return 
            
        current_is_bottom = (self.focused_widget in bottom_widgets)
        
        target_widget = None
        if current_is_bottom:
            # Go Top (Try to preserve index relative to list, or just first?)
            # Just go to first available top widget
            candidates = [w for w in top_widgets if w.cget('state') != 'disabled']
            if candidates: target_widget = candidates[0]
        else:
            # Go Bottom
            candidates = [w for w in bottom_widgets if w.cget('state') != 'disabled']
            if candidates: target_widget = candidates[0]
            
        if target_widget:
            self.focused_widget = target_widget
            self.highlight_widget()

    def navigate_simple(self, direction):
        """
        Simple Left/Right navigation through the linear list of widgets.
        """
        if not self.active_frame_widgets: return
        
        if not self.focused_widget:
            self.focused_widget = next((w for w in self.active_frame_widgets if w.cget('state')!='disabled'), self.active_frame_widgets[0])
            self.highlight_widget(); return

        try: idx = self.active_frame_widgets.index(self.focused_widget)
        except: idx = 0
            
        count = len(self.active_frame_widgets)
        if direction == 'right':
            new_idx = (idx + 1) % count
        elif direction == 'left':
            new_idx = (idx - 1 + count) % count
        else:
            return
            
        # Skip disabled items
        original_new_idx = new_idx
        while self.active_frame_widgets[new_idx].cget('state') == 'disabled':
            if direction == 'right':
                new_idx = (new_idx + 1) % count
            else:
                new_idx = (new_idx - 1 + count) % count
            if new_idx == original_new_idx: break # all disabled
            
        self.focused_widget = self.active_frame_widgets[new_idx]
        self.highlight_widget()
    
    def navigate(self, d):
        # Stub for keyboard events using the new system
        if d == 'up':
            self.navigate_vertical_toggle()
        elif d in ('left', 'right'):
            self.navigate_simple(d)
        elif d == 'down':
             # Keyboard 'Down' key can arguably be Select, or just ignored if we follow hardware strictness.
             # BUT for usability, let's make keyboard 'Down' match hardware 'Down' = SELECT
             self.select_widget()

    def select_widget(self):
        if self.focused_widget:
            if isinstance(self.focused_widget, tk.Listbox):
                 # Helper to "Action" the listbox
                 # For SelectPatientPage, "action" might mean proceeding or just being valid.
                 # User might press "Select" (Pin 26) on a patient.
                 # We probably want to trigger "Proceed" if a patient is selected?
                 # OR, simply do nothing (selection is enough).
                 # Let's invoke the explicit proceed logic if needed.
                 pass 
            elif hasattr(self.focused_widget, 'invoke'):
                self.focused_widget.invoke()
            elif hasattr(self.focused_widget, 'animate_click'):
                self.focused_widget.animate_click()

    def refresh_navigation(self):
        if self.current_frame:
             self.nav_map = self.current_frame.get_nav_map()
             self.active_frame_widgets = self.current_frame.get_nav_widgets()
             if self.focused_widget not in self.active_frame_widgets:
                  self.focused_widget = next((w for w in self.active_frame_widgets if w.cget('state')!='disabled'), None)
                  self.highlight_widget()
                  if self.focused_widget: self.focused_widget.focus_set()

    def select_widget(self):
        if self.focused_widget:
            if isinstance(self.focused_widget, tk.Listbox):
                if hasattr(self.current_frame, 'proceed_btn'):
                    self.current_frame.proceed_btn.invoke()
                elif hasattr(self.current_frame, 'btn_start'): pass
            elif hasattr(self.focused_widget,'invoke'):
                self.focused_widget.invoke()

    def show_frame(self,page):
        f=self.frames[page]
        if hasattr(f,"update_content"): f.update_content()
        f.tkraise()
        self.current_page=page; self.current_frame=f
        self.nav_map=f.get_nav_map()
        self.active_frame_widgets=f.get_nav_widgets()
        
        self.footer_mode = False 
        self.focused_widget=next((w for w in self.active_frame_widgets if w.cget('state')!='disabled'),None)
        
        if page in (AssessmentPage, CameraPreviewPage, 
                    InterimReportPage, FinalReportPage, GraphPage, SettingsPage):
             self.footer_mode = True
        else:
             self.footer_mode = False

        self.focused_widget=next((w for w in self.active_frame_widgets if w.cget('state')!='disabled'),None)
        
        title_map = {
            SelectPatientPage: "READY TO SCAN",
            PatientEntryPage: "ENTER DETAILS",
            AssessmentPage: "PATIENT ASSESSMENT",
            CameraPreviewPage: "CAMERA PREVIEW",
            InterimReportPage: "INTERIM REPORT",
            FinalReportPage: "FINAL REPORT",
            GraphPage: "GRAPH VIEW",
            SettingsPage: "SETTINGS"
        }
        self.header.set_title(title_map.get(page, "Pupillometer"))
        
        if page == CameraPreviewPage:
             self.header.grid_remove()
             self.container.grid_rowconfigure(0, weight=0) 
        elif page in (InterimReportPage, FinalReportPage):
             self.header.grid()
             self.header.set_compact(True)
             self.container.grid_rowconfigure(0, weight=0)
        else:
             self.header.grid()
             self.header.set_compact(False)
             self.container.grid_rowconfigure(0, weight=0)

        self.highlight_widget()
        if self.focused_widget: self.focused_widget.focus_set()

    def fetch_patients_from_api(self):
        try:
            r=requests.get(PATIENTS_API_URL,timeout=5); r.raise_for_status()
            data=r.json()
            if isinstance(data,dict) and 'data' in data: data=data['data']
            self.patients=[{'PatientId':p.get('PatientId'),
                            'name':(p.get('Name') or p.get('name') or '').strip()}
                           for p in data if p.get('PatientId') and (p.get('Name') or p.get('name'))]
            return len(self.patients)
        except Exception as e:
            print(f"Patient Database: Offline (Using local/mock mode)")
            return None

    def select_patient(self,p):
        self.reset_session_state()
        self.current_patient=p
        print(f"Selected patient {p.get('name')} id={p.get('PatientId')}")
        self.show_frame(AssessmentPage)

    def go_home(self):
        self.reset_session_state()
        self.show_frame(SelectPatientPage)
        try:
            self.ir_controller.turn_off_ir()
            # self.ir_controller.cleanup() # CRITICAL: Do not cleanup GPIO here, it kills buttons!
        except: pass
        self.show_frame(SelectPatientPage)

    def show_camera_preview(self, eye):
        preview = self.frames[CameraPreviewPage]    
        preview.start_preview(eye)
        self.show_frame(CameraPreviewPage)

    def play_video(self, video_path, on_complete=None):
        """ Plays the recorded video using OpenCV in a new thread with callback support """
        if not video_path or not os.path.exists(video_path):
            print("Video path not found:", video_path)
            if on_complete: self.root.after(0, on_complete)
            return
        
        def _play():
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print("Could not open video file.")
                if on_complete: self.root.after(0, on_complete)
                return
            
            win_name = "Session Replay"
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                cv2.imshow(win_name, frame)
                if cv2.waitKey(25) & 0xFF == 27: break
            
            cap.release()
            cv2.destroyWindow(win_name)
            
            if on_complete:
                 self.root.after(0, on_complete)

        threading.Thread(target=_play, daemon=True).start()

    def release_camera(self):
        if self.camera and not self.running:
             self.camera.release()
             self.camera = None

    def reset_session_state(self):
        self.current_patient=None
        self.current_eye=None
        self.last_analysis_result=None
        self.left_eye_results=None
        self.right_eye_results=None
        self.left_m=None
        self.right_m=None
        self.is_cancelled=False

    # ---------- Shared Camera & Recorder Service ----------
    def init_camera_service(self):
        self.camera_lock = threading.Lock()
        self.camera = None
        self.latest_frame = None
        self.running = True
        self.recording_active = False
        self.recording_lock = threading.Lock() # Protects recording_writer
        self.recording_data = [] # Stores (timestamp, size)
        self.recording_writer = None
        self.stop_signal = False
        
        # Start background capture thread
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        
        # Start UI update loop
        # Start UI update loop
        self.update_ui_loop()

    def _capture_loop(self):
        # Initialize Camera
        # Use CAP_DSHOW on Windows for faster startup
        # Use CAP_DSHOW on Windows, CAP_V4L2 on Linux/Pi
        if platform.system() == "Windows":
             backend = cv2.CAP_DSHOW
        elif platform.system() == "Linux":
             backend = cv2.CAP_V4L2
        else:
             backend = cv2.CAP_ANY
        
        self.camera = cv2.VideoCapture(0, backend)
        
        # Warmup
        if self.camera.isOpened():
             self.camera.read()

        if self.camera.isOpened():
             self.camera.read()

        # import realtime # Import analysis tools (Removed)
        
        start_rec_time = 0
        
        while self.running:
            if self.camera and self.camera.isOpened():
                ret, frame = self.camera.read()
                if ret:
                    # Thread-safe frame update
                    with self.camera_lock:
                        # Flip to match pupilproc.py
                        self.latest_frame = cv2.flip(frame, 1)
                        # self.latest_frame = frame.copy() # Old no-flip

                        
                    # --- Recording Logic ---
                    # Use Lock to prevent race condition with stop_realtime
                    if self.recording_active:
                         try:
                             with self.recording_lock:
                                 if self.recording_active and self.recording_writer:
                                      # Resize to specific size if needed, but pupil_processing expects strict size?
                                      # pupil_processing uses 640x480.
                                      if frame.shape[1] != 640 or frame.shape[0] != 480:
                                           frame_resized = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
                                      else:
                                           frame_resized = frame

                                      self.recording_writer.write(frame_resized)
                         except Exception as e:
                             print(f"Recording Error in Loop: {e}")
                         
                         # 2. Analyze (For Preview Overlay only - NOT for final data)
                         # Use current time relative to start
                         # now = time.time()
                         # t = now - start_rec_time
                         
                         # Detect
                         # pupil_circle = pupil_processing.detect_pupil_by_shape(frame)
                         # size = 0.0
                         # if pupil_circle:
                         #     _, radius = pupil_circle
                         #     # Hardcoded calibration params (matching pupil_processing.py)
                         #     # focal_length_mm = 2.45, sensor_width_mm = 3.6, distance_mm = 50.8
                         #     size = pupil_processing.calculate_pupil_size(radius*2, 50.8, 3.6, frame.shape[1], 2.45)
                         
                         # self.recording_data.append((t, size))
                         # NOTE: We are NOT appending to recording_data here anymore. 
                         # We process the SAVED video later for accuracy and sync.
                         pass
                         
                else:
                    time.sleep(0.01) # Camera error retry wait
            else:
                 time.sleep(0.1) # Re-init wait

    def update_ui_loop(self):
        # Update CameraPreviewPage if active
        if self.current_page == CameraPreviewPage:
             with self.camera_lock:
                 frame = self.latest_frame
             
             if frame is not None:
                  self.frames[CameraPreviewPage].update_image(frame)
        
        self.root.after(30, self.update_ui_loop) # ~30 FPS UI

    def start_realtime(self, eye):
        self.current_eye = eye
        self.is_cancelled = False
        
        # Prepare Recording
        ts = int(time.time())
        # Use pupil_processing paths logic if possible, or just fixed path
        # pupil_processing uses: save_dir = "pupil_videos" (Windows)
        save_dir = "pupil_videos"
        os.makedirs(save_dir, exist_ok=True)
        self.video_path = f"{save_dir}/{ts}_session.avi"
        self.processed_video_path = f"{save_dir}/{ts}_session_pro.avi"
        
        # Ensure 'pupil_data' dir exists for text files
        os.makedirs("pupil_data", exist_ok=True)
        self.values_path = f"pupil_data/{ts}_pupil_values.txt"
        self.metrics_path = f"pupil_data/{ts}_pupil_metrics.txt"
        
        self.graph_path = f"pupil_plots/{ts}_graph.png"
        
        # Setup Video Writer
        w, h = 640, 480 # Force 640x480 as per pupil_processing requirement
        
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        
        with self.recording_lock:
             self.recording_writer = cv2.VideoWriter(self.video_path, fourcc, 20.0, (w, h))
             self.recording_data = [] # Unused for final calc, but kept for safety
             self.recording_active = True
        
        # Launch IR Sequence in Parallel
        threading.Thread(target=self._ir_sequence_wrapper, daemon=True).start()

    def _ir_sequence_wrapper(self):
         """
         Hardware sequence timing:
         1. Start Recording (Already active)
         2. Wait 1 second
         3. Flash LED blink
         4. Wait 5 seconds (Total 6s recording)
         5. Stop
         """
         try:
             print("IR Sequence: Starting (Recording Active)")
             
             # Turn ON IR illumination if not already
             self.ir_controller.turn_on_ir()
             
             # Wait 1 second (Baseline)
             print("IR Sequence: Recording pre-flash baseline (1s)...")
             time.sleep(1.0)
             
             # Flash to trigger pupil constriction
             print("IR Sequence: Flashing...")
             self.ir_controller.blink_flash(duration=0.2, brightness=10)
             
             # Record for 4.8 more seconds (Total 6s: 1.0 + 0.2 + 4.8)
             print("IR Sequence: Recording post-flash response (4.8s)...")
             time.sleep(4.8)
             
             # Turn OFF IR
             print("IR Sequence: IR OFF")
             self.ir_controller.turn_off_ir()
             
         except Exception as e:
             print(f"IR Sequence Error: {e}")
             try:
                 self.ir_controller.turn_off_ir()
             except:
                 pass
         
         # Stop recording and process
         print("IR Sequence: Complete, stopping recording...")
         self.stop_realtime()

    def stop_realtime(self):
        print("Stopping Realtime...")
        with self.recording_lock:
             self.recording_active = False
             if self.recording_writer:
                  self.recording_writer.release()
             self.recording_writer = None
        
        # Schedule processing on main thread
        self.root.after(0, self._finalize_results)

    def cancel_realtime(self):
         self.recording_active = False
         if self.recording_writer:
             self.recording_writer.release()
             self.recording_writer = None
         # Reset UI
         if CameraPreviewPage in self.frames:
              self.frames[CameraPreviewPage].stop_processing_and_reset()

    def process_results(self):
         # Run in main thread or callback? better schedule it
         self.root.after(0, self._finalize_results)

    def _finalize_results(self):
         # Start processing thread
         threading.Thread(target=self._finalize_results_thread, daemon=True).start()

    def _finalize_results_thread(self):
         # --- POST-PROCESSING PIPELINE (Background Thread) ---
         print("Processing real session data (Post-Process from Video)...")
         
         # Update UI to show processing status (Thread-safe call)
         if CameraPreviewPage in self.frames:
            self.root.after(0, lambda: self.frames[CameraPreviewPage].show_processing_status("Processing Video..."))

         video_input = self.video_path
         video_output = self.processed_video_path
         
         if not os.path.exists(video_input):
              print("Error: No video file found to process.")
              self.last_analysis_result = None
              self.root.after(0, lambda: self.show_frame(AssessmentPage))
              return
         
         # 1. Open Video for Reading
         cap = cv2.VideoCapture(video_input)
         if not cap.isOpened():
             print("Error: Could not open video file.")
             self.last_analysis_result = None
             self.root.after(0, lambda: self.show_frame(AssessmentPage))
             return
         
         # 2. Setup Video Writer for Processed Output
         fourcc = cv2.VideoWriter_fourcc(*'XVID')
         fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
         width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
         height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
         
         # Ensure dimensions are valid
         if width == 0 or height == 0:
             width, height = 640, 480 

         out_pro = cv2.VideoWriter(video_output, fourcc, fps, (width, height))
         
         # DEBUG LOGGING: Check Input Video Stats
         total_frames_in_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
         print(f"[DEBUG] Video Analysis: Input={video_input}, FPS={fps}, TotalFrames={total_frames_in_file}, Duration={total_frames_in_file/fps:.2f}s")
         
         # 3. Calibration Params
         focal_length_mm = 2.45
         sensor_width_mm = 3.6
         distance_mm = 50.8
         resolution_width = width
         
         time_stamps = []
         pupil_sizes = []
         frame_idx = 0
         raw_detections = 0

         
         while True:
             ret, frame = cap.read()
             if not ret: break
             
             # Detect
             pupil_circle = pupil_processing.detect_pupil_by_shape(frame)
             pupil_pixel_diameter = 0
             
             # Draw Overlay
             display_frame = frame.copy()
             
             if pupil_circle:
                 raw_detections += 1
                 center, radius = pupil_circle
                 cv2.circle(display_frame, center, radius, (0, 255, 0), 2) # Green Circle
                 cv2.circle(display_frame, center, 1, (0, 0, 255), -1)     # Red Center
                 pupil_pixel_diameter = radius * 2

             # Green Border used in pupil_processing
             cv2.rectangle(display_frame, (0, 0), (width-1, height-1), (0, 255, 0), 4)

             # Calculate Size
             pupil_size_mm = pupil_processing.calculate_pupil_size(
                 pupil_pixel_diameter, distance_mm, sensor_width_mm, resolution_width, focal_length_mm)
                 
             if pupil_size_mm > 0:
                 # Time calculation based on FPS
                 current_time = frame_idx / fps
                 time_stamps.append(current_time)
                 pupil_sizes.append(pupil_size_mm)
                 
                 cv2.putText(display_frame, f"Pupil Size: {pupil_size_mm:.2f} mm", (10, 20),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 127), 2)
             
             # Other Text
             elapsed_ms = (frame_idx / fps) * 1000
             cv2.putText(display_frame, f"Time: {int(elapsed_ms)}ms", (width-200, 20), 
                         cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 2)
             cv2.putText(display_frame, f"Frame: {frame_idx}", (15, height-20), 
                         cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 0), 2)

             out_pro.write(display_frame)
             frame_idx += 1
             
         cap.release()
         out_pro.release()
         print(f"Processed video saved to {video_output}")
         print(f"[DEBUG] Raw Detections by Algorithm: {raw_detections} / {total_frames_in_file} frames")
         print(f"[DEBUG] Valid Size Measurements: {len(pupil_sizes)}")

         # 4. Outlier Rejection & Smoothing
         if not pupil_sizes:
              print("Warning: No valid pupil data extracted.")
              self.last_analysis_result = None
              self.root.after(0, lambda: self.show_frame(AssessmentPage))
              return

         # Using pupil_processing logic
         t_clean, s_clean = pupil_processing.reject_and_interpolate_outliers(time_stamps, pupil_sizes, jump_frac=1)
         print(f"[DEBUG] After Outlier Rejection (jump_frac=1): {len(s_clean)} points remaining")

         
         # 5-point Moving Average
         if len(s_clean) >= 5:
             s_smooth = np.convolve(s_clean, np.ones(5)/5, mode='valid').tolist()
             s_smooth = [round(x, 4) for x in s_smooth]
             t_smooth = t_clean[2:-2]
             t_smooth = [round(x, 4) for x in t_smooth]
         else:
             s_smooth = s_clean
             t_smooth = t_clean
        
         print(f"[DEBUG] After Smoothing: {len(s_smooth)} points final")

             
         # 5. Compute Metrics
         m = pupil_processing._compute_phase_metrics(t_smooth, s_smooth)
         
         # Format for Table (Match existing UI format expected by render_results_table)
         table_rows = [
            ("Min Size (mm)",            f"{m['min_size']:.3f}"),
            ("Max Size (mm)",            f"{m['max_size']:.3f}"),
            ("Percentage Change (%)",    f"{m['pct_change']:.2f}"),
            ("Dilation Time (s)",        f"{m['dilation_time']:.3f}"),
            ("Contraction Time (s)",     f"{m['contraction_time']:.3f}"),
            ("Dilation Speed (mm/s)",    f"{m['dilation_speed']:.3f}"),
            ("Contraction Speed (mm/s)", f"{m['contraction_speed']:.3f}"),
         ]
         
         # 6. Generate Graph (Save to file as per request)
         plot_path = self.graph_path
         pupil_processing.showpupilgraph(s_smooth, save_path=plot_path, show=False)

         # 7. SAVE DATA TO TEXT FILES (User Request)
         try:
             # A. Save Pupil Values (Timestamp, Size) + Count
             with open(self.values_path, "w") as f:
                 f.write("Time(s), Pupil_Size(mm)\n")
                 for t_val, s_val in zip(t_smooth, s_smooth):
                     f.write(f"{t_val:.4f}, {s_val:.4f}\n")
                 f.write(f"\nTotal Data Points: {len(s_smooth)}")
             print(f"[Saved] Pupil values to {self.values_path}")

             # B. Save Metrics
             with open(self.metrics_path, "w") as f:
                 f.write("--- Pupil Metrics ---\n")
                 for row in table_rows:
                     key, val = row
                     f.write(f"{key}: {val}\n")
             print(f"[Saved] Metrics to {self.metrics_path}")
         except Exception as e:
             print(f"Error saving text data: {e}")

         # 8. Load Metrics from File and Map to UI Keys (User Request)
         final_metrics = []
         try:
             video_metrics = self.load_metrics_from_file(self.metrics_path)
             if video_metrics:
                 final_metrics = self.map_metrics_to_ui(video_metrics)
             else:
                 final_metrics = table_rows # Fallback if file read fails
         except Exception as e:
             print(f"Error loading metrics from file: {e}")
             final_metrics = table_rows

         # 9. Store Results
         self.last_analysis_result = {
             "timestamps": t_smooth,
             "sizes": s_smooth,
             "metrics": final_metrics,
             "video_path": video_output # Use PROCESSED video for playback
         }
         
         # 10. Start Playback -> Then Navigate
         # We want to play the processed video full screen.
         self.root.after(0, lambda: self.play_video(video_output, on_complete=self.navigate_after_video))

    def navigate_after_video(self):
         # Logic from old 'Save/Continue' or 'End of process_results'
         # Determine where to go (Interim vs Final is handled by next steps logic)
         
         # If we just finished Right eye and Left is done, maybe save?
         # Original logic:
         # if other_eye_done: save_and_continue() else: show_frame(Interim)
         
         other_eye_done = False
         if self.current_eye == "Left" and self.right_eye_results: other_eye_done = True
         if self.current_eye == "Right" and self.left_eye_results: other_eye_done = True
            
         if other_eye_done:
              self.save_and_continue()
         else:
              self.show_frame(InterimReportPage)
              
    def load_metrics_from_file(self, filepath):
        """Reads the generated metrics text file and returns a list of (Key, Value) tuples."""
        data = []
        if not os_path_exists(filepath): return data
        
        try:
            with open(filepath, "r") as f:
                lines = f.readlines()
                for line in lines:
                    line = line.strip()
                    if not line or line.startswith("---"): continue
                    if ":" in line:
                        parts = line.split(":", 1)
                        key = parts[0].strip()
                        val = parts[1].strip()
                        data.append((key, val))
        except Exception as e:
            print(f"File Load Error: {e}")
        return data

    def map_metrics_to_ui(self, metrics_list):
        """
        Maps readable keys from text file to the short codes expected by render_results_table.
        
        UI Expects:
        "NPi", "Dia" (Max), "MIN" (Min), "CH" (%), "CV" (Con Speed), "MCV", "LAT", "DV" (Dil Speed)
        
        File Provides:
        "Min Size (mm)", "Max Size (mm)", "Percentage Change (%)", 
        "Dilation Time (s)", "Contraction Time (s)", 
        "Dilation Speed (mm/s)", "Contraction Speed (mm/s)"
        """
        mapped = []
        
        # Helper to find value
        def get_val(search_key):
            for k, v in metrics_list:
                if k == search_key: return v
            return "-"

        # NPi - Mock or Calculate
        # Since we don't have NPi logic, we might keep it random or 0.
        # User hasn't provided NPi logic. Let's use a placeholder.
        mapped.append(("NPi", "N/A")) 
        
        # Max Size -> Dia
        val = get_val("Max Size (mm)")
        if val != "-": mapped.append(("Dia", f"{val} mm"))
        
        # Min Size -> MIN
        val = get_val("Min Size (mm)")
        if val != "-": mapped.append(("MIN", f"{val} mm"))
        
        # % Change -> CH
        val = get_val("Percentage Change (%)")
        if val != "-": mapped.append(("CH", f"{val}%"))
        
        # Contraction Speed -> CV
        val = get_val("Contraction Speed (mm/s)")
        if val != "-": mapped.append(("CV", f"{val} mm/s"))
        
        # MCV - Not calculated, maybe same as CV?
        # mapped.append(("MCV", "-"))
        
        # Dilation Speed -> DV
        val = get_val("Dilation Speed (mm/s)")
        if val != "-": mapped.append(("DV", f"{val} mm/s"))
        
        # Latency -> LAT
        # We don't have exact latency, maybe Contraction Time?
        # User asked for metrics from file.
        val = get_val("Contraction Time (s)")
        if val != "-": mapped.append(("LAT", f"{val} s"))

        return mapped


    def save_and_continue(self):
        if not self.last_analysis_result:
            self.show_frame(AssessmentPage); return
        if self.current_eye=="Left":
            self.left_eye_results=self.last_analysis_result
            self.left_m=table_rows_to_m(self.left_eye_results['metrics'])
        elif self.current_eye=="Right":
            self.right_eye_results=self.last_analysis_result
            self.right_m=table_rows_to_m(self.right_eye_results['metrics'])
        self.last_analysis_result=None
        if self.left_eye_results and self.right_eye_results:
            try:
                self.ir_controller.turn_off_ir()
                self.ir_controller.cleanup()
            except Exception as e: print("IR cleanup error", e)
            self.show_frame(FinalReportPage)
        else:
            self.show_frame(AssessmentPage)
        self.root.after(500, lambda:self.root.focus_force())

    def show_final_graphs(self):
        pupil_processing.close_plot()
        ts = int(time.time())
        merged_path = f"{SAVE_DIR}/{ts}_both_graph.png"
        left = self.left_eye_results
        right = self.right_eye_results
        if not left and not right: return

        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(8, 5), facecolor='black')
        ax.set_facecolor('black')

        # Colors: Left=Yellow, Right=Green (Matching UI)
        if left: 
            ax.plot(left['timestamps'], left['sizes'], color='#FFFF00', label='Patient Left', linewidth=2, marker='o', markersize=2)
        if right: 
            ax.plot(right['timestamps'], right['sizes'], color='#00FF00', label='Patient Right', linewidth=2, marker='o', markersize=2)

        ax.set_title("Pupil Size vs Time", color='white', fontsize=16, fontweight='bold')
        ax.set_xlabel("Time (s)", color='white')
        ax.set_ylabel("Pupil Size (mm)", color='white')
        ax.tick_params(colors='white', which='both')
        ax.spines['bottom'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        ax.legend(facecolor='black', edgecolor='white', labelcolor='white')
        ax.grid(True, color='#555555', linestyle='--', alpha=0.3)
        fig.tight_layout()
        fig.savefig(merged_path, dpi=150, facecolor='black')
        
        def close_after_delay():
            import time; time.sleep(5); plt.close(fig)
        threading.Thread(target=close_after_delay, daemon=True).start()
        plt.show()

    def upload_final_report(self):
        patient_id = None
        if self.current_patient:
            patient_id = self.current_patient.get("PatientId")
        payload = {"PatientId": patient_id}

        # ----- LEFT EYE -----
        if self.left_eye_results and self.left_eye_results.get('metrics'):
            rows = self.left_eye_results['metrics']
            left_json = rows_to_dict(rows, image_url="https://example.com/images/left_eye.png")
            left_json["time_series"] = self.left_eye_results.get("timestamps", [])
            left_json["pupil_sizes"] = self.left_eye_results.get("sizes", [])
            lt = self.left_eye_results.get("timestamps")
            ls = self.left_eye_results.get("sizes")
            left_graph = render_graph_b64(lt, ls, title="Left Eye")
            if left_graph: left_json["graph"] = left_graph
            payload["left"] = left_json

        # ----- RIGHT EYE -----
        if self.right_eye_results and self.right_eye_results.get('metrics'):
            rows = self.right_eye_results['metrics']
            right_json = rows_to_dict(rows, image_url="https://example.com/images/right_eye.png")
            right_json["time_series"] = self.right_eye_results.get("timestamps", [])
            right_json["pupil_sizes"] = self.right_eye_results.get("sizes", [])
            rt = self.right_eye_results.get("timestamps")
            rs = self.right_eye_results.get("sizes")
            right_graph = render_graph_b64(rt, rs, title="Right Eye")
            if right_graph: right_json["graph"] = right_graph
            payload["right"] = right_json

        if ("left" not in payload) and ("right" not in payload): return

        def _uploader(doc):
            try:
                resp = requests.post(TABLE_API_URL, json=doc, timeout=30)
                resp.raise_for_status()
                print("Server response:", resp.json())
            except Exception as e:
                print("Upload failed:", e)

        threading.Thread(target=_uploader, args=(payload,), daemon=True).start()

    def proceed_to_assessment(self):
        try:
            self.ir_controller.setup(); self.ir_controller.turn_on_ir()
        except: pass
        if self.current_patient:
             # Already selected (Dummy or specific)
             pass 
        else:
             # Treat as Skip/No Patient if None
             self.current_patient={"name":"No Patient", "PatientId": "---"}
        
        self.show_frame(AssessmentPage)

    def confirm_shutdown(self):
        # Create a modal confirmation
        popup = tk.Toplevel(self.root)
        popup.title("Confirm")
        popup.geometry("300x180")
        
        # Center popup
        x = (self.root.winfo_screenwidth() - 300) // 2
        y = (self.root.winfo_screenheight() - 180) // 2
        popup.geometry(f"+{x}+{y}")
        
        popup.configure(bg=self.colors['bg_primary'])
        popup.transient(self.root) # Stay on top
        popup.attributes('-topmost', True) # Force on top for fullscreen
        popup.grab_set()           # Modal
        
        # Disable title bar slightly (optional, system dependent)
        popup.overrideredirect(True)
        
        # Border Frame
        border = tk.Frame(popup, bg=self.colors['accent_teal'], padx=2, pady=2)
        border.pack(fill="both", expand=True)
        
        container = tk.Frame(border, bg=self.colors['bg_primary'])
        container.pack(fill="both", expand=True)
        
        lbl = tk.Label(container, text="Are you sure you want\nto power off?", 
                       font=self.fonts['subheader'], bg=self.colors['bg_primary'], fg="white")
        lbl.pack(pady=20)
        
        btn_frame = tk.Frame(container, bg=self.colors['bg_primary'])
        btn_frame.pack(pady=10)
        
        def do_shutdown():
            popup.destroy()
            self.shutdown_pi()
            
        def cancel():
            popup.destroy()
            
        yes_btn = tk.Button(btn_frame, text="YES", font=self.fonts['button'],
                            bg=self.colors['danger'], fg="white", width=8, command=do_shutdown)
        no_btn = tk.Button(btn_frame, text="NO", font=self.fonts['button'],
                           bg=self.colors['accent_teal'], fg="white", width=8, command=cancel)
        
        yes_btn.pack(side="left", padx=15)
        no_btn.pack(side="right", padx=15)
        
        # Wait for window
        self.root.wait_window(popup)

    def shutdown_pi(self): 
        self.release_camera()
        if platform.system() == "Linux": os.system("sudo shutdown now")
        else: self.on_closing()

    def on_closing(self):
        try: self.ir_controller.cleanup()
        except: pass
        try: GPIO.cleanup()
        except: pass
        if self.process and self.process.is_alive():
            self.stop_event.set(); self.root.after(1000,self.root.destroy)
        else: self.root.destroy()

# ---------- UI Components ----------
class Header(tk.Frame):
    def __init__(self, parent, controller):
        # Reduced height for 3.5 inch screen
        super().__init__(parent, bg=controller.colors['bg_header'], height=50)
        self.controller = controller
        self.pack_propagate(False) 
        
        # ID-300
        tk.Label(self, text="ID-300", font=("Segoe UI", 12, "bold"), 
                 bg=self.cget('bg'), fg="white").pack(side="left", padx=10)
        
        # Title
        self.title_label = tk.Label(self, text="READY TO SCAN", font=controller.fonts["header"],
                                    bg=self.cget('bg'), fg="white")
        self.title_label.pack(side="left", expand=True) 
        
        # Clock
        self.time_label = tk.Label(self, text="", font=controller.fonts["time"],
                                   bg=self.cget('bg'), fg="white")
        self.time_label.pack(side="right", padx=10)
        self.update_clock()
        
    def set_compact(self, is_compact):
        h = 35 if is_compact else 50
        self.config(height=h)
        
    def set_title(self, title):
        if hasattr(self, 'title_label'):
             self.title_label.config(text=title)
        
    def update_clock(self):
        now = datetime.now().strftime("%H:%M") # Shorter time format
        if hasattr(self, 'time_label'):
            self.time_label.config(text=now)
        self.after(1000, self.update_clock)

# ---------- Base Frame ----------
class BaseFrame(tk.Frame):
    def __init__(self,parent,controller):
        super().__init__(parent,bg=controller.colors['bg_primary'])
        self.controller=controller
        self.nav_widgets=[]; self.nav_map={}
    def get_nav_widgets(self): return self.nav_widgets
    def get_nav_map(self): return self.nav_map

class ScrollableFrame(tk.Frame):
    def __init__(self, parent, bg_color, *args, **kwargs):
        super().__init__(parent, bg=bg_color, *args, **kwargs)
        
        # Grid config for ScrollableFrame itself
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        
        # Canvas
        self.canvas = tk.Canvas(self, bg=bg_color, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        
        # Scrollbar
        self.scrollbar = tk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        
        # Inner Frame
        self.scrollable_frame = tk.Frame(self.canvas, bg=bg_color)
        
        self.canvas_window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        
        self.scrollable_frame.bind("<Configure>", self._on_frame_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        
        # Mousewheel binding
        self.bind_mouse_wheel(self.canvas)
        self.bind_mouse_wheel(self.scrollable_frame)

    def _on_frame_configure(self, event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        # Resize the inner frame to match the canvas width
        self.canvas.itemconfig(self.canvas_window, width=event.width)

    def bind_mouse_wheel(self, widget):
        # Windows/MacOS different bindings, focusing on Windows logic mostly or universal
        widget.bind("<MouseWheel>", self._on_mousewheel)
        widget.bind("<Button-4>", self._on_mousewheel)
        widget.bind("<Button-5>", self._on_mousewheel)
        
    def _on_mousewheel(self, event):
        if event.num == 5 or event.delta == -120:
            self.canvas.yview_scroll(1, "units")
        elif event.num == 4 or event.delta == 120:
            self.canvas.yview_scroll(-1, "units")

# ---------- UI Components (Custom) ----------

class AppIconBtn(tk.Frame):
    def __init__(self, parent, text, icon_char, color, command, controller=None, size=40):
        super().__init__(parent, bg=parent.cget('bg'))
        self.command = command
        self.text = text
        self.color = color
        self.controller = controller # Store controller for colors
        
        # Container for centering
        self.container = tk.Frame(self, bg=parent.cget('bg'))
        self.container.pack(expand=True, fill="both")
        
        # Circle Canvas
        # size is diameter
        self.canvas = tk.Canvas(self.container, width=size+4, height=size+4, 
                                bg=parent.cget('bg'), highlightthickness=0)
        self.canvas.pack(side="top", pady=(2, 0))
        
        # Draw Circle
        pad = 2
        self.circle = self.canvas.create_oval(pad, pad, size+pad, size+pad, 
                                              fill=color, outline=color)
        
        # Draw Icon Character
        self._draw_icon(icon_char)
        
        # Label Below
        self.label = tk.Label(self.container, text=text, font=("Segoe UI", 8, "bold"),
                              bg=parent.cget('bg'), fg="white")
        self.label.pack(side="top", pady=(0, 2))
        
        # Bindings for Click and Hover
        self.bind_events(self.container)
        self.bind_events(self.canvas)
        self.bind_events(self.label)
        
    def set_icon(self, icon_char):
        # Clear previous icon items (everything except the circle)
        all_items = self.canvas.find_all()
        for item in all_items:
            if item != self.circle:
                self.canvas.delete(item)
        self._draw_icon(icon_char)

    def _draw_icon(self, icon_char):
        coords = self.canvas.coords(self.circle)
        cx, cy = (coords[0] + coords[2])/2, (coords[1] + coords[3])/2
        size = coords[2] - coords[0] - 4
        
        self.icon_id = None
        
        if icon_char == ":power:":
             r = size * 0.35 
             self.canvas.create_arc(cx-r, cy-r, cx+r, cy+r, start=120, extent=300, 
                                    style=tk.ARC, outline="white", width=3)
             self.canvas.create_line(cx, cy-r-2, cx, cy, fill="white", width=3)
        elif icon_char == ":patient:":
             hr = size * 0.15
             self.canvas.create_oval(cx-hr, cy-size*0.3, cx+hr, cy-size*0.3+2*hr, fill="white", outline="")
             br = size * 0.3
             self.canvas.create_arc(cx-br, cy+size*0.1, cx+br, cy+size*0.1+2*br, start=0, extent=180, 
                                    fill="white", outline="")
        elif icon_char == ":start:":
             lr = size * 0.25
             self.canvas.create_polygon(cx-lr*0.8, cy-lr, cx-lr*0.8, cy+lr, cx+lr, cy, fill="white", outline="")
        elif icon_char == ":settings:":
             or_ = size * 0.25 
             mid_r = size * 0.15 
             self.canvas.create_oval(cx-or_, cy-or_, cx+or_, cy+or_, fill="white", outline="")
             import math
             tr = size * 0.35 
             for i in range(8):
                 angle = i * (360/8)
                 rad = math.radians(angle)
                 x1 = cx + math.cos(rad) * or_
                 y1 = cy + math.sin(rad) * or_
                 x2 = cx + math.cos(rad) * tr
                 y2 = cy + math.sin(rad) * tr
                 self.canvas.create_line(x1, y1, x2, y2, fill="white", width=4)
             self.canvas.create_oval(cx-mid_r, cy-mid_r, cx+mid_r, cy+mid_r, fill=self.color, outline=self.color)
             
        elif icon_char == ":home:":
             self.canvas.create_polygon(cx, cy-size*0.25, cx-size*0.25, cy, cx+size*0.25, cy, fill="white", outline="")
             self.canvas.create_rectangle(cx-size*0.18, cy, cx+size*0.18, cy+size*0.25, fill="white", outline="")

        elif icon_char == ":eye_l:" or icon_char == ":eye_r:":
             # REALISTIC OPEN EYE
             er_w = size * 0.38 
             er_h = size * 0.24 
             # Sclera
             self.canvas.create_oval(cx-er_w, cy-er_h, cx+er_w, cy+er_h, fill="white", outline="white")
             # Iris
             ir = size * 0.16
             iris_color = "#00BFFF" 
             self.canvas.create_oval(cx-ir, cy-ir, cx+ir, cy+ir, fill=iris_color, outline="")
             # Pupil
             pr = size * 0.08
             self.canvas.create_oval(cx-pr, cy-pr, cx+pr, cy+pr, fill="black", outline="")
             # Reflection
             ref_r = size * 0.03
             self.canvas.create_oval(cx+pr*0.3, cy-pr*0.3, cx+pr*0.3+ref_r*2, cy-pr*0.3+ref_r*2, fill="white", outline="")

        elif icon_char == ":eye_l_closed:" or icon_char == ":eye_r_closed:":
             # CLOSED EYE
             cw = size * 0.35
             ch = size * 0.15
             self.canvas.create_arc(cx-cw, cy-ch, cx+cw, cy+ch+cw, start=40, extent=100,
                                     style=tk.ARC, outline="white", width=3)
             # Lashes
             self.canvas.create_line(cx-cw*0.7, cy+ch*0.5, cx-cw*0.9, cy+ch*1.2, fill="white", width=2)
             self.canvas.create_line(cx, cy+ch*0.8, cx, cy+ch*1.5, fill="white", width=2)
             self.canvas.create_line(cx+cw*0.7, cy+ch*0.5, cx+cw*0.9, cy+ch*1.2, fill="white", width=2)

        elif icon_char == ":back:":
             sw = size * 0.4 
             sh = size * 0.12 
             ah = size * 0.25 
             tx, ty = cx - size * 0.25, cy
             twx, twy = tx + ah, ty - ah
             bwx, bwy = tx + ah, ty + ah
             self.canvas.create_polygon(tx, ty, twx, twy, twx, ty-sh/2, cx+size*0.25, ty-sh/2,
                                        cx+size*0.25, ty+sh/2, bwx, ty+sh/2, bwx, bwy,
                                        fill="white", outline="")
                                        
        elif icon_char == ":retake:" or icon_char == ":refresh:":
             r = size * 0.22
             self.canvas.create_arc(cx-r, cy-r, cx+r, cy+r, start=90-40, extent=300, 
                                    style=tk.ARC, outline="white", width=3)
             self.canvas.create_polygon(cx+r*0.5, cy-r*0.9, cx+r*0.9, cy-r*0.5, cx+r*0.1, cy-r*0.4, fill="white")

        elif icon_char == ":save:":
             w = size * 0.45
             h = size * 0.45
             x1, y1 = cx - w/2, cy - h/2
             x2, y2 = cx + w/2, cy + h/2
             bevel = w * 0.2
             poly_pts = [x1, y1, x2-bevel, y1, x2, y1+bevel, x2, y2, x1, y2]
             self.canvas.create_polygon(poly_pts, fill="white", outline="")
             slider_w = w * 0.6
             slider_h = h * 0.35
             self.canvas.create_rectangle(cx-slider_w/2, y1, cx+slider_w/2, y1+slider_h, fill=self.color, outline=self.color)

        elif icon_char == ":skip:":
             aw = size * 0.2
             ah = size * 0.25
             tx1, ty1 = cx - aw, cy
             self.canvas.create_polygon(tx1, ty1-ah, tx1+aw, ty1, tx1, ty1+ah, fill="white", outline="")
             tx2, ty2 = cx, cy
             self.canvas.create_polygon(tx2, ty2-ah, tx2+aw, ty2, tx2, ty2+ah, fill="white", outline="")
             
        elif icon_char == ":check:":
             points = [cx - size*0.25, cy + size*0.05, cx - size*0.1, cy + size*0.25, cx + size*0.25, cy - size*0.25]
             self.canvas.create_line(points, fill="white", width=4, capstyle=tk.ROUND)

        elif icon_char == ":stop:":
             w = size * 0.35
             self.canvas.create_rectangle(cx-w, cy-w, cx+w, cy+w, fill="white", outline="")
        
        elif icon_char == ":cross:":
             d = size * 0.25
             self.canvas.create_line(cx-d, cy-d, cx+d, cy+d, fill="white", width=4, capstyle=tk.ROUND)
             self.canvas.create_line(cx+d, cy-d, cx-d, cy+d, fill="white", width=4, capstyle=tk.ROUND)
             
        elif icon_char == ":upload:":
             sw = size * 0.15; sh = size * 0.25
             self.canvas.create_rectangle(cx-sw, cy-sh, cx+sw, cy+sh, fill="white", outline="")
             aw = size * 0.3
             self.canvas.create_polygon(cx, cy-size*0.4, cx-aw, cy-sh, cx+aw, cy-sh, fill="white", outline="")
             bx = size * 0.35; by = size * 0.3
             self.canvas.create_line(cx-bx, cy+by, cx+bx, cy+by, fill="white", width=3, capstyle=tk.ROUND)
             self.canvas.create_line(cx-bx, cy+by, cx-bx, cy+by-size*0.15, fill="white", width=3, capstyle=tk.ROUND)
             self.canvas.create_line(cx+bx, cy+by, cx+bx, cy+by-size*0.15, fill="white", width=3, capstyle=tk.ROUND)
             
        elif icon_char == ":plus:":
             l = size * 0.3
             self.canvas.create_line(cx-l, cy, cx+l, cy, fill="white", width=4, capstyle=tk.ROUND)
             self.canvas.create_line(cx, cy-l, cx, cy+l, fill="white", width=4, capstyle=tk.ROUND)

        elif icon_char == ":arrow_r:":
             sw = size * 0.4; sh = size * 0.12; ah = size * 0.25 
             tx, ty = cx + size * 0.25, cy
             twx, twy = tx - ah, ty - ah
             bwx, bwy = tx - ah, ty + ah
             self.canvas.create_polygon(tx, ty, twx, twy, twx, ty-sh/2, cx-size*0.25, ty-sh/2,
                                        cx-size*0.25, ty+sh/2, bwx, ty+sh/2, bwx, bwy,
                                        fill="white", outline="")
                                        
        elif icon_char == ":chart:":
             ax = cx - size * 0.2; ay = cy + size * 0.2
             self.canvas.create_line(ax, ay-size*0.5, ax, ay, ax+size*0.5, ay, fill="white", width=3, capstyle=tk.ROUND)
             pts = [ax, ay, ax + size*0.15, ay - size*0.2, ax + size*0.3, ay - size*0.1, ax + size*0.5, ay - size*0.4]
             self.canvas.create_line(pts, fill="white", width=3, capstyle=tk.ROUND, smooth=True)

        else:
            self.icon_id = self.canvas.create_text((size+4)/2, (size+4)/2, text=icon_char, 
                                                   fill="white", font=("Segoe UI Symbol", 14, "bold"))

    def bind_events(self, widget):
        widget.bind("<Button-1>", lambda e: self.check_and_animate())
        widget.bind("<Enter>", lambda e: self.on_enter())
        widget.bind("<Leave>", lambda e: self.on_leave())

    def lighten_color(self, color, factor=1.3):
        # Parse hex
        if not color.startswith("#") or len(color) != 7: return color
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        
        # Lighten
        r = min(255, int(r * factor))
        g = min(255, int(g * factor))
        b = min(255, int(b * factor))
        
        return f"#{r:02x}{g:02x}{b:02x}"

    def on_enter(self):
        if self.cget('state') == 'disabled': return
        hover_color = self.lighten_color(self.color)
        self.canvas.itemconfig(self.circle, fill=hover_color, outline=hover_color)
        
    def on_leave(self):
        if self.cget('state') == 'disabled': return
        self.canvas.itemconfig(self.circle, fill=self.color, outline=self.color)
        
    def check_and_animate(self):
        if getattr(self, 'state_value', 'normal') == 'disabled': return
        self.animate_click()

    def animate_click(self):
        self.flash()
        self.after(50, self.invoke)

    def flash(self):
        # Invert colors for 100ms
        # Bg becomes white, content becomes self.color
        if not hasattr(self, 'circle'): return
        
        original_bg = self.color
        flash_bg = "white"
        
        # Change circle to white
        self.canvas.itemconfig(self.circle, fill=flash_bg, outline=flash_bg)
        
        # Change all other items (icon parts) to colored
        # We need to find all items except the circle
        all_items = self.canvas.find_all()
        for item in all_items:
            if item != self.circle:
                # Check item type to know valid options? 
                # outline for arc/oval/polygon, fill for text/polygon/oval?
                # Simple heuristic: try setting both if applicable or just correct one
                type_ = self.canvas.type(item)
                if type_ in ('line', 'arc', 'text'):
                    self.canvas.itemconfig(item, fill=original_bg)
                if type_ in ('oval', 'polygon', 'arc'):
                    try: self.canvas.itemconfig(item, outline=original_bg)
                    except: pass
                # For filled shapes like triangle/gear body/power line
                if type_ in ('polygon', 'line', 'text'): # text uses fill
                    try: self.canvas.itemconfig(item, fill=original_bg)
                    except: pass
                if type_ == 'oval': # iris or head
                     # Some have fill white, some outline white
                     # If currently white, make it colored
                     curr_fill = self.canvas.itemcget(item, 'fill')
                     if curr_fill == 'white':
                         self.canvas.itemconfig(item, fill=original_bg)
                     curr_out = self.canvas.itemcget(item, 'outline')
                     if curr_out == 'white':
                         self.canvas.itemconfig(item, outline=original_bg)

        def revert():
            self.canvas.itemconfig(self.circle, fill=original_bg, outline=original_bg)
            for item in all_items:
                if item != self.circle:
                    type_ = self.canvas.type(item)
                    if type_ in ('line', 'text'):
                         self.canvas.itemconfig(item, fill='white')
                    if type_ in ('oval', 'polygon', 'arc'):
                         # Restore white
                         curr_fill = self.canvas.itemcget(item, 'fill')
                         if curr_fill == original_bg: self.canvas.itemconfig(item, fill='white')
                         curr_out = self.canvas.itemcget(item, 'outline')
                         if curr_out == original_bg: self.canvas.itemconfig(item, outline='white')

        self.after(100, revert)
        
    def set_focus(self, is_focused):
        if is_focused:
             # Make circle outline thick white
             self.canvas.itemconfig(self.circle, width=4, outline='white')
             # Also add a border to the frame for double effect
             self.config(relief="solid", bd=2, highlightbackground="white", highlightcolor="white")
        else:
             self.canvas.itemconfig(self.circle, width=0, outline=self.color)
             self.config(relief="flat", bd=0)

    def invoke(self):
        if self.command:
            self.command()
            
    def config(self, **kwargs):
        if 'text' in kwargs:
            self.label.config(text=kwargs['text'])
        if 'state' in kwargs:
            self.state_value = kwargs['state']
            # Optional: Add visual feedback for disabled state
            if self.state_value == 'disabled':
                self.canvas.itemconfig(self.circle, outline=self.controller.colors['disabled'], fill=self.controller.colors['disabled'])
            else:
                self.canvas.itemconfig(self.circle, outline=self.color, fill=self.color)
        if 'bg' in kwargs:
             # handle bg update if needed, but mostly static
             pass
    
    def cget(self, key):
        if key == 'text':
            return self.label.cget('text')
        if key == 'state':
            return getattr(self, 'state_value', 'normal')
        return super().cget(key)
    
    # compatibility for direct attribute access if used elsewhere
    def __getitem__(self, key):
        return self.cget(key)

    def __setitem__(self, key, value):
        self.config(**{key: value})

# ---------- Pages ----------
class SelectPatientPage(BaseFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, controller)

        # Layout: Center Content + Footer
        self.grid_rowconfigure(0, weight=1) 
        self.grid_rowconfigure(1, weight=0) # Footer fixed
        self.grid_columnconfigure(0, weight=1)

        # --- Center Content ---
        center_frame = tk.Frame(self, bg=self.cget('bg'))
        center_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=5)
        
        # Smaller Icon (Reduced size for better fit)
        tk.Label(center_frame, text="📷", font=("Segoe UI Emoji", 24), 
                 bg=self.cget('bg'), fg=controller.colors['accent_teal']).pack(pady=(2, 2))
        
        tk.Label(center_frame, text="Select patient to begin", 
                 font=controller.fonts['label'], bg=self.cget('bg'), 
                 fg="white").pack(pady=(0, 5))

        # Patient List (Simplified)
        self.patient_frame = tk.Frame(center_frame, bg=self.cget('bg'))
        self.patient_frame.pack(fill="both", expand=True)

        # --- Footer Bar (Increased Height for Icons) ---
        footer_frame = tk.Frame(self, height=85, bg=self.cget('bg'))
        footer_frame.grid(row=1, column=0, sticky="ew")
        footer_frame.pack_propagate(False) # Strict height
        
        # Configure columns to center the icons
        for i in range(4): footer_frame.grid_columnconfigure(i, weight=1)

        # Standard button creation replaced with AppIconBtn
        self.refresh_btn = AppIconBtn(footer_frame, "REFRESH", ":refresh:", 
                                      controller.colors['accent_green'], self.refresh_list, controller=controller)
        self.refresh_btn.grid(row=0, column=0, sticky="nsew")

        self.proceed_btn = AppIconBtn(footer_frame, "START", ":start:", 
                                      controller.colors['accent_teal'], controller.proceed_to_assessment, controller=controller)
        self.proceed_btn.grid(row=0, column=1, sticky="nsew")

        self.settings_btn = AppIconBtn(footer_frame, "SETTINGS", ":settings:", 
                                       controller.colors['accent_orange'], lambda: controller.show_frame(SettingsPage), controller=controller)
        self.settings_btn.grid(row=0, column=2, sticky="nsew")

        self.shutdown_btn = AppIconBtn(footer_frame, "POWER", ":power:", 
                                       controller.colors['accent_blue'], controller.shutdown_pi, controller=controller)
        self.shutdown_btn.grid(row=0, column=3, sticky="nsew")

        self.update_content()




    def refresh_list(self):
        self.refresh_btn.config(state="disabled")
        self.controller.root.update()
        
        # 1. Fetch Data (Updates self.dummy_patients or loads from API)
        count = self.controller.fetch_patients_from_api()
        
        # 2. Re-render Content (Recreates Listbox)
        self.update_content() # This creates a NEW self.patient_listbox
        
        # 3. CRITICAL: Reset Navigation State
        # Ensure we are NOT in footer mode so keys navigate the list
        self.controller.footer_mode = False
        
        # 4. Force Focus to the new Listbox
        if hasattr(self, 'patient_listbox'):
            if self.patient_listbox.size() > 0:
                self.patient_listbox.selection_clear(0, tk.END)
                self.patient_listbox.selection_set(0)
                self.patient_listbox.see(0)
                self.patient_listbox.event_generate("<<ListboxSelect>>")
            
            # Set focus in controller
            self.controller.focused_widget = self.patient_listbox
            self.controller.active_frame_widgets = self.get_nav_widgets() # Update widget list
            self.controller.refresh_navigation() # Re-bind keys/map
            
            # Apply visual highlight (which clears footer highlights)
            self.controller.highlight_widget()

        self.refresh_btn.config(state="normal")

    def update_content(self):
        for w in self.patient_frame.winfo_children(): w.destroy()
        
        # Heading
        # tk.Label(self.patient_frame, text="Available Patients", font=self.controller.fonts['label'], 
        #          bg=self.cget('bg'), fg=self.controller.colors['text_secondary']).pack(anchor="w", pady=(0, 5))

        # Scrollbar and Listbox Container
        list_container = tk.Frame(self.patient_frame, bg=self.cget('bg'))
        list_container.pack(fill="both", expand=True)

        scrollbar = tk.Scrollbar(list_container, orient="vertical")
        
        self.patient_listbox = tk.Listbox(list_container, 
                                          font=("Segoe UI", 12),
                                          bg=self.controller.colors['bg_secondary'],
                                          fg="white",
                                          selectbackground=self.controller.colors['accent_teal'],
                                          selectforeground="white",
                                          highlightthickness=0,
                                          bd=0,
                                          activestyle="none",
                                          yscrollcommand=scrollbar.set,
                                          height=5) # Show approx 5 rows
        
        scrollbar.config(command=self.patient_listbox.yview)
        scrollbar.pack(side="right", fill="y")
        self.patient_listbox.pack(side="left", fill="both", expand=True)

        # Dummy Data (5 rows as requested)
        self.dummy_patients = [
            {'PatientId': 'P-1001', 'name': 'James Smith', 'age': '34'},
            {'PatientId': 'P-1002', 'name': 'Maria Garcia', 'age': '28'},
            {'PatientId': 'P-1003', 'name': 'Robert Johnson', 'age': '45'},
            {'PatientId': 'P-1004', 'name': 'Sarah Williams', 'age': '31'},
            {'PatientId': 'P-1005', 'name': 'Michael Brown', 'age': '52'}
        ]

        for p in self.dummy_patients:
            display_text = f" {p['name']}  (ID: {p['PatientId']})"
            self.patient_listbox.insert(tk.END, display_text)
            
        # Add SKIP option
        self.patient_listbox.insert(tk.END, " SKIP (Anonymous Patient)")

        # Bind Selection
        self.patient_listbox.bind("<<ListboxSelect>>", self.on_patient_select)

        # Update nav widgets (Listbox participates in focus)
        self.nav_widgets = [self.patient_listbox, self.refresh_btn, self.proceed_btn, self.settings_btn, self.shutdown_btn]
        
        # Define Navigation Map
        # Define Navigation Map (Standard Spatial)
        self.nav_map = {
            # Listbox: Down -> Refresh (Leftmost footer btn)
            self.patient_listbox: {'down': self.refresh_btn},
            
            # Footer Buttons: Left/Right standard nav, Up to Listbox
            self.refresh_btn:     {'up': self.patient_listbox, 'right': self.proceed_btn},
            self.proceed_btn:     {'up': self.patient_listbox, 'left': self.refresh_btn, 'right': self.settings_btn},
            self.settings_btn:    {'up': self.patient_listbox, 'left': self.proceed_btn, 'right': self.shutdown_btn},
            self.shutdown_btn:    {'up': self.patient_listbox, 'left': self.settings_btn}
        }
        
        # --- Advanced Footer Logic ---
        self.footer_buttons = [self.refresh_btn, self.proceed_btn, self.settings_btn, self.shutdown_btn]
        self.footer_action_map = {} # Disable hotkey mapping to allow arrow access
        
        # Initial focus on Listbox (select 1st item if empty)
        if self.patient_listbox.size() > 0:
             self.patient_listbox.selection_clear(0, tk.END)
             self.patient_listbox.selection_set(0)
             self.patient_listbox.event_generate("<<ListboxSelect>>")
             self.controller.focused_widget = self.patient_listbox
             self.controller.refresh_navigation() # Ensure visual and update references

    def on_patient_select(self, event):
        selection = self.patient_listbox.curselection()
        if selection:
            index = selection[0]
            # Check if it's a real patient
            if 0 <= index < len(self.dummy_patients):
                p = self.dummy_patients[index]
                self.controller.reset_session_state()
                self.controller.current_patient = p
            # Check if it's the SKIP row
            elif index == len(self.dummy_patients):
                self.controller.reset_session_state()
                self.controller.current_patient = {'name': 'Anonymous', 'PatientId': '---'}
                # print("Selected: SKIP")

    def select_and_highlight(self, p):
        # Legacy support if needed, but we are using radio buttons now
        pass

class PatientEntryPage(BaseFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        self.grid_rowconfigure(0, weight=1) # Form Area
        self.grid_rowconfigure(1, weight=0) # Footer
        self.grid_columnconfigure(0, weight=1)

        # --- Form Area ---
        form_frame = tk.Frame(self, bg=self.cget('bg'))
        form_frame.grid(row=0, column=0, sticky="nsew", padx=40, pady=20)
        
        # Style for entries
        entry_font = ("Segoe UI", 14)
        label_font = controller.fonts['label']
        bg_color = self.cget('bg')
        fg_color = "white"

        # 1. Patient Name
        tk.Label(form_frame, text="Patient Name", font=label_font, bg=bg_color, fg=controller.colors['text_secondary']).pack(anchor="w")
        self.entry_name = tk.Entry(form_frame, font=entry_font)
        self.entry_name.pack(fill="x", pady=(0, 15))

        # 2. Patient ID
        tk.Label(form_frame, text="Patient ID", font=label_font, bg=bg_color, fg=controller.colors['text_secondary']).pack(anchor="w")
        self.entry_id = tk.Entry(form_frame, font=entry_font)
        self.entry_id.pack(fill="x", pady=(0, 15))

        # 3. Age
        tk.Label(form_frame, text="Age", font=label_font, bg=bg_color, fg=controller.colors['text_secondary']).pack(anchor="w")
        self.entry_age = tk.Entry(form_frame, font=entry_font)
        self.entry_age.pack(fill="x", pady=(0, 15))

        # --- Footer ---
        footer_frame = tk.Frame(self, height=85, bg=self.cget('bg'))
        footer_frame.grid(row=1, column=0, sticky="ew")
        footer_frame.pack_propagate(False)
        footer_frame.grid_columnconfigure(0, weight=1)
        footer_frame.grid_columnconfigure(1, weight=1)

        # SKIP Button
        self.btn_skip = AppIconBtn(footer_frame, "SKIP", ":skip:", 
                                   controller.colors['accent_orange'], self.skip_entry, controller=controller)
        self.btn_skip.grid(row=0, column=0, sticky="nsew")

        # START Button
        self.btn_start = AppIconBtn(footer_frame, "START", ":check:", 
                                    controller.colors['accent_green'], self.save_and_start, controller=controller)
        self.btn_start.grid(row=0, column=1, sticky="nsew")
        
        self.nav_widgets = [self.entry_name, self.entry_id, self.entry_age, self.btn_skip, self.btn_start]
        self.nav_map = {
             self.entry_name: {'down': self.entry_id},
             self.entry_id:   {'up': self.entry_name, 'down': self.entry_age},
             self.entry_age:  {'up': self.entry_id, 'down': self.btn_skip},  # Jump to footer
             self.btn_skip:   {'up': self.entry_age, 'right': self.btn_start},
             self.btn_start:  {'up': self.entry_age, 'left': self.btn_skip}
        }

    def skip_entry(self):
        # Clear fields
        self.entry_name.delete(0, tk.END)
        self.entry_id.delete(0, tk.END)
        self.entry_age.delete(0, tk.END)
        # Reset patient to None or Dummy
        self.controller.current_patient = None
        self.controller.show_frame(AssessmentPage)

    def save_and_start(self):
        name = self.entry_name.get().strip()
        pid = self.entry_id.get().strip()
        age = self.entry_age.get().strip()
        
        if not name: name = "Unknown"
        if not pid: pid = "000"
        
        # Create temp patient dict
        p = {'PatientId': pid, 'name': name, 'age': age}
        self.controller.select_patient(p)

class AssessmentPage(BaseFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_columnconfigure(0, weight=1)

        center_frame = tk.Frame(self, bg=self.cget('bg'))
        center_frame.grid(row=0, column=0, sticky="nsew", padx=20, pady=10)

        self.label = tk.Label(center_frame, text="Patient Assessment", 
                              font=controller.fonts['header'],
                              bg=self.cget('bg'), fg=controller.colors['text'])
        self.label.pack(pady=10)

        self.info_label = tk.Label(center_frame, text="", 
                                   font=controller.fonts['subheader'],
                                   bg=self.cget('bg'), fg=controller.colors['text_secondary'])
        self.info_label.pack(pady=5)

        # Footer
        footer_frame = tk.Frame(self, height=85, bg=self.cget('bg'))
        footer_frame.grid(row=1, column=0, sticky="ew")
        footer_frame.pack_propagate(False)
        for i in range(4): footer_frame.grid_columnconfigure(i, weight=1)

        # 1. Back/Home (Leftmost)
        self.btn_back = AppIconBtn(footer_frame, "BACK", ":back:", 
                                   controller.colors['accent_orange'], 
                                   controller.go_home, controller=controller)
        self.btn_back.grid(row=0, column=0, sticky="nsew")

        # 2. Left Eye
        self.btn_left = AppIconBtn(footer_frame, "PATIENT LEFT", ":eye_l:", 
                                   controller.colors['accent_teal'], 
                                   lambda: controller.show_camera_preview("Left"), controller=controller)
        self.btn_left.grid(row=0, column=1, sticky="nsew")

        # 3. Right Eye
        self.btn_right = AppIconBtn(footer_frame, "PATIENT RIGHT", ":eye_r:", 
                                    controller.colors['accent_blue'], 
                                    lambda: controller.show_camera_preview("Right"), controller=controller)
        self.btn_right.grid(row=0, column=2, sticky="nsew")

        # 4. Power (Rightmost)
        self.btn_power = AppIconBtn(footer_frame, "POWER", ":power:",
                                    controller.colors['danger'],
                                    controller.shutdown_pi, controller=controller)
        self.btn_power.grid(row=0, column=3, sticky="nsew")

        # Define Navigation
        self.nav_widgets = [self.btn_back, self.btn_left, self.btn_right, self.btn_power]
        
        # Horizontal Logic: Back <-> Left <-> Right <-> Power
        self.nav_map = {
            self.btn_back:  {'right': self.btn_left},
            self.btn_left:  {'left': self.btn_back, 'right': self.btn_right},
            self.btn_right: {'left': self.btn_left, 'right': self.btn_power},
            self.btn_power: {'left': self.btn_right}
        }
        
        self.footer_buttons = [self.btn_back, self.btn_left, self.btn_right, self.btn_power]
        self.footer_action_map = {} # Disable Hotkeys

    def update_content(self):
        p = self.controller.current_patient
        if p:
            txt = f"{p.get('name')}\nID: {p.get('PatientId')}"
            self.label.config(text="Patient Ready")
        else:
            txt = "No Patient Selected"
        self.info_label.config(text=txt)
        
        # Check scanned eyes
        left_done = self.controller.left_eye_results is not None
        right_done = self.controller.right_eye_results is not None
        
        # Update Left Button
        if left_done:
            # self.btn_left.config(state="disabled") # Allow re-scan
            self.btn_left.config(state="normal")
            self.btn_left.set_icon(":eye_l_closed:")
        else:
            self.btn_left.config(state="normal")
            self.btn_left.set_icon(":eye_l:")

        if right_done:
            # self.btn_right.config(state="disabled") # Allow re-scan
            self.btn_right.config(state="normal")
            self.btn_right.set_icon(":eye_r_closed:")
        else:
            self.btn_right.config(state="normal")
            self.btn_right.set_icon(":eye_r:")

        self.nav_widgets = [self.btn_back, self.btn_left, self.btn_right, self.btn_power]
        self.nav_map = {
            self.btn_back: {'right': self.btn_left},
            self.btn_left: {'left': self.btn_back, 'right': self.btn_right},
            self.btn_right: {'left': self.btn_left, 'right': self.btn_power},
            self.btn_power: {'left': self.btn_right}
        }

# Helper Class for Canvas Buttons
class CanvasProxyBtn:
    """ Mimics AppIconBtn interface but for Canvas items """
    def __init__(self, canvas, tag_name, command, color, normal_color=None):
        self.canvas = canvas
        self.tag = tag_name
        self.command = command
        self.state = 'normal'
        self.base_color = color
        self.normal_color = normal_color if normal_color else color
        # active_color is slightly lighter
        self.active_color = "#33d9b2" if color == "#00b894" else color 
        
    def invoke(self):
        if self.state != 'disabled':
            self.command()
            
    def config(self, **kwargs):
        if 'state' in kwargs:
            self.state = kwargs['state']
            # Update visual to show disabled state
            fill = "#555" if self.state == 'disabled' else self.base_color
            self.canvas.itemconfig(f"{self.tag}_bg", fill=fill)
            
    def cget(self, key):
        if key == 'state': return self.state
        return None
        
    def set_focus(self, is_focused):
        # Highlight outline if focused
        width = 4 if is_focused else 0
        self.canvas.itemconfig(f"{self.tag}_bg", width=width, outline="white")

    def focus_set(self):
        # Dummy method to satisfy controller interface
        pass
        
    def set_icon(self, icon_name):
        # Not fully implemented for proxy, but needed for some generic calls
        pass

class CameraPreviewPage(BaseFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        self.controller = controller
        self.cap = None
        self.running = False
        self.eye = None
        self.is_analyzing = False

        # Fullscreen layout
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        
        # --- Canvas for Video + UI ---
        self.canvas = tk.Canvas(self, bg="black", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        
        # Image Item Container on Canvas
        self.image_id = self.canvas.create_image(0, 0, anchor="nw")
        
        # --- UI Proxies ---
        self.btn_back_proxy = CanvasProxyBtn(self.canvas, "btn_back", self.go_back, controller.colors['accent_teal'])
        self.btn_start_proxy = CanvasProxyBtn(self.canvas, "btn_start", self.start_processing, controller.colors['accent_teal'])
        self.btn_stop_proxy = CanvasProxyBtn(self.canvas, "btn_stop", self.cancel_processing, "#ff4757") # Red
        
        # Initial Navigation (Normal Mode)
        self.update_nav_map_normal()
        
        # Bind Clicks
        self.canvas.tag_bind("btn_back", "<Button-1>", lambda e: self.go_back())
        self.canvas.tag_bind("btn_start", "<Button-1>", lambda e: self.start_processing())
        self.canvas.tag_bind("btn_stop", "<Button-1>", lambda e: self.cancel_processing())
        
        # Handle Resize
        self.canvas.bind("<Configure>", self.reposition_ui)

    def update_nav_map_normal(self):
        # Strict mapping: Left->Back, Right->Start.
        # Up/Down do nothing (empty list/map entry effectively ignores them in global handler)
        self.nav_widgets = [self.btn_back_proxy, self.btn_start_proxy]
        self.nav_map = {
            self.btn_back_proxy: {},
            self.btn_start_proxy: {}
        }
        self.footer_buttons = [self.btn_back_proxy, self.btn_start_proxy]
        self.footer_action_map = {
             'left': self.btn_back_proxy,
             'right': self.btn_start_proxy
             # 'up' and 'down' omitted -> No Action
        }

    def update_nav_map_analyzing(self):
         # All keys -> Stop
         self.nav_widgets = [self.btn_stop_proxy]
         self.nav_map = {}
         self.footer_buttons = [self.btn_stop_proxy]
         self.footer_action_map = {
             'down': self.btn_stop_proxy
         }

    def draw_buttons(self, width, height):
        self.canvas.delete("ui") # Clear old UI
        
        if self.is_analyzing:
             self.draw_analysis_ui(width, height)
        else:
             self.draw_normal_ui(width, height)
             
    def draw_normal_ui(self, width, height):
        btn_size = 70; margin = 20
        # Back
        bx, by = margin + btn_size/2, height - margin - btn_size/2
        self.canvas.create_oval(bx-btn_size/2, by-btn_size/2, bx+btn_size/2, by+btn_size/2, 
                                fill=self.controller.colors['accent_teal'], outline="", tags=("ui", "btn_back", "btn_back_bg"))
        self.draw_icon_back(bx, by, btn_size, "btn_back")
        # Start
        sx, sy = width - margin - btn_size/2, height - margin - btn_size/2
        self.canvas.create_oval(sx-btn_size/2, sy-btn_size/2, sx+btn_size/2, sy+btn_size/2, 
                                fill=self.controller.colors['accent_teal'], outline="", tags=("ui", "btn_start", "btn_start_bg"))
        self.draw_icon_start(sx, sy, btn_size, "btn_start")

    def draw_analysis_ui(self, width, height):
         # Text Top/Center
         self.canvas.create_text(width/2, 60, text="Analyzing...", font=("Segoe UI", 24, "bold"), fill="white", tags="ui")
         self.canvas.create_text(width/2, 100, text="Keep device steady", font=("Segoe UI", 14), fill="#ccc", tags="ui")
         
         # Stop Button Bottom Center
         btn_size = 60
         cx, cy = width/2, height - 50
         self.canvas.create_oval(cx-btn_size/2, cy-btn_size/2, cx+btn_size/2, cy+btn_size/2,
                                 fill="#ff4757", outline="white", width=2, tags=("ui", "btn_stop", "btn_stop_bg"))
         # Stop Icon Square
         s = btn_size * 0.35
         self.canvas.create_rectangle(cx-s, cy-s, cx+s, cy+s, fill="white", outline="", tags=("ui", "btn_stop"))
         
         self.canvas.create_text(cx, cy + btn_size/2 + 15, text="STOP", font=("Segoe UI", 10, "bold"), fill="white", tags="ui")

    def draw_icon_back(self, cx, cy, size, tag):
        # Draw :back: icon geometry on canvas with tag
        sw = size * 0.4 
        sh = size * 0.12 
        ah = size * 0.25 
        tx, ty = cx - size * 0.25, cy
        twx, twy = tx + ah, ty - ah
        bwx, bwy = tx + ah, ty + ah
        self.canvas.create_polygon(tx, ty, twx, twy, twx, ty-sh/2, cx+size*0.25, ty-sh/2,
                                   cx+size*0.25, ty+sh/2, bwx, ty+sh/2, bwx, bwy,
                                   fill="white", outline="", tags=("ui", tag))

    def draw_icon_start(self, cx, cy, size, tag):
        # Draw :arrow_r: icon geometry
        sw = size * 0.4; sh = size * 0.12; ah = size * 0.25 
        tx, ty = cx + size * 0.25, cy
        twx, twy = tx - ah, ty - ah
        bwx, bwy = tx - ah, ty + ah
        self.canvas.create_polygon(tx, ty, twx, twy, twx, ty-sh/2, cx-size*0.25, ty-sh/2,
                                   cx-size*0.25, ty+sh/2, bwx, ty+sh/2, bwx, bwy,
                                   fill="white", outline="", tags=("ui", tag))

    def reposition_ui(self, event=None):
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w > 1 and h > 1:
            self.draw_buttons(w, h)

    def start_preview(self, eye):
        self.eye = eye
        self.running = True
        self.is_analyzing = False # Reset state
        self.update_nav_map_normal() # Ensure normal nav map
        self.controller.refresh_navigation() # Update controller's nav
        
        # Turn ON IR for positioning
        if hasattr(self.controller, 'ir_controller'):
             try: self.controller.ir_controller.turn_on_ir()
             except: pass
             
        # self.show_frame() # Handled by controller push now
        # Trigger initial draw
        self.canvas.update_idletasks()
        self.reposition_ui()

    def update_image(self, frame):
        # Called by controller's update_ui_loop
        if not self.running: return
        
        # Resize to fit canvas? 
        # For performance, maybe just flip RGB and show
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(frame))
        self.canvas.imgtk = img # Keep ref
        self.canvas.itemconfig(self.image_id, image=img)

    # def show_frame(self): ... REMOVED (Replaced by push model)
        
    def start_processing(self):
        if not self.running: return
        
        if self.controller.process and self.controller.process.is_alive():
             return 
        
        # Enter Analysis State
        self.running = False # STOP THE LOOP so it doesn't fight for camera
        self.is_analyzing = True
        self.analysis_start_time = time.time() # Debounce start
        self.update_nav_map_analyzing()
        self.controller.refresh_navigation()
        self.reposition_ui()
        
        self.controller.start_realtime(self.eye)

    def cancel_processing(self):
        # Debounce: Ignore cancel attempts within 1.0s of starting
        if hasattr(self, 'analysis_start_time'):
            if time.time() - self.analysis_start_time < 1.0:
                print("Ignored debounce cancel")
                return

        # Update text
        self.canvas.delete("ui")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.canvas.create_text(w/2, h/2, text="Stopping...", font=("Segoe UI", 24, "bold"), fill="white", tags="ui")
        self.canvas.update() 
        
        self.controller.cancel_realtime()

    def stop_processing_and_reset(self):
        self.is_analyzing = False
        self.update_nav_map_normal()
        self.controller.refresh_navigation()
        self.reposition_ui()
        # Restart the loop if we are staying here
        if not self.running:
             self.running = True
             if hasattr(self.controller, 'ir_controller'):
                 try: self.controller.ir_controller.turn_on_ir()
                 except: pass
             # self.show_frame()

    def go_back(self):
        self.stop_preview()
        self.controller.show_frame(AssessmentPage)

    def stop_preview(self):
        self.running = False
        # Turn OFF IR when leaving preview
        if hasattr(self.controller, 'ir_controller'):
             try: self.controller.ir_controller.turn_off_ir()
             except: pass


    def update_nav_map_normal(self):
        # 1. Back (Left) <-> Start (Right)
        # Note: These are Proxy Buttons
        self.nav_widgets = [self.btn_back_proxy, self.btn_start_proxy]
        self.nav_map = {
            self.btn_back_proxy: {'right': self.btn_start_proxy},
            self.btn_start_proxy: {'left': self.btn_back_proxy}
        }

    def update_nav_map_analyzing(self):
        # Only STOP button is active
        self.nav_widgets = [self.btn_stop_proxy]
        self.nav_map = {
            self.btn_stop_proxy: {} # No nav, just select
        }

class InterimReportPage(BaseFrame):
    def __init__(self,parent,controller):
        super().__init__(parent,controller)
        
        # Layout
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_columnconfigure(0, weight=1)

        # Center Content: Table
        self.center_frame = tk.Frame(self, bg=self.cget('bg'))
        self.center_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=5)
        
        # Footer
        footer_frame=tk.Frame(self, height=85, bg=self.cget('bg'))
        footer_frame.grid(row=1, column=0, sticky="ew")
        footer_frame.pack_propagate(False)
        for i in range(4): footer_frame.grid_columnconfigure(i, weight=1)
        
        # 1. Homepage (Left)
        self.btn_home = AppIconBtn(footer_frame, "HOME", ":back:", 
                       controller.colors['accent_orange'], controller.go_home, controller=controller)
        self.btn_home.grid(row=0, column=0, sticky="nsew")

        # 2. Rescan (Left)
        self.btn_rescan = AppIconBtn(footer_frame, "RESCAN", ":retake:", 
                       controller.colors['accent_red'], self.rescan, controller=controller)
        self.btn_rescan.grid(row=0, column=1, sticky="nsew")
        
        # 3. Save and Continue (Left) -> actually "Next" to scan other eye
        self.btn_continue = AppIconBtn(footer_frame, "CONTINUE", ":check:", 
                       controller.colors['accent_green'], controller.save_and_continue, controller=controller)
        self.btn_continue.grid(row=0, column=2, sticky="nsew")
        
        # 4. Graph (Left) -> Proceed to Graph
        self.btn_graph = AppIconBtn(footer_frame, "GRAPH", ":chart:", # Need :chart: icon support or use text
                       controller.colors['accent_blue'], self.show_graph, controller=controller)
        self.btn_graph.grid(row=0, column=3, sticky="nsew")
        
        self.nav_widgets=[self.btn_home, self.btn_rescan, self.btn_continue, self.btn_graph]
        self.nav_map = {
            self.btn_home: {'right': self.btn_rescan},
            self.btn_rescan: {'left': self.btn_home, 'right': self.btn_continue},
            self.btn_continue: {'left': self.btn_rescan, 'right': self.btn_graph},
            self.btn_graph: {'left': self.btn_continue}
        }
        
        self.footer_buttons = [self.btn_home, self.btn_rescan, self.btn_continue, self.btn_graph]
        self.footer_action_map = {
             'left': self.btn_home,
             'up': self.btn_rescan,
             'down': self.btn_continue,
             'right': self.btn_graph
        }

    def update_content(self):
        # Clear previous table
        for w in self.center_frame.winfo_children(): w.destroy()
        
        # Get Data (Random if missing for now)
        data = self.controller.last_analysis_result
        if not data:
            data = generate_mock_data()
            self.controller.last_analysis_result = data
            
        render_results_table(self.center_frame, self.controller, 
                             left=data if self.controller.current_eye=='Left' else None,
                             right=data if self.controller.current_eye=='Right' else None)

    def rescan(self):
        # Discard current result and go back to camera
        self.controller.last_analysis_result = None
        self.controller.show_camera_preview(self.controller.current_eye)

    def show_graph(self):
        self.controller.show_frame(GraphPage)

class FinalReportPage(BaseFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Layout
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_columnconfigure(0, weight=1)

        # Center Content: Table
        self.center_frame = tk.Frame(self, bg=self.cget('bg'))
        self.center_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=5)
        
        # Footer
        footer_frame = tk.Frame(self, bg=self.cget('bg'), height=85)
        footer_frame.grid(row=1, column=0, sticky="ew")
        footer_frame.pack_propagate(False)
        for i in range(4): footer_frame.grid_columnconfigure(i, weight=1)
        
        # 1. Homepage
        self.btn_home = AppIconBtn(footer_frame, "HOME", ":home:",
                                   controller.colors['accent_orange'], controller.go_home, controller=controller)
        self.btn_home.grid(row=0, column=0, sticky="nsew")
        
        # 2. Power Off
        self.btn_off = AppIconBtn(footer_frame, "POWER", ":power:",
                                  controller.colors['danger'], controller.shutdown_pi, controller=controller)
        self.btn_off.grid(row=0, column=1, sticky="nsew")

        # 3. Save and Continue
        self.btn_save = AppIconBtn(footer_frame, "SAVE", ":save:",
                                   controller.colors['accent_teal'], self.save_data, controller=controller)
        self.btn_save.grid(row=0, column=2, sticky="nsew")
        
        # 4. Proceed to Graph
        self.btn_graph = AppIconBtn(footer_frame, "GRAPH", ":chart:",
                                    controller.colors['accent_blue'], self.show_graph, controller=controller)
        self.btn_graph.grid(row=0, column=3, sticky="nsew")
        
        self.nav_widgets = [self.btn_home, self.btn_off, self.btn_save, self.btn_graph]
        self.nav_map = {
            self.btn_home: {'right': self.btn_off},
            self.btn_off: {'left': self.btn_home, 'right': self.btn_save},
            self.btn_save: {'left': self.btn_off, 'right': self.btn_graph},
            self.btn_graph: {'left': self.btn_save}
        }
        
        self.footer_buttons = [self.btn_home, self.btn_off, self.btn_save, self.btn_graph]
        self.footer_action_map = {
             'left': self.btn_home,
             'up': self.btn_off,
             'down': self.btn_save,
             'right': self.btn_graph
        }

    def update_content(self):
        for w in self.center_frame.winfo_children(): w.destroy()
        
        # Ensure we have data for both eyes (or mock)
        if not self.controller.left_eye_results:
            self.controller.left_eye_results = generate_mock_data()
        if not self.controller.right_eye_results:
            self.controller.right_eye_results = generate_mock_data()
            
        render_results_table(self.center_frame, self.controller, 
                             left=self.controller.left_eye_results,
                             right=self.controller.right_eye_results)
    
    def save_data(self):
        self.controller.save_and_continue() # Actually logic handles saving
        # User said: "save plot in out plot folder for now take some random output value and show graph and table"
        # We are already showing table. Maybe show message?
        tk.messagebox.showinfo("Saved", "Data saved successfully.")

    def show_graph(self):
        self.controller.show_frame(GraphPage)

class GraphPage(BaseFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Layout
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_columnconfigure(0, weight=1)
        
        self.graph_frame = tk.Frame(self, bg=self.cget('bg'))
        self.graph_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        # Footer
        footer_frame = tk.Frame(self, height=85, bg=self.cget('bg'))
        footer_frame.grid(row=1, column=0, sticky="ew")
        footer_frame.pack_propagate(False)
        footer_frame.grid_columnconfigure(0, weight=1) # Back
        footer_frame.grid_columnconfigure(1, weight=1) # Next
        
        # Back (Left)
        self.btn_back = AppIconBtn(footer_frame, "BACK", ":back:", 
                                   controller.colors['accent_secondary'], self.go_back, controller=controller)
        self.btn_back.grid(row=0, column=0, sticky="nsew", padx=5)
        
        # Next (Right)
        self.btn_next = AppIconBtn(footer_frame, "NEXT", ":arrow_r:", 
                                   controller.colors['accent_teal'], self.do_next, controller=controller)
        self.btn_next.grid(row=0, column=1, sticky="nsew", padx=5)
        
        # Initial Map (Will be updated in update_content)
        self.footer_buttons = [self.btn_back, self.btn_next]
        self.footer_action_map = {
             'left': self.btn_back,
             'right': self.btn_next
        }
        
        self.nav_widgets = [self.btn_back, self.btn_next]
        self.nav_map = {
            self.btn_back: {'right': self.btn_next},
            self.btn_next: {'left': self.btn_back}
        }
        
        self.image_label = tk.Label(self.graph_frame, bg=self.cget('bg'))
        self.image_label.pack(expand=True, fill="both")

    def update_content(self):
        # Generate Plot Image
        left = self.controller.left_eye_results
        right = self.controller.right_eye_results
        
        current = self.controller.last_analysis_result
        
        l_data = left
        r_data = right
        
        if self.controller.current_eye == "Left" and current: l_data = current
        if self.controller.current_eye == "Right" and current: r_data = current
        
        # Button Logic: If both eyes, remove NEXT button
        has_next = False
        if l_data and r_data:
            self.btn_next.grid_remove()
        else:
            self.btn_next.grid()
            has_next = True
            
        # Strict Keyboard Mapping
        # Left -> Back (Always)
        # Right -> Next (Only if has_next)
        # Up/Down -> None (Ignored)
        self.footer_action_map = {'left': self.btn_back}
        
        # Spatial Nav Map
        self.nav_widgets = [self.btn_back]
        self.nav_map = {self.btn_back: {}}
        
        if has_next:
             self.footer_action_map['right'] = self.btn_next
             self.btn_next.state = 'normal'
             
             self.nav_widgets.append(self.btn_next)
             self.nav_map[self.btn_back]['right'] = self.btn_next
             self.nav_map[self.btn_next] = {'left': self.btn_back}
             
        # Generate Plot Image
        img = generate_graph_image(l_data, r_data)
        self.photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.photo)

    def go_back(self):
        # Logic: If both eyes are scanned, Back -> Final Report.
        # Else -> Interim Report.
        
        l = self.controller.left_eye_results
        r = self.controller.right_eye_results
        cur = self.controller.last_analysis_result
        eye = self.controller.current_eye
        
        # Determine strict presence of data
        # Note: 'cur' is the result of the *just completed* scan.
        # If 'l' is None but 'eye' is 'Left' and 'cur' exists, then we effectively have Left data.
        
        has_left = l is not None or (eye == 'Left' and cur is not None)
        has_right = r is not None or (eye == 'Right' and cur is not None)
        
        if has_left and has_right:
            # Both eyes scanned. Go to Final Report.
            # IMPORTANT: Ensure the 'unsaved' current eye is set in controller so FinalReport sees it.
            if eye == 'Left' and not l and cur:
                self.controller.left_eye_results = cur
            if eye == 'Right' and not r and cur:
                self.controller.right_eye_results = cur
                
            self.controller.show_frame(FinalReportPage)
        else:
            # Only one eye or no data. Go to Interim.
            self.controller.show_frame(InterimReportPage)

    def do_next(self):
        # If both eyes are scanned, Next should go to Final Report, not Assessment
        if self.controller.left_eye_results and self.controller.right_eye_results:
             self.controller.show_frame(FinalReportPage)
        else:
             # Redirect to Assessment Page (save flows there)
             self.controller.save_and_continue()

# --- Helper Functions ---
import random
import random
def generate_mock_data():
    # Realistic PLR Curve Generation (180 points @ 30fps = 6s)
    target_fps = 30
    duration = 6.0
    num_points = int(target_fps * duration)
    
    # Time array: 0 to 6s
    timestamps = [round(i * (duration / num_points), 3) for i in range(num_points)]
    sizes = []
    
    # Physiological Parameters for Mock
    baseline = random.uniform(4.2, 4.8)    # ~4.5 mm
    constriction_velocity = random.uniform(3.5, 4.5) # Fast drop
    min_size = random.uniform(2.5, 3.2)    # ~2.8 mm
    onset_delay = 1.0 # Flash at 1.0s
    latency = random.uniform(0.2, 0.25)    # Reaction time
    constriction_duration = random.uniform(0.8, 1.0) 
    recovery_tau = random.uniform(2.0, 3.0) 
    
    # Derived events
    t_start_constrict = onset_delay + latency
    t_peak_constrict = t_start_constrict + constriction_duration
    
    for t in timestamps:
        noise = random.uniform(-0.02, 0.02) # Tiny sensor noise
        
        if t < t_start_constrict:
            # Baseline Phase
            val = baseline
        elif t < t_peak_constrict:
            # Constriction Phase (Smooth Transition)
            # Normalized time 0->1
            p = (t - t_start_constrict) / constriction_duration
            # Cosine interpolation: 1 -> 0
            factor = (math.cos(p * math.pi) + 1) / 2
            val = min_size + (baseline - min_size) * factor
        else:
            # Recovery Phase (Exponential)
            dt = t - t_peak_constrict
            recovery_factor = 1 - math.exp(-dt / recovery_tau)
            val = min_size + (baseline - min_size) * recovery_factor
            
        sizes.append(round(val + noise, 2))

    # Calculate consistent metrics based on this curve
    max_sz = baseline
    min_sz = min_size
    ch = ((max_sz - min_sz) / max_sz) * 100
    
    metrics = [
        ["NPi", f"{random.uniform(4.2, 4.8):.1f}"], # Normal NPi
        ["Dia", f"{max_sz:.2f} mm"],
        ["MIN", f"{min_sz:.2f} mm"],
        ["CH", f"{ch:.0f}%"],
        ["CV", f"{random.uniform(2.5, 3.5):.2f} mm/s"], # Constriction Vel
        ["MCV", f"{random.uniform(4.0, 5.5):.2f} mm/s"], # Max CV
        ["LAT", f"{latency:.2f} sec"],
        ["DV", f"{random.uniform(0.8, 1.5):.2f} mm/s"], # Dilation Vel
    ]
    
    return {"metrics": metrics, "timestamps": timestamps, "sizes": sizes}

def render_results_table(parent, controller, left=None, right=None):
    # Table Grid
    # Cols: Label, Right (Green), Left (Yellow), Diff (Mixed)
    
    # Configure Parent for Grid Lines (Blue Background)
    # The gaps between cells will show this color
    grid_color = "#1E3F66" # A distinct blueish tone
    parent.config(bg=grid_color)
    
    # Grid configuration to center/fill
    parent.grid_columnconfigure(0, weight=2) # Label col slightly wider?
    parent.grid_columnconfigure(1, weight=1)
    parent.grid_columnconfigure(2, weight=1)
    parent.grid_columnconfigure(3, weight=2) # Diff col wider

    # Use smaller font to fit 320px height (-35 header -85 footer = 200px available)
    # 9 rows => ~22px per row
    font_header = ("Segoe UI", 10, "bold")
    font_row = ("Segoe UI", 10, "bold") 
    font_val = ("Segoe UI", 10, "bold") # Bold values for clarity
    
    cell_bg = "black" # Cells are black
    
    # Header Colors: All White
    headers = ["", "PATIENT RIGHT", "PATIENT LEFT", "DIFF"]
    
    for i, h in enumerate(headers):
        # Pad y=1 implies horizontal line effect if row gap exists
        tk.Label(parent, text=h, font=font_header, 
                 bg=cell_bg, fg="white").grid(row=0, column=i, sticky="nsew", padx=0, pady=(0, 1))
        
    # Parameters with Units
    params_map = [
        ("NPi", "NPi"),
        ("Size [mm]", "Dia"), # Mapped from internal 'Dia'
        ("Min [mm]", "MIN"),
        ("CH [%]", "CH"),
        ("CV [mm/s]", "CV"),
        ("MCV [mm/s]", "MCV"),
        ("LAT [s]", "LAT"),
        ("DV [mm/s]", "DV")
    ]
    
    # Colors
    c_right = "#00FF00" # Bright Green
    c_left = "#FFFF00"  # Bright Yellow
    c_white = "white"
    
    for r, (label_text, key) in enumerate(params_map):
        row = r + 1
        # Label (White) - First Col
        tk.Label(parent, text=label_text, font=font_row, 
                 bg=cell_bg, fg="white", anchor="w").grid(row=row, column=0, sticky="nsew", padx=0, pady=(0, 1))
        
        # Right Value (Green)
        r_val = "-"
        r_num = None
        if right:
            item = next((x for x in right['metrics'] if x[0] == key), None)
            if item: 
                r_val = item[1].replace(" mm", "").replace(" sec", "").replace("%","")
                try: r_num = float(r_val)
                except: pass
            
        tk.Label(parent, text=r_val, font=font_val, 
                 bg=cell_bg, fg=c_right).grid(row=row, column=1, sticky="nsew", padx=0, pady=(0, 1))

        # Left Value (Yellow)
        l_val = "-"
        l_num = None
        if left:
             item = next((x for x in left['metrics'] if x[0] == key), None)
             if item: 
                 l_val = item[1].replace(" mm", "").replace(" sec", "").replace("%","")
                 try: l_num = float(l_val)
                 except: pass
        
        tk.Label(parent, text=l_val, font=font_val, 
                 bg=cell_bg, fg=c_left).grid(row=row, column=2, sticky="nsew", padx=0, pady=(0, 1))

        # Mixed Color Diff
        diff_frame = tk.Frame(parent, bg=cell_bg)
        diff_frame.grid(row=row, column=3, sticky="nsew", padx=0, pady=(0, 1))
        
        # Center the diff content
        diff_inner = tk.Frame(diff_frame, bg=cell_bg)
        diff_inner.pack(expand=True)
        
        if l_num is not None and r_num is not None:
             try:
                 diff = abs(l_num - r_num)
                 diff_str = f"{diff:.2f}"
                 
                 f_b = ("Segoe UI", 10, "bold")
                 f_n = ("Segoe UI", 10, "bold")
                 
                 if l_num >= r_num:
                     # L > R
                     tk.Label(diff_inner, text="L", font=f_b, bg=cell_bg, fg=c_left).pack(side="left")
                     tk.Label(diff_inner, text=" > ", font=f_n, bg=cell_bg, fg=c_white).pack(side="left")
                     tk.Label(diff_inner, text="R", font=f_b, bg=cell_bg, fg=c_right).pack(side="left")
                 else:
                     # R > L
                     tk.Label(diff_inner, text="R", font=f_b, bg=cell_bg, fg=c_right).pack(side="left")
                     tk.Label(diff_inner, text=" > ", font=f_n, bg=cell_bg, fg=c_white).pack(side="left")
                     tk.Label(diff_inner, text="L", font=f_b, bg=cell_bg, fg=c_left).pack(side="left")
                     
                 tk.Label(diff_inner, text=f" {diff_str}", font=f_n, bg=cell_bg, fg=c_white).pack(side="left")
                 
             except: pass
        else:
             tk.Label(diff_inner, text="", font=("Segoe UI", 9), bg=cell_bg, fg="gray").pack(side="left")

from matplotlib.backends.backend_agg import FigureCanvasAgg
def generate_graph_image(left_data, right_data):
    # Black background as per screenshot
    # Size: 4.6 width matches ~460px (fits 480), 2.0 height matches 200px (fits available space)
    fig = matplotlib.figure.Figure(figsize=(4.6, 2.0), dpi=100)
    fig.patch.set_facecolor('black')
    ax = fig.add_subplot(111)
    ax.set_facecolor('black')
    
    # Colors: Left=Yellow, Right=Green
    c_left = "#FFFF00"
    c_right = "#00FF00"
    
    if left_data:
        ax.plot(left_data['timestamps'], left_data['sizes'], color=c_left, label='Patient Left', linewidth=2, marker='o', markersize=2)
    
    if right_data:
        ax.plot(right_data['timestamps'], right_data['sizes'], color=c_right, label='Patient Right', linewidth=2, marker='o', markersize=2)
        
    # Axis styling
    # White axis lines and labels
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    ax.tick_params(axis='x', colors='white', labelsize=8)
    ax.tick_params(axis='y', colors='white', labelsize=8)
    
    # Professional Labels
    ax.set_xlabel("Time [s]", color='white', fontsize=9, fontweight='bold')
    ax.set_ylabel("Size [mm]", color='white', fontsize=9, fontweight='bold')
    
    # Grid enabled to match pupil_processing style
    ax.grid(True, linestyle='--', alpha=0.3, color='#555555') 
    
    # Legend - Minimal
    if left_data or right_data: 
        legend = ax.legend(facecolor='black', edgecolor='black', labelcolor='white', fontsize=8, loc='upper right')
    
    # Tight layout to ensure labels are not cut off
    fig.tight_layout(pad=1.5)
    
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    rgba =  np.asarray(canvas.buffer_rgba())
    return Image.fromarray(rgba)

import numpy as np # Ensure numpy is imported or just use PIL from bytes


class SettingsPage(BaseFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, controller)

        # Layout: Center Content + Footer
        self.grid_rowconfigure(0, weight=1) 
        self.grid_rowconfigure(1, weight=0) # Footer fixed
        self.grid_columnconfigure(0, weight=1)

        # --- Center Content (Placeholder) ---
        center_frame = tk.Frame(self, bg=self.cget('bg'))
        center_frame.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)
        
        tk.Label(center_frame, text="⚙", font=("Segoe UI Emoji", 48), 
                 bg=self.cget('bg'), fg=controller.colors['available']).pack(pady=(20, 10))
                 
        tk.Label(center_frame, text="System Configuration", 
                 font=controller.fonts['header'], bg=self.cget('bg'), 
                 fg="white").pack()
                 
        tk.Label(center_frame, text="(Inactive)", 
                 font=controller.fonts['label'], bg=self.cget('bg'), 
                 fg=controller.colors['text_secondary']).pack(pady=5)

        # --- Footer ---
        footer_frame = tk.Frame(self, height=85, bg=self.cget('bg'))
        footer_frame.grid(row=1, column=0, sticky="ew")
        footer_frame.pack_propagate(False)
        for i in range(4): footer_frame.grid_columnconfigure(i, weight=1)

        # 1. DATE (Left)
        self.btn_date = AppIconBtn(footer_frame, "DATE", ":chart:", # Using chart icon as placeholder or add :calendar:
                                   controller.colors['accent_teal'], self.toggle_date, controller=controller)
        self.btn_date.grid(row=0, column=0, sticky="nsew")

        # 2. TIME (Up)
        self.btn_time = AppIconBtn(footer_frame, "TIME", ":check:", # Placeholder icon
                                   controller.colors['accent_teal'], self.toggle_time, controller=controller)
        self.btn_time.grid(row=0, column=1, sticky="nsew")

        # 3. RESULT (Down)
        self.btn_result = AppIconBtn(footer_frame, "RESULT", ":chart:", 
                                     controller.colors['accent_blue'], lambda: print("Results Clicked"), controller=controller)
        self.btn_result.grid(row=0, column=2, sticky="nsew")
        
        # 4. BACK (Right)
        self.btn_back = AppIconBtn(footer_frame, "BACK", ":back:", 
                                   controller.colors['accent_orange'], controller.go_home, controller=controller)
        self.btn_back.grid(row=0, column=3, sticky="nsew")

        # --- Navigation Map (Footer Mode) ---
        self.footer_buttons = [self.btn_date, self.btn_time, self.btn_result, self.btn_back]
        self.footer_action_map = {
             'left': self.btn_date,
             'up': self.btn_time,
             'down': self.btn_result,
             'right': self.btn_back
        }
        
        # Standard Nav empty as auto-footer mode takes over
        self.nav_widgets = []
        self.nav_map = {}

    def toggle_date(self):
        # Toggle label text
        current = self.btn_date.cget("text")
        if "DATE" in current:
            now = datetime.now().strftime("%d/%m")
            self.btn_date.config(text=now)
        else:
            self.btn_date.config(text="DATE")

    def toggle_time(self):
        current = self.btn_time.cget("text")
        if "TIME" in current:
            now = datetime.now().strftime("%H:%M")
            self.btn_time.config(text=now)
        else:
            self.btn_time.config(text="TIME")


if __name__=="__main__":
    multiprocessing.freeze_support()
    root=tk.Tk()
    
    # --- Enforce Full Screen ---
    root.attributes('-fullscreen', True)
    root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))
    # root.geometry("480x320") # Optional fallback if needed
    # root.resizable(False, False) # Fullscreen handles this
    
    app=PupillometerApp(root)
    root.mainloop()
