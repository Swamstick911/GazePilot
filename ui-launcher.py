import customtkinter as ctk
import cv2
import threading
import json
import os
import time
import numpy as np
from PIL import Image, ImageTk
from screeninfo import get_monitors

# Note: We import mediapipe globally for the main thread, 
# but we ALSO import it inside threads to be safe.
import mediapipe 

# --- CONFIGURATION ---
CONFIG_FILE = "gazepilot_config.json"
DEFAULT_CONFIG = {
    "camera_index": 0,
    "sensitivity_x": 3000,
    "sensitivity_y": 2000,
    "calibration": {},
    "monitor_count": 1,
    "gestures": {
        "wink_left": "click",
        "wink_right": "right_click",
        "smile": "scroll_down",
        "raise_brows": "zoom_in"
    }
}

class GazePilotApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("GazePilot AI Control Center")
        self.geometry("1100x750")
        ctk.set_appearance_mode("Dark")

        self.config_data = self.load_config()
        
        # UI Layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        ctk.CTkLabel(self.sidebar, text="GazePilot", font=ctk.CTkFont(size=24, weight="bold")).pack(pady=30)
        
        self.btn_start = ctk.CTkButton(self.sidebar, text="▶ Start AI Control", fg_color="green", height=40, command=self.start_ai)
        self.btn_start.pack(padx=20, pady=10)
        
        self.btn_calib = ctk.CTkButton(self.sidebar, text="🎯 Calibrate Monitors", height=40, command=self.ask_monitor_count)
        self.btn_calib.pack(padx=20, pady=10)

        self.btn_save = ctk.CTkButton(self.sidebar, text="💾 Save Config", command=self.save_config)
        self.btn_save.pack(padx=20, pady=10)

        # Main Area
        self.tabview = ctk.CTkTabview(self)
        self.tabview.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        
        self.tab_cam = self.tabview.add("Camera & Status")
        self.tab_gestures = self.tabview.add("Gesture Mapping")

        # Camera Feed
        self.lbl_camera = ctk.CTkLabel(self.tab_cam, text="")
        self.lbl_camera.pack(expand=True, fill="both", padx=10, pady=10)
        
        # Setup Camera
        self.cap = cv2.VideoCapture(self.config_data["camera_index"])
        self.camera_running = True
        self.update_camera_frame()

    def update_camera_frame(self):
        if self.camera_running:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
                img = Image.fromarray(frame)
                ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(640, 480))
                self.lbl_camera.configure(image=ctk_img)
                self.lbl_camera.image = ctk_img
            self.lbl_camera.after(30, self.update_camera_frame)

    def ask_monitor_count(self):
        """ Step 1: Ask user how many monitors they have """
        dialog = ctk.CTkInputDialog(text="How many monitors are you using?", title="Monitor Setup")
        user_input = dialog.get_input()
        
        if user_input and user_input.isdigit():
            count = int(user_input)
            self.config_data["monitor_count"] = count
            self.save_config()
            self.run_calibration_wizard(count)
        else:
            print("Invalid input")

    def run_calibration_wizard(self, monitor_count):
        """ Step 2: Start the guided wizard """
        self.camera_running = False  # Pause preview
        
        self.calib_window = ctk.CTkToplevel(self)
        self.calib_window.title("Calibration Wizard")
        self.calib_window.geometry("600x400")
        self.calib_window.attributes("-topmost", True)

        self.total_monitors_to_calib = monitor_count
        self.current_calib_idx = 1 # Start with Monitor 1
        
        self.calib_label = ctk.CTkLabel(self.calib_window, text="Preparing...", font=("Arial", 18))
        self.calib_label.pack(pady=40)
        
        self.btn_next_calib = ctk.CTkButton(self.calib_window, text="Start", command=self.start_recording_thread) 
        self.btn_next_calib.pack(pady=20)
        
        self.update_wizard_ui()

    def update_wizard_ui(self):
        if self.current_calib_idx <= self.total_monitors_to_calib:
            self.calib_label.configure(text=f"Look at the CENTER of\nMonitor {self.current_calib_idx}\n(Keep head still)")
            self.btn_next_calib.configure(text="Start Recording", state="normal", command=self.start_recording_thread)
        else:
            self.calib_label.configure(text="✅ Calibration Complete!\nData saved.")
            self.btn_next_calib.configure(text="Finish", command=self.finish_calibration)

    def start_recording_thread(self):
        self.btn_next_calib.configure(state="disabled", text="Recording...")
        threading.Thread(target=self.record_calibration_data).start()

    def record_calibration_data(self):
        # --- CRITICAL FIX: Import inside thread ---
        import mediapipe as mp 
        
        # Now use the local 'mp' variable, NOT the global one
        mp_face = mp.solutions.face_mesh
        face_mesh = mp_face.FaceMesh(refine_landmarks=True, min_detection_confidence=0.5)
        
        yaw_samples = []
        pitch_samples = []
        
        # Record for 2 seconds
        for i in range(50):
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0].landmark
                    nose = lm[1]; left = lm[234]; right = lm[454]
                    yaw = (nose.x - (left.x + right.x)/2) * 10
                    pitch = (nose.y - (lm[159].y + lm[386].y)/2) * 10
                    yaw_samples.append(yaw)
                    pitch_samples.append(pitch)
            time.sleep(0.04)
            
        if yaw_samples:
            avg_yaw = np.mean(yaw_samples)
            avg_pitch = np.mean(pitch_samples)
            self.config_data["calibration"][str(self.current_calib_idx)] = {"yaw": avg_yaw, "pitch": avg_pitch}
            print(f"Monitor {self.current_calib_idx} calibrated: Yaw={avg_yaw:.2f}, Pitch={avg_pitch:.2f}")
        
        self.current_calib_idx += 1
        self.update_wizard_ui()

    def finish_calibration(self):
        self.save_config()
        self.calib_window.destroy()
        self.camera_running = True # Resume preview
        self.update_camera_frame()

    def start_ai(self):
        print("Starting AI Backend... (Next Step)")

    def load_config(self):
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE, 'r') as f: return json.load(f)
        return DEFAULT_CONFIG

    def save_config(self):
        with open(CONFIG_FILE, 'w') as f: json.dump(self.config_data, f, indent=4)

if __name__ == "__main__":
    app = GazePilotApp()
    app.mainloop()