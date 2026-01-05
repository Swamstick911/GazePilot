import customtkinter as ctk
import subprocess
import sys
import os
import signal
import json

# --- CONFIGURATION ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

CONFIG_FILE = "gazepilot_config_v2.json"

class LauncherApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("GazePilot V22")
        self.geometry("600x400")
        self.resizable(False, False)
        
        self.process = None
        self.current_mode = None
        
        # --- UI LAYOUT ---
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure((0, 1, 2), weight=1)
        
        # 1. Header
        self.lbl_title = ctk.CTkLabel(self, text="GazePilot", font=("Roboto Medium", 32, "bold"))
        self.lbl_title.grid(row=0, column=0, pady=(40, 10))
        
        self.lbl_status = ctk.CTkLabel(self, text="Ready to Fly", font=("Roboto", 14), text_color="gray")
        self.lbl_status.grid(row=0, column=0, pady=(0, 20), sticky="n")

        # 2. Main Controls (Frame)
        self.frame_controls = ctk.CTkFrame(self, fg_color="transparent")
        self.frame_controls.grid(row=1, column=0, padx=20, pady=10)
        
        # Hand Mode Button (Card-like)
        self.btn_hand = ctk.CTkButton(self.frame_controls, text="Hand Mode\n(Gestures)", 
                                      width=200, height=100, corner_radius=15, 
                                      font=("Roboto", 18), fg_color="#2ecc71", hover_color="#27ae60",
                                      command=lambda: self.launch_engine("hand"))
        self.btn_hand.grid(row=0, column=0, padx=15)
        
        # Head Mode Button
        self.btn_head = ctk.CTkButton(self.frame_controls, text="Head Mode\n(Face Control)", 
                                      width=200, height=100, corner_radius=15, 
                                      font=("Roboto", 18), fg_color="#3498db", hover_color="#2980b9",
                                      command=lambda: self.launch_engine("head"))
        self.btn_head.grid(row=0, column=1, padx=15)

        # 3. Footer / Stop
        self.btn_stop = ctk.CTkButton(self, text="STOP ENGINE", width=150, height=40, 
                                      fg_color="#e74c3c", hover_color="#c0392b", 
                                      state="disabled", text_color_disabled="#555555",
                                      command=self.stop_engine)
        self.btn_stop.grid(row=2, column=0, pady=30)
        
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def launch_engine(self, mode):
        self.stop_engine() # Ensure clean slate
        
        script = "hand_engine.py" if mode == "hand" else "head_engine.py"
        color = "#2ecc71" if mode == "hand" else "#3498db"
        
        self.lbl_status.configure(text=f"Running: {mode.title()} Mode...", text_color=color)
        self.btn_hand.configure(state="disabled", fg_color="#444444")
        self.btn_head.configure(state="disabled", fg_color="#444444")
        self.btn_stop.configure(state="normal", fg_color="#e74c3c")
        
        # Update Config
        self.update_config_mode(mode)
        
        # Launch Subprocess
        try:
            # sys.executable ensures we use the same python interpreter (venv)
            self.process = subprocess.Popen([sys.executable, script], cwd=os.getcwd())
            self.current_mode = mode
        except Exception as e:
            self.lbl_status.configure(text=f"Error: {str(e)}", text_color="red")
            self.reset_ui()

    def stop_engine(self):
        if self.process:
            self.process.terminate()
            self.process = None
        self.reset_ui()

    def reset_ui(self):
        self.lbl_status.configure(text="Ready", text_color="gray")
        self.btn_hand.configure(state="normal", fg_color="#2ecc71")
        self.btn_head.configure(state="normal", fg_color="#3498db")
        self.btn_stop.configure(state="disabled", fg_color="#333333")
        self.current_mode = None

    def update_config_mode(self, mode):
        # Update the 'mode' key in json so engines know what to expect (if they cared)
        # Engines mostly read their specific settings block, but good for persistence.
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, 'r') as f: data = json.load(f)
                data["mode"] = mode
                with open(CONFIG_FILE, 'w') as f: json.dump(data, f, indent=4)
            except: pass

    def on_close(self):
        self.stop_engine()
        self.destroy()

if __name__ == "__main__":
    app = LauncherApp()
    app.mainloop()
