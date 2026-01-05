import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from screeninfo import get_monitors
import time
import base64
import threading
from openai import OpenAI
import keyboard
import tkinter as tk
import speech_recognition as sr
import pyttsx3

# --- CONFIG ---
OPENAI_API_KEY = "YOUR_API_KEY_HERE"
# Gesture Thresholds
CLICK_THRESH = 0.045    # Distance between thumb and index for click
CLICK_RELEASE_THRESH = 0.055 # Hysteresis: Release pinch
SCROLL_THRESH = 0.03   # Movement threshold for scrolling
ACCEL_FACTOR = 1.5     # Mouse acceleration factor
SCROLL_POWER = 2.5     # Scroll speed multiplier
PINCH_TIME_THRESH = 0.3 # Time to hold pinch for drag (Reduced for responsiveness)
R_CLICK_TIME_THRESH = 0.5 # Time to hold gesture for right click
AI_TRIGGER_COOLDOWN = 3.0 # Cooldown for AI trigger
FRAME_MARGIN = 120    # Margin from frame edges to map to screen

# --- SETUP ---
client = None
if OPENAI_API_KEY.startswith("sk-"):
    client = OpenAI(api_key=OPENAI_API_KEY)

tts_engine = pyttsx3.init()

def speak_now(text):
    """Asynchronous text-to-speech."""
    def _run():
        try: 
            tts_engine.say(text)
            tts_engine.runAndWait()
        except: pass
    threading.Thread(target=_run).start()

class GazePilotApp:
    def __init__(self):
        # UI Setup
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.85)
        self.root.config(bg="#1a1a1a")
        
        self.label = tk.Label(self.root, text="Hand Pilot V22 (Refined)", fg="#00ff00", bg="#1a1a1a", font=("Segoe UI", 14))
        self.label.pack(padx=20, pady=10)
        self.root.withdraw()
        
        self.running = True
        self.skeleton_mode = True # Default to Privacy Mode (Black BG)
        self.curr_x, self.curr_y = pyautogui.position()
        
        # --- State Variables ---
        self.pinch_start = 0
        self.is_dragging = False
        self.is_clicking = False # State for hysteresis
        self.last_r_click = 0
        self.last_ai = 0
        self.prev_scroll_x = 0
        self.prev_scroll_y = 0
        
        # Cursor Smoothing State
        self.prev_idx_x = 0
        self.prev_idx_y = 0
        
        self.rec = sr.Recognizer()
        self.mic = sr.Microphone()
        
        threading.Thread(target=self.run_engine, daemon=True).start()
        keyboard.add_hotkey('esc', self.quit)
        self.root.mainloop()

    def update_hud(self, text, show=True):
        """Updates the overlay HUD with status text."""
        def _update():
            self.label.config(text=text)
            if show:
                x, y = pyautogui.position()
                # Offset HUD slightly from cursor
                self.root.geometry(f"+{x+30}+{y+30}")
                self.root.deiconify()
            else: self.root.withdraw()
        self.root.after(0, _update)

    def analyze_context(self, x, y):
        """Placeholder for AI Context Analysis."""
        self.update_hud("👁️ Scanning...")
        # Simulate processing time
        time.sleep(1) 
        self.update_hud("", show=False)

    def _reset_gesture_state(self):
        """Resets gesture states when hand is lost to prevent stuck actions."""
        if self.is_dragging:
            pyautogui.mouseUp()
            self.is_dragging = False
            print("Hand lost: Released drag.")
        self.pinch_start = 0
        self.is_clicking = False

    def _map_coordinates(self, x_norm, y_norm, frame_w, frame_h, screen_w, screen_h):
        """
        Maps normalized hand coordinates (0-1) to screen coordinates.
        Uses a margin to allow reaching screen edges comfortably.
        """
        raw_x = np.interp(x_norm * frame_w, (FRAME_MARGIN, frame_w - FRAME_MARGIN), (0, 1))
        # Note: Camera Y is top-down (0=top), Screen Y is top-down (0=top)
        raw_y = np.interp(y_norm * frame_h, (FRAME_MARGIN, frame_h - FRAME_MARGIN), (0, 1))
        
        target_x = raw_x * screen_w
        target_y = raw_y * screen_h
        return target_x, target_y, raw_x, raw_y

    def _apply_smoothing(self, target_x, target_y, raw_x, raw_y):
        """
        Applies dynamic smoothing to cursor movement.
        """
        hand_speed = np.hypot(raw_x - self.prev_idx_x, raw_y - self.prev_idx_y)
        
        # smooth factor: 0.1 (flowy) to 0.9 (responsive)
        smooth = 0.05 + (hand_speed * ACCEL_FACTOR)
        smooth = min(0.9, smooth)
        
        self.curr_x += (target_x - self.curr_x) * smooth
        self.curr_y += (target_y - self.curr_y) * smooth
        
        self.prev_idx_x, self.prev_idx_y = raw_x, raw_y
        return int(self.curr_x), int(self.curr_y)

    def _is_fist_scroll_gesture(self, landmarks):
        """
        Detects SCROLL gesture (Fist / Grab).
        Checks if Index, Middle, Ring are CURLING (Tip > PIP).
        Note: Y increases downwards.
        If hand is upright: Tip > PIP means finger is bent down.
        """
        index_tip = landmarks[8]
        index_pip = landmarks[6] # PIP Joint
        middle_tip = landmarks[12]
        middle_pip = landmarks[10]
        ring_tip = landmarks[16]
        ring_pip = landmarks[14]
        
        # Check if tips are below PIP joints (Curled)
        # Assuming hand upright. If hand is inverted, this might flip.
        # But for normal desktop usage, hand is usually upright.
        return (index_tip.y > index_pip.y and 
                middle_tip.y > middle_pip.y and 
                ring_tip.y > ring_pip.y)

    def _is_l_shape_gesture(self, landmarks):
        """
        Detects 'L' shape: Index extended UP, Thumb extended SIDE.
        """
        index_tip = landmarks[8]
        index_pip = landmarks[6]
        thumb_tip = landmarks[4]
        thumb_ip  = landmarks[2] 
        middle_tip = landmarks[12]
        middle_pip = landmarks[10]
        
        return (index_tip.y < index_pip.y) and \
               (thumb_tip.y < thumb_ip.y) and \
               (middle_tip.y > middle_pip.y)

    def run_engine(self):
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(max_num_hands=1, 
                               min_detection_confidence=0.8, 
                               min_tracking_confidence=0.8)
        mp_drawing = mp.solutions.drawing_utils
        
        skeleton_conn_style = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=1)
        skeleton_point_style = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=3, circle_radius=3)

        try:
            monitors = get_monitors()
            if not monitors: raise Exception("No monitors found")
            monitor = monitors[0]
            w_scr, h_scr = monitor.width, monitor.height
        except Exception as e:
            print(f"Monitor error: {e}. Defaulting to 1920x1080.")
            w_scr, h_scr = 1920, 1080
        
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        pyautogui.FAILSAFE = False
        
        print(f"🚀 Engine V22 Refined Started. Screen: {w_scr}x{h_scr}")
        
        while self.running and cap.isOpened():
            success, image = cap.read()
            if not success: break
            
            image = cv2.flip(image, 1) # Mirror view
            h, w, _ = image.shape
            
            if self.skeleton_mode:
                display_image = np.zeros(image.shape, dtype=np.uint8)
            else:
                display_image = image.copy()

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            
            # Draw working area
            cv2.rectangle(display_image, (FRAME_MARGIN, FRAME_MARGIN), 
                          (w-FRAME_MARGIN, h-FRAME_MARGIN), (255, 0, 255), 1)
            
            if res.multi_hand_landmarks:
                lm_list = res.multi_hand_landmarks[0].landmark
                thumb = lm_list[4]
                index = lm_list[8]
                middle = lm_list[12]
                wrist = lm_list[0]
                
                # --- GESTURE CALCULATIONS ---
                
                # 1. Pointers
                target_x, target_y, raw_x, raw_y = self._map_coordinates(
                    index.x, index.y, w, h, w_scr, h_scr
                )
                
                # 2. Distances
                dist_idx = np.hypot(index.x - thumb.x, index.y - thumb.y) # Left Click
                dist_mid = np.hypot(middle.x - thumb.x, middle.y - thumb.y) # Right Click
                
                # 3. Mode Detection
                is_fist_scroll = self._is_fist_scroll_gesture(lm_list)
                is_l_shape = self._is_l_shape_gesture(lm_list)

                # --- CONTROL LOGIC PRIORITY: Click > Scroll > Move ---

                # A. LEFT CLICK / DRAG (Pinch)
                # Check hysteresis: Enter at CLICK_THRESH, Exit at CLICK_RELEASE_THRESH
                is_pinching = (dist_idx < CLICK_THRESH) if not self.is_clicking else (dist_idx < CLICK_RELEASE_THRESH)
                
                if is_pinching:
                    self.is_clicking = True
                    # If previously clicking, check for drag
                    if self.pinch_start == 0: 
                        self.pinch_start = time.time()
                    
                    # FREEZE CURSOR: Do NOT update position while initially pinching to avoid jitter
                    # But allow movement if DRAGGING starts
                    if (time.time() - self.pinch_start > PINCH_TIME_THRESH) and not self.is_dragging:
                        pyautogui.mouseDown()
                        self.is_dragging = True
                    
                    if self.is_dragging:
                        # Allow movement while dragging
                        move_x, move_y = self._apply_smoothing(target_x, target_y, raw_x, raw_y)
                        try: pyautogui.moveTo(move_x, move_y, _pause=False)
                        except: pass
                        cv2.putText(display_image, "DRAG", (50,50), cv2.FONT_HERSHEY_PLAIN, 2, (0,255,0), 2)
                    else:
                        # Freeze cursor visual helper
                        cv2.circle(display_image, (int(index.x*w), int(index.y*h)), 10, (0,255,0), -1)

                # B. RELEASE CLICK / DRAG
                elif self.is_clicking and not is_pinching:
                    self.is_clicking = False
                    if self.is_dragging:
                        pyautogui.mouseUp()
                        self.is_dragging = False
                    elif (time.time() - self.pinch_start < PINCH_TIME_THRESH):
                        pyautogui.click()
                    self.pinch_start = 0

                # C. RIGHT CLICK
                elif dist_mid < CLICK_THRESH:
                     # Lock cursor? Or allow move? Usually Right Click is static.
                     if (time.time() - self.last_r_click > R_CLICK_TIME_THRESH):
                         pyautogui.rightClick()
                         self.last_r_click = time.time()
                         cv2.putText(display_image, "R-CLICK", (50,100), cv2.FONT_HERSHEY_PLAIN, 2, (0,0,255), 2)

                # D. SCROLL (Fist)
                elif is_fist_scroll:
                    cv2.putText(display_image, "SCROLL (FIST)", (w-250, 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)
                    
                    # Logic: Move hand Up/Down relative to when scroll started? 
                    # Or continuous scroll based on offset from center?
                    # Let's stick to relative motion delta for now.
                    
                    # Stabilize: Use WRIST for scrolling reference to avoid finger jitter
                    curr_scroll_pt = wrist 
                    
                    dx = curr_scroll_pt.x - self.prev_scroll_x
                    dy = curr_scroll_pt.y - self.prev_scroll_y
                    
                    speed_mult = 1.0 + (abs(dy) * 50) 
                    
                    if abs(dy) > SCROLL_THRESH:
                        scroll_val = int(dy * -1000 * speed_mult * SCROLL_POWER)
                        pyautogui.scroll(scroll_val)
                    
                    # Update scroll ref (damped)
                    self.prev_scroll_x = curr_scroll_pt.x
                    self.prev_scroll_y = curr_scroll_pt.y
                
                # E. CURSOR MOVE (Default)
                else:
                    # Normal Cursor Movement
                    move_x, move_y = self._apply_smoothing(target_x, target_y, raw_x, raw_y)
                    try: pyautogui.moveTo(move_x, move_y, _pause=False)
                    except: pass
                    
                    # Reset Scroll Ref to current position to avoid jump when starting scroll
                    self.prev_scroll_x = wrist.x
                    self.prev_scroll_y = wrist.y

                # F. AI TRIGGER
                if is_l_shape and (time.time() - self.last_ai > AI_TRIGGER_COOLDOWN):
                      threading.Thread(target=self.analyze_context, args=(0,0)).start()
                      self.last_ai = time.time()

                # --- DRAWING ---
                mp_drawing.draw_landmarks(
                    display_image, 
                    res.multi_hand_landmarks[0], 
                    mp_hands.HAND_CONNECTIONS,
                    skeleton_point_style,
                    skeleton_conn_style
                )
            
            else:
                self._reset_gesture_state()

            cv2.imshow('Hand Pilot V22', display_image)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'): self.quit()
            elif k == ord('b'): self.skeleton_mode = not self.skeleton_mode 

        cap.release()
        cv2.destroyAllWindows()

    def quit(self):
        self.running = False
        self.root.quit()

if __name__ == "__main__":
    GazePilotApp()