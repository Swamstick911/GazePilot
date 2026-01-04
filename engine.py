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
CLICK_THRESH = 0.04
SCROLL_THRESH = 0.03
ACCEL_FACTOR = 1.5     
SCROLL_POWER = 2.5

# --- SETUP ---
client = None
if OPENAI_API_KEY.startswith("sk-"):
    client = OpenAI(api_key=OPENAI_API_KEY)

tts_engine = pyttsx3.init()
def speak_now(text):
    def _run():
        try: tts_engine.say(text); tts_engine.runAndWait()
        except: pass
    threading.Thread(target=_run).start()

class GazePilotApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.85)
        self.root.config(bg="#1a1a1a")
        
        self.label = tk.Label(self.root, text="Hand Pilot V21", fg="#00ff00", bg="#1a1a1a", font=("Segoe UI", 14))
        self.label.pack(padx=20, pady=10)
        self.root.withdraw()
        
        self.running = True
        self.curr_x, self.curr_y = pyautogui.position()
        
        # States
        self.pinch_start = 0
        self.is_dragging = False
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
        def _update():
            self.label.config(text=text)
            if show:
                x, y = pyautogui.position()
                self.root.geometry(f"+{x+30}+{y+30}")
                self.root.deiconify()
            else: self.root.withdraw()
        self.root.after(0, _update)

    def analyze_context(self, x, y):
        # AI Logic
        self.update_hud("👁️ Scanning...")
        time.sleep(1) # Placeholder
        self.update_hud("", show=False)

    def run_engine(self):
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8, min_tracking_confidence=0.8)
        monitors = get_monitors()[0]
        w_scr, h_scr = monitors.width, monitors.height
        
        cap = cv2.VideoCapture(0)
        cap.set(3, 640); cap.set(4, 480)
        pyautogui.FAILSAFE = False
        
        print("🚀 Engine V21 (Stable Scroll Fix)")
        
        frame_margin = 120

        while self.running and cap.isOpened():
            success, image = cap.read()
            if not success: break
            
            image = cv2.flip(image, 1)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            h, w, _ = image.shape
            cv2.rectangle(image, (frame_margin, frame_margin), (w-frame_margin, h-frame_margin), (255, 0, 255), 1)
            
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0].landmark
                thumb = lm[4]; index = lm[8]; middle = lm[12]; ring = lm[16]; pinky = lm[20]
                
                # --- 1. COORDINATE MAPPING (Absolute) ---
                # Raw 0-1 coords
                raw_x = np.interp(index.x * w, (frame_margin, w-frame_margin), (0, 1))
                raw_y = np.interp(index.y * h, (frame_margin, h-frame_margin), (0, 1))
                
                # --- 2. GESTURE CHECK ---
                # Scroll Gesture: Index+Mid+Ring UP
                is_scrolling_gesture = (index.y < lm[6].y and middle.y < lm[10].y and ring.y < lm[14].y)
                
                if is_scrolling_gesture:
                    # --- SCROLL MODE ---
                    cv2.putText(image, "SCROLL MODE", (w-200, 50), 1, 2, (255, 255, 0), 2)
                    
                    # Calculate Delta
                    dx = middle.x - self.prev_scroll_x
                    dy = middle.y - self.prev_scroll_y
                    
                    # Dynamic Speed
                    speed_mult = 1.0 + (abs(dy) * 50) 
                    
                    if abs(dy) > SCROLL_THRESH:
                        scroll_val = int(dy * -1000 * speed_mult * SCROLL_POWER)
                        pyautogui.scroll(scroll_val)
                    
                    if abs(dx) > SCROLL_THRESH:
                        scroll_val = int(dx * 400 * speed_mult)
                        pyautogui.hscroll(scroll_val)

                    # While scrolling, we DO NOT update self.curr_x/y
                    # This keeps the cursor visually frozen
                else:
                    # --- MOVE MODE ---
                    # Calculate Screen Target (Direct Map)
                    target_x = raw_x * w_scr
                    target_y = raw_y * h_scr
                    
                    # Dynamic Smoothing
                    hand_speed = np.hypot(raw_x - self.prev_idx_x, raw_y - self.prev_idx_y)
                    smooth = 0.05 + (hand_speed * ACCEL_FACTOR)
                    smooth = min(0.8, smooth)
                    
                    self.curr_x += (target_x - self.curr_x) * smooth
                    self.curr_y += (target_y - self.curr_y) * smooth
                    
                    try: pyautogui.moveTo(int(self.curr_x), int(self.curr_y), _pause=False)
                    except: pass

                # Update History
                self.prev_idx_x, self.prev_idx_y = raw_x, raw_y
                self.prev_scroll_x, self.prev_scroll_y = middle.x, middle.y

                # --- 3. CLICK GESTURES ---
                dist_idx = np.hypot(index.x - thumb.x, index.y - thumb.y)
                dist_mid = np.hypot(middle.x - thumb.x, middle.y - thumb.y)
                is_index_open = dist_idx > 0.1

                if dist_idx < CLICK_THRESH and not is_scrolling_gesture:
                    if self.pinch_start == 0: self.pinch_start = time.time()
                    if (time.time() - self.pinch_start > 0.4) and not self.is_dragging:
                        pyautogui.mouseDown()
                        self.is_dragging = True
                        cv2.putText(image, "DRAG", (50,50), 1, 2, (0,255,0), 2)
                else:
                    if self.pinch_start > 0:
                        if self.is_dragging: pyautogui.mouseUp(); self.is_dragging = False
                        elif (time.time() - self.pinch_start < 0.4): pyautogui.click()
                        self.pinch_start = 0

                    elif (dist_mid < CLICK_THRESH) and is_index_open and not is_scrolling_gesture:
                         if (time.time() - self.last_r_click > 0.5):
                             pyautogui.rightClick()
                             self.last_r_click = time.time()
                             cv2.putText(image, "R-CLICK", (50,100), 1, 2, (0,0,255), 2)

                # --- 4. AI TRIGGER ---
                is_L_shape = (index.y < lm[6].y) and (thumb.y < lm[2].y) and (middle.y > lm[10].y)
                if is_L_shape and (time.time() - self.last_ai > 3.0):
                     threading.Thread(target=self.analyze_context, args=(0,0)).start()
                     self.last_ai = time.time()

                mp.solutions.drawing_utils.draw_landmarks(image, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

            cv2.imshow('Hand Pilot V21', image)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'): self.quit()

    def quit(self):
        self.running = False
        self.root.quit()

if __name__ == "__main__":
    GazePilotApp()