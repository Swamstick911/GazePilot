import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from screeninfo import get_monitors
import threading
import json
import os
import time
from collections import deque

class HeadEngine:
    def __init__(self, config_path="gazepilot_config_v2.json"):
        self.config_path = config_path
        self.config = self.load_config()
        self.settings = self.config.get("head_settings", {})
        
        # Mapping Settings
        self.safe_box_ratio = self.settings.get("safe_box_ratio", 0.75)
        self.deadzone = self.settings.get("deadzone", 2.0)
        
        # Gesture Settings
        self.blink_thresh = self.settings.get("blink_time_threshold", 0.3)
        self.brow_thresh = self.settings.get("eyebrow_threshold", 0.06)
        
        # State
        self.running = True
        self.cursor_history = deque(maxlen=7) 
        self.prev_x, self.prev_y = 0, 0
        
        self.l_wink_start = 0
        self.r_wink_start = 0
        self.brow_start = 0
        
        self.is_l_winking = False
        self.is_r_winking = False
        self.is_zooming = False

    def load_config(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f: return json.load(f)
        return {}

    def get_face_center(self, landmarks):
        return landmarks[1].x, landmarks[1].y

    def calculate_eye_ratio(self, landmarks, is_right):
        if is_right: top, bottom = landmarks[386], landmarks[374]
        else: top, bottom = landmarks[159], landmarks[145]
        return abs(top.y - bottom.y) * 100

    def calculate_brow_ratio(self, landmarks):
        # Avg distance between brow and eye
        # Left
        l_brow = landmarks[66] 
        l_eye = landmarks[159]
        l_dist = abs(l_brow.y - l_eye.y)
        
        # Right
        r_brow = landmarks[296]
        r_eye = landmarks[386]
        r_dist = abs(r_brow.y - r_eye.y)
        
        return (l_dist + r_dist) / 2.0

    def run(self):
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, min_detection_confidence=0.7)
        
        try:
            monitor = get_monitors()[0]
            w_scr, h_scr, mx, my = monitor.width, monitor.height, monitor.x, monitor.y
        except: w_scr, h_scr, mx, my = 1920, 1080, 0, 0

        cap = cv2.VideoCapture(self.config.get("common", {}).get("camera_index", 0))
        pyautogui.FAILSAFE = False
        
        print(f"😐 Head Engine V2.3 (Winks + Brows)")

        while self.running and cap.isOpened():
            success, image = cap.read()
            if not success: break
            
            image = cv2.flip(image, 1)
            h, w, _ = image.shape
            
            # Draw Safe Box
            box_w, box_h = int(w * self.safe_box_ratio), int(h * self.safe_box_ratio)
            box_x, box_y = (w - box_w)//2, (h - box_h)//2
            cv2.rectangle(image, (box_x, box_y), (box_x+box_w, box_y+box_h), (0, 255, 0), 2)
            
            results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark
                nose_x, nose_y_norm = self.get_face_center(lm)
                
                # --- 1. MAPPING ---
                nose_px, nose_py = nose_x * w, nose_y_norm * h
                rel_x = max(0.0, min(1.0, (nose_px - box_x) / box_w))
                rel_y = max(0.0, min(1.0, (nose_py - box_y) / box_h))
                
                target_x = mx + (rel_x * w_scr)
                target_y = my + (rel_y * h_scr)
                
                # Deadzone & Smooth
                dist = np.hypot(target_x - self.prev_x, target_y - self.prev_y)
                if dist < self.deadzone: target_x, target_y = self.prev_x, self.prev_y
                
                self.cursor_history.append((target_x, target_y))
                avg_x = int(np.mean([p[0] for p in self.cursor_history]))
                avg_y = int(np.mean([p[1] for p in self.cursor_history]))
                
                pyautogui.moveTo(avg_x, avg_y, _pause=False)
                self.prev_x, self.prev_y = target_x, target_y

                # --- 2. GESTURES ---
                
                # Eye States (EAR)
                # Usually: Open > 1.0, Closed < 0.6.
                # Threshold ~0.8? Using relative check.
                l_open = self.calculate_eye_ratio(lm, False)
                r_open = self.calculate_eye_ratio(lm, True)
                
                # A. LEFT WINK -> LEFT CLICK
                # Left closed, Right open
                if l_open < 1.0 and r_open > 1.2:
                    if self.l_wink_start == 0: self.l_wink_start = time.time()
                    if (time.time() - self.l_wink_start > self.blink_thresh) and not self.is_l_winking:
                        pyautogui.click()
                        self.is_l_winking = True
                        print("Left Click")
                else:
                    self.l_wink_start = 0
                    self.is_l_winking = False
                
                # B. RIGHT WINK -> RIGHT CLICK
                # Right closed, Left open
                if r_open < 1.0 and l_open > 1.2:
                    if self.r_wink_start == 0: self.r_wink_start = time.time()
                    if (time.time() - self.r_wink_start > self.blink_thresh) and not self.is_r_winking:
                        pyautogui.rightClick()
                        self.is_r_winking = True
                        print("Right Click")
                else:
                    self.r_wink_start = 0
                    self.is_r_winking = False

                # C. BROWS -> ZOOM
                brow_ratio = self.calculate_brow_ratio(lm)
                # Normal ~0.05. Raised > 0.07. Squint < 0.03.
                
                if brow_ratio > (self.brow_thresh * 1.3): # Raised
                    if self.brow_start == 0: self.brow_start = time.time()
                    if (time.time() - self.brow_start > 0.2): # Debounce
                        pyautogui.hotkey('ctrl', '+')
                        cv2.putText(image, "ZOOM IN", (20, 100), 1, 2, (255,0,255), 2)
                        self.brow_start = time.time() + 0.3 # Cooldown
                
                elif brow_ratio < (self.brow_thresh * 0.7): # Squint
                    if self.brow_start == 0: self.brow_start = time.time()
                    if (time.time() - self.brow_start > 0.2):
                         pyautogui.hotkey('ctrl', '-')
                         cv2.putText(image, "ZOOM OUT", (20, 150), 1, 2, (255,0,255), 2)
                         self.brow_start = time.time() + 0.3
                else:
                    self.brow_start = 0

                # Visuals
                cv2.circle(image, (int(nose_px), int(nose_py)), 5, (0, 0, 255), -1)
                
            cv2.imshow('Head Engine V2.3', image)
            if cv2.waitKey(1) & 0xFF == 27: break
            
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    engine = HeadEngine()
    engine.run()
