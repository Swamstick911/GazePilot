import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from screeninfo import get_monitors
import time
import threading
import json
import os
import sys

# --- HAND ENGINE (V22) ---

class HandEngine:
    def __init__(self, config_path="gazepilot_config_v2.json"):
        self.config_path = config_path
        self.config = self.load_config()
        self.settings = self.config.get("hand_settings", {})
        
        # Load Settings
        self.smoothness = self.settings.get("smoothness", 0.5)
        self.scroll_speed = self.settings.get("scroll_speed", 2.5)
        self.click_thresh = self.settings.get("click_threshold", 0.045)
        self.show_skeleton = self.settings.get("show_skeleton", True)
        
        # Hardcoded Constants (Internal Physics)
        self.CLICK_RELEASE_THRESH = self.click_thresh + 0.01
        self.SCROLL_THRESH = 0.03
        self.PINCH_TIME_THRESH = 0.3
        self.FRAME_MARGIN = 120
        
        # State
        self.running = True
        self.curr_x, self.curr_y = pyautogui.position()
        self.prev_idx_x, self.prev_idx_y = 0, 0
        self.prev_scroll_x, self.prev_scroll_y = 0, 0
        
        self.pinch_start = 0
        self.is_dragging = False
        self.is_clicking = False
        self.last_r_click = 0

    def load_config(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f: return json.load(f)
        return {}

    def _map_coordinates(self, x_norm, y_norm, frame_w, frame_h, screen_w, screen_h):
        raw_x = np.interp(x_norm * frame_w, (self.FRAME_MARGIN, frame_w - self.FRAME_MARGIN), (0, 1))
        # Camera Y is top-0, Screen Y is top-0.
        raw_y = np.interp(y_norm * frame_h, (self.FRAME_MARGIN, frame_h - self.FRAME_MARGIN), (0, 1))
        
        target_x = raw_x * screen_w
        target_y = raw_y * screen_h
        return target_x, target_y, raw_x, raw_y

    def _apply_smoothing(self, target_x, target_y, raw_x, raw_y):
        hand_speed = np.hypot(raw_x - self.prev_idx_x, raw_y - self.prev_idx_y)
        
        # Adaptive smoothing based on speed + config preference
        # Base smooth: 0.05 + speed * 1.5. 
        # Config smoothness multiplier: 0.5 -> half responsiveness? 
        # Let's say config 1.0 = Default. 0.5 = More lag/smooth.
        
        dynamic_smooth = 0.05 + (hand_speed * 1.5)
        dynamic_smooth = min(0.9, dynamic_smooth)
        
        # Apply user pref
        final_smooth = dynamic_smooth * (1.0 if self.smoothness > 0.8 else self.smoothness * 2) 
        # Logic tweak: smoothness 0.1 (slow) to 1.0 (fast).
        
        self.curr_x += (target_x - self.curr_x) * final_smooth
        self.curr_y += (target_y - self.curr_y) * final_smooth
        
        self.prev_idx_x, self.prev_idx_y = raw_x, raw_y
        return int(self.curr_x), int(self.curr_y)

    def _is_fist_scroll_gesture(self, landmarks):
        index_tip = landmarks[8]; index_pip = landmarks[6]
        middle_tip = landmarks[12]; middle_pip = landmarks[10]
        ring_tip = landmarks[16]; ring_pip = landmarks[14]
        # Tips below PIP = Curled
        return (index_tip.y > index_pip.y and 
                middle_tip.y > middle_pip.y and 
                ring_tip.y > ring_pip.y)

    def run(self):
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(max_num_hands=1, 
                               min_detection_confidence=0.8, 
                               min_tracking_confidence=0.8)
        mp_drawing = mp.solutions.drawing_utils
        
        # Styles
        style_pt = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=3, circle_radius=3)
        style_conn = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=1)

        # Monitor
        try:
            monitor = get_monitors()[0]
            w_scr, h_scr = monitor.width, monitor.height
        except: 
            w_scr, h_scr = 1920, 1080

        cap = cv2.VideoCapture(self.config.get("common", {}).get("camera_index", 0))
        cap.set(3, 640); cap.set(4, 480)
        pyautogui.FAILSAFE = False
        
        print(f"✋ Hand Engine Started. Screen: {w_scr}x{h_scr}")
        
        while self.running and cap.isOpened():
            success, image = cap.read()
            if not success: break
            
            image = cv2.flip(image, 1)
            h, w, _ = image.shape
            display_image = image.copy() if not self.show_skeleton else np.zeros(image.shape, dtype=np.uint8)
            
            # Draw Box
            cv2.rectangle(display_image, (self.FRAME_MARGIN, self.FRAME_MARGIN), 
                          (w-self.FRAME_MARGIN, h-self.FRAME_MARGIN), (255, 0, 255), 1)

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            
            if res.multi_hand_landmarks:
                lm_list = res.multi_hand_landmarks[0].landmark
                thumb = lm_list[4]; index = lm_list[8]; middle = lm_list[12]; wrist = lm_list[0]
                
                # Coords
                target_x, target_y, raw_x, raw_y = self._map_coordinates(
                    index.x, index.y, w, h, w_scr, h_scr
                )
                
                # Gestures
                dist_idx = np.hypot(index.x - thumb.x, index.y - thumb.y)
                is_pinching = (dist_idx < self.click_thresh) if not self.is_clicking else (dist_idx < self.CLICK_RELEASE_THRESH)
                is_scroll = self._is_fist_scroll_gesture(lm_list)
                
                # --- LOGIC ---
                if is_pinching:
                    self.is_clicking = True
                    if self.pinch_start == 0: self.pinch_start = time.time()
                    
                    if (time.time() - self.pinch_start > self.PINCH_TIME_THRESH) and not self.is_dragging:
                        pyautogui.mouseDown()
                        self.is_dragging = True
                    
                    if self.is_dragging:
                        mx, my = self._apply_smoothing(target_x, target_y, raw_x, raw_y)
                        try: pyautogui.moveTo(mx, my, _pause=False) 
                        except: pass
                        cv2.putText(display_image, "DRAG", (50,50), 1, 2, (0,255,0), 2)
                    else:
                        # Freeze
                        cv2.circle(display_image, (int(index.x*w), int(index.y*h)), 10, (0,255,0), -1)
                        
                elif self.is_clicking and not is_pinching:
                    self.is_clicking = False
                    if self.is_dragging:
                        pyautogui.mouseUp()
                        self.is_dragging = False
                    elif (time.time() - self.pinch_start < self.PINCH_TIME_THRESH):
                        pyautogui.click()
                    self.pinch_start = 0
                    
                elif is_scroll:
                    cv2.putText(display_image, "SCROLL", (w-200, 50), 1, 2, (255,255,0), 2)
                    dy = wrist.y - self.prev_scroll_y
                    speed = (abs(dy) * 50 * self.scroll_speed) + 1.0
                    
                    if abs(dy) > self.SCROLL_THRESH:
                         pyautogui.scroll(int(dy * -1000 * speed))
                    self.prev_scroll_x, self.prev_scroll_y = wrist.x, wrist.y
                    
                else:
                    mx, my = self._apply_smoothing(target_x, target_y, raw_x, raw_y)
                    try: pyautogui.moveTo(mx, my, _pause=False)
                    except: pass
                    self.prev_scroll_x, self.prev_scroll_y = wrist.x, wrist.y

                mp_drawing.draw_landmarks(display_image, res.multi_hand_landmarks[0], 
                                          mp_hands.HAND_CONNECTIONS, style_pt, style_conn)
            
            else:
                 # Hand lost
                 if self.is_dragging: pyautogui.mouseUp(); self.is_dragging = False
                 self.is_clicking = False; self.pinch_start = 0

            cv2.imshow('Hand Engine', display_image)
            if cv2.waitKey(1) & 0xFF == 27: break # ESC
            
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    engine = HandEngine()
    engine.run()
