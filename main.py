import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import threading
import base64
import time
import os
import json
from screeninfo import get_monitors
from collections import deque
from openai import OpenAI

# --- CONFIGURATION ---
OPENAI_API_KEY = "YOUR_API_KEY_HERE"
DWELL_TIME_THRESHOLD = 1.0
EYE_AR_THRESH = 0.25
SMOOTHING_FACTOR = 5

client = OpenAI(api_key=OPENAI_API_KEY)
pyautogui.FAILSAFE = False

# --- 1. SMART MONITOR MAPPING ---
def get_monitor_layout():
    """
    Returns a dictionary of monitors with their relative positions.
    Output: [{'id': 0, 'x': 0, 'y': 0, 'width': 1920, 'height': 1080, 'name': 'Center'}, ...]
    """
    monitors = get_monitors()
    layout = []
    for i, m in enumerate(monitors):
        layout.append({
            'id': i,
            'x': m.x,
            'y': m.y,
            'width': m.width,
            'height': m.height,
            'center_x': m.x + m.width // 2,
            'center_y': m.y + m.height // 2
        })
    return layout

monitors = get_monitor_layout()

# --- 2. CALIBRATION (Run once at start) ---
calibration_data = {
    "yaw_center": 0.0, "pitch_center": 0.0,  # Neutral head position
    "yaw_range": 0.5, "pitch_range": 0.3     # Sensitivity
}

def calibrate_system(cap, face_mesh):
    """
    Simple 5-second calibration to set neutral head position.
    """
    print("\n--- 🟢 CALIBRATION MODE ---")
    print("Please look at the CENTER of your MAIN monitor and stay still.")
    for i in range(5, 0, -1):
        print(f"Calibrating in {i}...")
        time.sleep(1)
    
    # Capture 10 frames to get average neutral pose
    yaw_samples = []
    pitch_samples = []
    
    for _ in range(20):
        success, image = cap.read()
        if not success: continue
        image = cv2.flip(image, 1)
        results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            y, p = get_head_pose(landmarks)
            yaw_samples.append(y)
            pitch_samples.append(p)
        time.sleep(0.05)
        
    if yaw_samples:
        calibration_data["yaw_center"] = np.mean(yaw_samples)
        calibration_data["pitch_center"] = np.mean(pitch_samples)
        print(f"✅ Calibration Done! Neutral Yaw: {calibration_data['yaw_center']:.2f}")
    else:
        print("❌ Calibration Failed. Using defaults.")

# --- 3. TRACKING LOGIC ---

def get_head_pose(landmarks):
    """
    Returns (Yaw, Pitch) where:
    Yaw: -1.0 (Left) to 1.0 (Right)
    Pitch: -1.0 (Down) to 1.0 (Up) -> Note: Up is usually negative in screen coords, handled later
    """
    # Yaw (Left/Right)
    nose = landmarks[1]
    left_ear = landmarks[234]
    right_ear = landmarks[454]
    ear_mid_x = (left_ear.x + right_ear.x) / 2
    yaw = (nose.x - ear_mid_x) * 10
    
    # Pitch (Up/Down) - Nose height relative to eye height
    eyes_mid_y = (landmarks[159].y + landmarks[386].y) / 2
    pitch = (nose.y - eyes_mid_y) * 10
    
    return yaw, pitch

def determine_active_monitor(head_yaw, head_pitch):
    """
    Maps head angle to the correct monitor based on physical layout.
    """
    # Normalize head pose relative to calibration
    rel_yaw = head_yaw - calibration_data["yaw_center"]
    rel_pitch = head_pitch - calibration_data["pitch_center"]
    
    # We map "Head Angle" -> "Virtual Desktop Coordinates"
    # Sensitivity multipliers (adjust these to feel right)
    SENSITIVITY_X = 3000  
    SENSITIVITY_Y = 2000
    
    # Predict where you are looking on the "Virtual Canvas"
    # Assuming Center Monitor is at (0,0) relative to head
    # We add this offset to the MAIN monitor's center
    
    main_monitor = monitors[0] # Assume 0 is main for now, or find the one at (0,0)
    for m in monitors:
        if m['x'] == 0 and m['y'] == 0: main_monitor = m
            
    target_virtual_x = main_monitor['center_x'] + (rel_yaw * SENSITIVITY_X)
    target_virtual_y = main_monitor['center_y'] + (rel_pitch * SENSITIVITY_Y)
    
    # Find which monitor contains this virtual point
    best_monitor = main_monitor
    min_dist = float('inf')
    
    for m in monitors:
        # Check if point is inside monitor bounds
        if (m['x'] <= target_virtual_x <= m['x'] + m['width'] and 
            m['y'] <= target_virtual_y <= m['y'] + m['height']):
            return m
        
        # Fallback: Find closest monitor center (if we looked slightly off-screen)
        dist = np.hypot(target_virtual_x - m['center_x'], target_virtual_y - m['center_y'])
        if dist < min_dist:
            min_dist = dist
            best_monitor = m
            
    return best_monitor

# --- MAIN SYSTEM ---
cap = cv2.VideoCapture(0)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, min_detection_confidence=0.7)
cursor_history = deque(maxlen=SMOOTHING_FACTOR)

# RUN CALIBRATION
calibrate_system(cap, face_mesh)

while cap.isOpened():
    success, image = cap.read()
    if not success: break
    
    image = cv2.flip(image, 1)
    results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    frame_h, frame_w, _ = image.shape
    
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        
        # 1. Get Head Pose
        yaw, pitch = get_head_pose(landmarks)
        
        # 2. Pick Monitor (Intelligent Layout Mapping)
        active_monitor = determine_active_monitor(yaw, pitch)
        
        # 3. Calculate Eye Gaze (Relative to that monitor)
        # [Reuse your iris logic here]
        # For demo, let's just use head pose to drive cursor (easier to test without precise iris calib)
        
        # Map Iris/Head directly to the active monitor's dimensions
        # Normalize -0.5 to 0.5 range to 0 to 1
        rel_yaw = (yaw - calibration_data["yaw_center"]) / calibration_data["yaw_range"] # -1 to 1
        rel_pitch = (pitch - calibration_data["pitch_center"]) / calibration_data["pitch_range"]
        
        # Clamp
        norm_x = max(0, min(1, 0.5 + (rel_yaw * 0.5)))
        norm_y = max(0, min(1, 0.5 + (rel_pitch * 0.5)))
        
        target_x = active_monitor['x'] + (norm_x * active_monitor['width'])
        target_y = active_monitor['y'] + (norm_y * active_monitor['height'])
        
        # Smooth & Move
        cursor_history.append((target_x, target_y))
        smooth_x = int(np.mean([p[0] for p in cursor_history]))
        smooth_y = int(np.mean([p[1] for p in cursor_history]))
        
        try:
            pyautogui.moveTo(smooth_x, smooth_y)
        except: pass
        
        # Debug Text
        cv2.putText(image, f"Monitor: {active_monitor['id']}", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow('GazePilot V2', image)
    if cv2.waitKey(5) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()