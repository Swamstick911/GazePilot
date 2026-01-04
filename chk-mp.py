import sys
import os

print(f"🐍 Python Version: {sys.version}")
print(f"📂 Current Directory: {os.getcwd()}")

try:
    import mediapipe
    print(f"✅ MediaPipe Imported from: {mediapipe.__file__}")
    
    if hasattr(mediapipe, 'solutions'):
        print("✅ mediapipe.solutions EXISTS! It should work.")
    else:
        print("❌ mediapipe.solutions matches NOTHING.")
        print("   -> Listing dir(mediapipe):", dir(mediapipe))
        
except ImportError as e:
    print(f"❌ Import Error: {e}")
