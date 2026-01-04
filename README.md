# GazePilot (Air Cursor) 🚧

> [!NOTE]
> **Status: Work in Progress**
> This project is currently under active development. Features may be incomplete or subject to change.

**GazePilot** is an AI-powered accessibility tool that allows you to control your mouse cursor using head movements and hand gestures. It leverages computer vision (MediaPipe) to track your face and hands, providing a hands-free or hybrid input method for your computer.

## Features

-   **Head Tracking Cursor**: Move the mouse pointer by naturally rotating your head (Yaw/Pitch).
-   **Multi-Monitor Support**: Intelligent mapping allows cursor movement across multiple screens.
-   **Hand Gestures**:
    -   **Click**: Pinch Thumb & Index finger.
    -   **Right Click**: Pinch Thumb & Middle finger (Index open).
    -   **Scroll**: Raise Index, Middle, and Ring fingers (Palm facing camera).
    -   **Drag**: Hold Pinch (Thumb & Index).
-   **Calibration Wizard**: Guided setup to align head tracking with your monitor setup.
-   **Voice Integration**: (Experimental) Foundations for voice commands.

## Installation

### Prerequisites

-   Python 3.8+
-   Webcam

### Setup

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/gazepilot.git
    cd gazepilot
    ```

2.  Create and activate a virtual environment (recommended):
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    # source venv/bin/activate
    ```

3.  Install dependencies:
    ```bash
    pip install opencv-python mediapipe pyautogui customtkinter screeninfo openai pyttsx3 SpeechRecognition keyboard numpy pillow
    ```

## Configuration

> [!IMPORTANT]
> **API Key Setup**: The `engine.py` script uses OpenAI's API for some context features.
> -   Open `engine.py`
> -   Locate `OPENAI_API_KEY` (around line 16)
> -   Replace the placeholder with your actual OpenAI API Key if you intend to use the AI features.
> -   *Note: Never commit your actual API key to GitHub.*

## Usage

1.  **Launch the Control Center**:
    ```bash
    python ui-launcher.py
    ```

2.  **Calibrate**:
    -   Click **"🎯 Calibrate Monitors"**.
    -   Follow the on-screen instructions to map your neutral head position.

3.  **Start Tracking**:
    -   Click **"▶ Start AI Control"** (Currently, the UI launcher prepares the config; run `python engine.py` directly if the button doesn't spawn the process in your environment, or ensure the thread logic in `ui-launcher.py` is active).
    -   *Note: The current `ui-launcher.py` prints "Starting AI Backend..." - you may need to run `engine.py` in a separate terminal for the actual tracking loop if not integrated.*

## Controls

| Action | Gesture / Movement |
| :--- | :--- |
| **Move Cursor** | Rotate Head (Left/Right/Up/Down) |
| **Left Click** | Quick Pinch (Thumb + Index) |
| **Drag** | Hold Pinch (Thumb + Index) > 0.4s |
| **Right Click** | Quick Pinch (Thumb + Middle) |
| **Scroll** | Raise Index, Middle, Ring fingers |

## Technologies

-   **OpenCV** & **MediaPipe**: Real-time computer vision tracking.
-   **PyAutoGUI**: System level mouse control.
-   **CustomTkinter**: Modern UI for the launcher.
