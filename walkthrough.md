# Walkthrough - AI Retail Kiosk

We have successfully built the complete environment setup script and production-ready Python application for the interactive **AI Retail Kiosk** running on your Raspberry Pi 4B.

---

## 1. Files Added to Workspace

### 1.1 [setup.sh](file:///d:/StoreAI_Query/setup.sh)
A robust setup script tailored for clean installations on Raspberry Pi OS 64-bit. It performs the following steps:
- System updates and installation of system development libraries (OpenCV system packages, PortAudio, ALSA headers, and libvlc).
- Initialization of a virtual environment (`python3 -m venv venv`) to avoid polluting the system-wide packages.
- Pip upgrades and installations of Python packages: `google-genai` (official SDK), `pyaudio` (audio capture/playback), `numpy` (calculations), `opencv-python` (media and GUI rendering), and `python-dotenv` (environment variables loading).

### 1.2 [app.py](file:///d:/StoreAI_Query/app.py)
A clean, optimized, asynchronous, and multi-threaded Python app configured with a retail assistant system instruction.
Key elements of the script:
- **Video Pre-buffering**: Reads all frames of the looping videos into RAM lists. If files are missing, it generates high-quality pulsing fallback circles so you can run the app immediately.
- **Three-Thread Architecture**:
  - **Main Thread**: Runs the OpenCV GUI window displaying frames at 30 FPS.
  - **Audio Output Thread**: Dedicated to feeding PCM bytes to the speaker device. It calculates real-time RMS (energy level) of playing audio chunks, updates the global avatar speaking state, and supports soft EMA smoothing.
  - **Async Thread**: Runs the event loop executing concurrent subtasks for streaming mic audio (running PyAudio read in a thread-pool via `asyncio.to_thread` to prevent thread blocks), streaming webcam JPEG frames (~1 FPS), and listening to Gemini WebSocket responses.
- **User Interruption (Barge-in)**: Instantly clears playback queues and halts the speaker output if a user speaks and Gemini sends an interruption packet.
- **Configurable CLI Parameters**: Supports tuning thresholds, camera index, FPS, and custom audio input/output devices directly from the command line.

---

## 2. Setup and Execution Steps on your Raspberry Pi 4B

Follow these steps to deploy and run the kiosk:

### Step 1: Run the Environment Setup
Make the setup script executable and run it:
```bash
chmod +x setup.sh
./setup.sh
```

### Step 2: Set your Gemini API Key
Create a `.env` file in the same directory (`d:/StoreAI_Query/`) or set it directly in your shell:
```bash
export GEMINI_API_KEY="your-actual-api-key-here"
```
Or create a `.env` file containing:
```env
GEMINI_API_KEY=your-actual-api-key-here
```

### Step 3: Add Video Loops (Optional but recommended)
Place your three looping avatar video files in the project folder named exactly:
- `idle.mp4`
- `low_pitch.mp4`
- `high_pitch.mp4`

*(If you don't add them, the application generates a premium-looking pulsing geometric mouth placeholder so you can test the logic immediately.)*

### Step 4: Run the Kiosk
Activate the virtual environment and execute `app.py`:
```bash
source venv/bin/activate
python app.py
```

---

## 3. Advanced Customization and Tuning (CLI Arguments)

You can run the kiosk with specific arguments to optimize it for your environment:

| Argument | Description | Default | Example |
| :--- | :--- | :--- | :--- |
| `--idle-thresh` | RMS amplitude threshold below which avatar is in idle state | `500.0` | `python app.py --idle-thresh 400` |
| `--high-thresh` | RMS amplitude threshold above which avatar goes to high pitch | `3000.0` | `python app.py --high-thresh 2500` |
| `--camera` | Webcam index (change if default is not your external USB camera) | `0` | `python app.py --camera 1` |
| `--audio-in` | Custom input microphone device index | Default | `python app.py --audio-in 2` |
| `--audio-out` | Custom output speaker device index | Default | `python app.py --audio-out 1` |
| `--fps` | Target GUI frame rate | `30` | `python app.py --fps 30` |

---

## 4. Verification Checklist

1. **Synthetic Animation Test**: Run the app without placing any videos. Verify that the window displays a clean blue circle.
2. **Audio Streaming & Playback**: Speak into the USB webcam microphone. Gemini should respond, and you should hear it on your HDMI monitor or audio jack. The visual circle should morph and change colors in real-time synchrony with the speaker energy.
3. **Barge-in Interaction**: Interrupt Gemini by speaking over its response. Verify that the output stops immediately and the avatar reverts to blue/idle before responding to your new prompt.

---

## 5. Windows Execution Guide (`windows_kiosk/`)

If you want to run this application on a Windows PC instead of the Raspberry Pi:

### Step 1: Open Terminal (cmd or PowerShell)
Navigate to the `windows_kiosk` directory:
```cmd
cd windows_kiosk
```

### Step 2: Install Dependencies
Run the batch setup script:
```cmd
setup.bat
```
This automatically initializes the virtual environment and installs the required libraries.

### Step 3: Run the Application
Set your API key and launch the application:
```cmd
call venv\Scripts\activate
set GEMINI_API_KEY=your-actual-api-key-here
python app.py
```
*(Optionally copy your `idle.mp4`, `low_pitch.mp4`, and `high_pitch.mp4` video files into the `windows_kiosk` folder to load your custom avatar loops.)*

