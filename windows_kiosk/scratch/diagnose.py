import os
import sys
import socket
import numpy as np

print("=== AI Retail Kiosk Diagnostics ===")

# 1. Check Python and environment
print(f"Python version: {sys.version}")
print(f"Current working dir: {os.getcwd()}")

# 2. Check env variables and .env
gemini_key = os.environ.get("GEMINI_API_KEY")
if not gemini_key:
    # Try loading from .env
    try:
        from dotenv import load_dotenv
        # search in root and current folder
        load_dotenv()
        load_dotenv("../.env")
        gemini_key = os.environ.get("GEMINI_API_KEY")
    except Exception as e:
        print(f"Error loading dotenv: {e}")

if gemini_key:
    masked_key = gemini_key[:6] + "..." + gemini_key[-4:] if len(gemini_key) > 10 else "too short"
    print(f"GEMINI_API_KEY: Found ({masked_key})")
else:
    print("GEMINI_API_KEY: NOT FOUND (This will prevent the Kiosk from connecting!)")

# 3. Test Internet & DNS Resolution
print("\n--- Testing Network/Internet Connection ---")
hosts_to_test = ["google.com", "generativelanguage.googleapis.com"]
for host in hosts_to_test:
    try:
        ip = socket.gethostbyname(host)
        print(f"DNS Resolution for {host}: Success -> {ip}")
    except Exception as e:
        print(f"DNS Resolution for {host}: FAILED -> {e}")

try:
    # Try connecting to Gemini API endpoint
    s = socket.create_connection(("generativelanguage.googleapis.com", 443), timeout=5)
    s.close()
    print("TCP Connection to generativelanguage.googleapis.com:443: SUCCESS")
except Exception as e:
    print(f"TCP Connection to generativelanguage.googleapis.com:443: FAILED -> {e}")

# 4. Test OpenCV Webcam
print("\n--- Testing Camera/Webcam Hardware ---")
try:
    import cv2
    print(f"OpenCV Version: {cv2.__version__}")
    
    # Try opening camera 0, 1, 2
    for cam_idx in range(3):
        cap = cv2.VideoCapture(cam_idx)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w, c = frame.shape
                print(f"Camera index {cam_idx}: SUCCESS (Resolution {w}x{h})")
            else:
                print(f"Camera index {cam_idx}: Opened, but failed to read frame")
            cap.release()
        else:
            print(f"Camera index {cam_idx}: FAILED to open")
except Exception as e:
    print(f"OpenCV test error: {e}")

# 5. Test SoundDevice Audio
print("\n--- Testing Audio Hardware (sounddevice) ---")
try:
    import sounddevice as sd
    print(f"SoundDevice Version: {sd.__version__}")
    
    devices = sd.query_devices()
    print(f"Available audio devices ({len(devices)} total):")
    for i, dev in enumerate(devices):
        in_ch = dev.get('max_input_channels', 0)
        out_ch = dev.get('max_output_channels', 0)
        default_sr = dev.get('default_samplerate', 0)
        print(f"  Device [{i}]: {dev['name']}")
        print(f"    Max Input Channels: {in_ch}, Max Output Channels: {out_ch}, Default SampleRate: {default_sr}")
    
    default_input = sd.default.device[0]
    default_output = sd.default.device[1]
    print(f"Default Input Device: {default_input} ({devices[default_input]['name'] if default_input >= 0 else 'None'})")
    print(f"Default Output Device: {default_output} ({devices[default_output]['name'] if default_output >= 0 else 'None'})")
    
    # Test microphone initialization
    try:
        print("Testing default microphone at 16000Hz, 1 channel, int16...")
        test_in_stream = sd.RawInputStream(
            samplerate=16000,
            channels=1,
            dtype='int16',
            blocksize=1024
        )
        test_in_stream.start()
        test_in_stream.stop()
        test_in_stream.close()
        print("Microphone test: SUCCESS")
    except Exception as e:
        print(f"Microphone test: FAILED -> {e}")
        
    # Test speaker initialization
    try:
        print("Testing default speaker at 24000Hz, 1 channel, int16...")
        test_out_stream = sd.RawOutputStream(
            samplerate=24000,
            channels=1,
            dtype='int16'
        )
        test_out_stream.start()
        test_out_stream.stop()
        test_out_stream.close()
        print("Speaker test: SUCCESS")
    except Exception as e:
        print(f"Speaker test: FAILED -> {e}")
        
except Exception as e:
    print(f"SoundDevice error: {e}")

# 6. Test Gemini Live SDK
print("\n--- Testing Gemini Live SDK Connection ---")
try:
    from google import genai
    from google.genai import types
    print("google-genai SDK imported successfully.")
    
    if not gemini_key:
        print("Skipping WebSocket connect test because API Key is missing.")
    else:
        import asyncio
        async def test_connect():
            client = genai.Client(
                api_key=gemini_key,
                http_options=types.HttpOptions(api_version='v1alpha')
            )
            config = types.LiveConnectConfig(
                response_modalities=[types.Modality.AUDIO],
            )
            print("Connecting to Gemini Live API WebSocket...")
            async with client.aio.live.connect(model="gemini-2.0-flash-exp", config=config) as session:
                print("Gemini Live WebSocket Connection: SUCCESS")
            await client.aio.aclose()
        
        asyncio.run(test_connect())
except Exception as e:
    print(f"Gemini SDK/WebSocket Connection: FAILED -> {e}")

print("\n=== Diagnostics Finished ===")
