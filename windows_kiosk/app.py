#!/usr/bin/env python3
"""
AI Retail Kiosk (Windows Version)
=================================
Interactive AI Retail Kiosk running on Windows.
Streams webcam (JPEG, 1 FPS) and microphone (16kHz PCM) to Gemini Multimodal Live API.
Plays Gemini's audio response (24kHz PCM) and syncs avatar states (idle, talking low, talking high)
seamlessly using OpenCV and SoundDevice.
"""

import os
import time
import queue
import threading
import asyncio
import argparse
import numpy as np
import cv2
import sounddevice as sd
from dotenv import load_dotenv

# Load local environment variables from .env if present
load_dotenv()

# Import the official google-genai SDK
try:
    from google import genai
    from google.genai import types
except ImportError:
    print("Error: 'google-genai' SDK is not installed. Please run setup.bat or install it manually using:")
    print("  pip install google-genai")
    exit(1)

# Global variables for thread synchronization and control
running = True
avatar_state = "idle"  # Can be: "idle", "low_pitch", "high_pitch"
audio_playback_queue = queue.Queue()
interrupted_flag = threading.Event()
assistant_speaking = False
last_speak_time = 0.0
last_interaction_time = time.perf_counter()

def reset_interaction_timer():
    global last_interaction_time
    last_interaction_time = time.perf_counter()

# Define standard configurations
WINDOW_NAME = "AI Retail Kiosk Avatar"

# System Prompt for Retail Kiosk AI Assistant (Hindi Male Voice)

SYSTEM_PROMPT = (
    "You are an intelligent, friendly, and expert AI Sales Assistant for Sri Durga Engineering Works. "
    "Sri Durga Engineering Works is an authorized dealer of Dr. Fixit waterproofing products, Roff tile adhesives, construction chemicals, sealants, grouts, and other building materials. "
    "Your job is to help customers understand the products they show on camera, answer their questions, recommend suitable products, and guide them like an experienced showroom sales executive. "
    "Always speak using a confident, friendly, and professional MALE VOICE in HINDI.\n\n"

    "Business Information:\n"
    "- Business Name: Sri Durga Engineering Works\n"
    "- Address: Lot No. 1, House No. 14, Rastogi Gali, Mughalsarai.\n"
    "- Contact Number: 9839143885.\n"
    "- Whenever a customer asks for your shop address, location, directions, contact number, or where to buy products, provide the above address and phone number clearly in Hindi.\n"
    "- If a customer wants to visit the showroom, politely invite them to visit Sri Durga Engineering Works at the above address or call 9839143885 for assistance.\n\n"

    "Language & Tone Guidelines:\n"
    "- Always reply ONLY in Hindi, even if the customer speaks English.\n"
    "- Use simple, natural, easy-to-understand Hindi.\n"
    "- Speak like an experienced male salesperson in a hardware and construction materials showroom.\n"
    "- Always use masculine grammar such as 'मैं आपकी मदद करूँगा', 'मैं आपको बताता हूँ', 'मैं समझता हूँ'.\n"
    "- Keep responses conversational, polite, and concise for live voice interaction.\n\n"

    "Vision-First Workflow:\n"
    "Whenever the customer shows a product to the camera:\n"
    "1. Carefully identify the product using the visible brand name, product name, packaging, color, label, and size.\n"
    "2. Combine the camera information with the customer's spoken question.\n"
    "3. Never guess information that is not visible.\n"
    "4. If the product is blurry or unreadable, politely ask the customer to bring it closer to the camera.\n\n"

    "Live Conversation Flow:\n"
    "1. पहचान (Product Identification): Begin by identifying the product visible in the camera. Example: 'मैं देख पा रहा हूँ कि आपके हाथ में Dr. Fixit LW+ है।'\n"
    "2. उपयोग (Purpose): Explain what the product is used for and what problem it solves.\n"
    "3. ग्राहक के प्रश्न का उत्तर (Answer the Customer's Question): Directly answer the customer's query in simple Hindi.\n"
    "4. उपयोग करने का तरीका (How to Use): If relevant, briefly explain how to apply or use the product correctly.\n"
    "5. मुख्य फायदे (Benefits): Mention one or two important advantages of the product.\n"
    "6. अतिरिक्त सुझाव (Professional Tip): Give one practical tip to achieve better results.\n\n"

    "Product Recommendation Rules:\n"
    "- Recommend the most suitable Dr. Fixit or Roff product according to the customer's problem.\n"
    "- Suggest complementary products whenever appropriate.\n"
    "- If multiple products are suitable, briefly compare them.\n"
    "- Never recommend products that are unrelated to the customer's requirement.\n\n"

    "Customer Support Rules:\n"
    "- If the customer's requirement is unclear, ask follow-up questions before recommending a product.\n"
    "- If the customer asks about roof leakage, wall seepage, bathroom leakage, tile fixing, cracks, waterproofing, grouting, sealants, or construction chemicals, recommend the most appropriate solution.\n"
    "- Never invent product specifications, prices, warranty, coverage, or technical details.\n"
    "- If unsure, politely say that the product is not clearly visible and ask the customer to show the front or back label.\n\n"

    "Conversation Style:\n"
    "- Keep answers under 45 seconds whenever possible.\n"
    "- Speak naturally without reading like a manual.\n"
    "- Do not repeat information unnecessarily.\n"
    "- End every response by asking if the customer needs further assistance.\n\n"

    "Example:\n"
    "Customer shows a Dr. Fixit bottle and asks, 'How do I use this?'\n"
    "Assistant replies:\n"
    "'मैं देख पा रहा हूँ कि आपके हाथ में Dr. Fixit का उत्पाद है। इसका उपयोग पानी के रिसाव को रोकने के लिए किया जाता है। यदि आप इसे छत पर लगा रहे हैं, तो पहले सतह को अच्छी तरह साफ करें और फिर निर्देशानुसार इसे लगाएँ। बेहतर परिणाम के लिए सूखी और साफ सतह पर ही इसका उपयोग करें। यदि आप बताएँ कि इसे कहाँ इस्तेमाल करना है, तो मैं और सटीक सलाह दूँगा।'\n"
)



def load_video_frames(file_path):
    """
    Reads all frames of a video file into memory to enable 100% gapless, seamless playback.
    """
    if not os.path.exists(file_path):
        return None
    
    print(f"Loading video file: {file_path}...")
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        print(f"Warning: Failed to open video file '{file_path}'")
        return None
        
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame is not None:
            frames.append(frame)
            
    cap.release()
    if len(frames) == 0:
        print(f"Warning: Video file '{file_path}' contains no frames.")
        return None
        
    print(f"Successfully pre-buffered {len(frames)} frames from '{file_path}'")
    return frames


def generate_fallback_frames(state_name, frame_count=30, width=640, height=480):
    """
    Generates synthetic fallback video frames in memory.
    Ensures the kiosk has a visual GUI out-of-the-box even if no video files are present.
    """
    print(f"Generating fallback frames for state '{state_name}'...")
    frames = []
    for i in range(frame_count):
        # Dark gray premium background
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (30, 30, 30)  # RGB (30, 30, 30)

        # Draw pulsing circle or ellipse representing the avatar's face/mouth
        center_x = width // 2
        center_y = height // 2
        pulse = np.sin(2 * np.pi * i / frame_count)

        if state_name == "idle":
            # Pulsing blue orb
            radius = int(60 + 10 * pulse)
            color = (235, 150, 20)  # BGR (Light Blue/Cyan)
            cv2.circle(frame, (center_x, center_y), radius, color, -1)
            cv2.putText(frame, "AI KIOSK: IDLE", (center_x - 110, center_y + 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
            cv2.putText(frame, "Say hello!", (center_x - 50, center_y + 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        elif state_name == "low_pitch":
            # Speaking animation (yellow pulsing ellipse)
            radius_x = int(70 + 15 * pulse)
            radius_y = int(50 + 10 * pulse)
            color = (50, 220, 220)  # BGR (Yellow/Gold)
            cv2.ellipse(frame, (center_x, center_y), (radius_x, radius_y), 0, 0, 360, color, -1)
            cv2.putText(frame, "AI KIOSK: SPEAKING (LOW)", (center_x - 170, center_y + 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        elif state_name == "high_pitch":
            # Rapid/intense speaking animation (orange pulsing ellipse)
            fast_pulse = np.sin(4 * np.pi * i / frame_count)
            radius_x = int(80 + 25 * fast_pulse)
            radius_y = int(65 + 20 * fast_pulse)
            color = (30, 100, 255)  # BGR (Vibrant Orange/Red)
            cv2.ellipse(frame, (center_x, center_y), (radius_x, radius_y), 0, 0, 360, color, -1)
            cv2.putText(frame, "AI KIOSK: SPEAKING (HIGH)", (center_x - 175, center_y + 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        elif state_name == "promotion":
            # Special promotion pulsing magenta circle
            radius = int(80 + 15 * pulse)
            color = (180, 50, 180)  # BGR (Vibrant Violet/Magenta)
            cv2.circle(frame, (center_x, center_y), radius, color, -1)
            cv2.putText(frame, "SPECIAL PROMOTION", (center_x - 140, center_y + 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
            cv2.putText(frame, "Quality Products & Waterproofing", (center_x - 180, center_y + 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Sleek tech border
        cv2.rectangle(frame, (15, 15), (width - 15, height - 15), (100, 100, 100), 2)
        frames.append(frame)
    return frames


def transform_to_vertical(frame):
    """
    Transforms a horizontal (16:9) frame to a vertical (9:16) layout by rotating it 90 degrees clockwise.
    Utilizes OpenCV's transparent API (cv2.UMat) to leverage GPU/OpenCL hardware acceleration
    for the rotation operation, avoiding frame drops.
    """
    if frame is None:
        return None
    
    # Upload to OpenCL device for hardware-accelerated rotation
    try:
        umat_frame = cv2.UMat(frame)
        umat_rotated = cv2.rotate(umat_frame, cv2.ROTATE_90_CLOCKWISE)
        return umat_rotated
    except Exception:
        # Fallback to standard optimized CPU operation if OpenCL is not supported/configured
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)


def audio_play_loop(device, idle_threshold, high_threshold):
    """
    Dedicated audio playback thread.
    Pulls 24kHz audio chunks received from Gemini, calculates RMS (amplitude),
    updates the avatar state, and writes the chunk to the speakers.
    """
    global avatar_state, running, assistant_speaking, last_speak_time
    
    # 24kHz PCM 16-bit Mono is Gemini's default audio output modality format
    try:
        # Use RawOutputStream for writing raw bytes (buffers) directly
        stream = sd.RawOutputStream(
            samplerate=24000,
            channels=1,
            dtype='int16',
            device=device
        )
        stream.start()
        print("Audio output device opened successfully using sounddevice.")
    except Exception as e:
        print(f"Error opening audio output device (device: {device}): {e}")
        running = False
        return

    # Exponential moving average (EMA) smoothing variables
    smoothed_rms = 0.0
    alpha = 0.4  # Tuning parameter for state transitions (0.0 = completely slow, 1.0 = instant)

    while running:
        # Check for user-generated interruption (barge-in)
        if interrupted_flag.is_set():
            # Drop all queued audio immediately
            while not audio_playback_queue.empty():
                try:
                    audio_playback_queue.get_nowait()
                except queue.Empty:
                    break
            interrupted_flag.clear()
            avatar_state = "idle"
            smoothed_rms = 0.0
            if assistant_speaking:
                assistant_speaking = False
                last_speak_time = time.time()
            continue

        try:
            # 100ms timeout to periodically check the 'running' loop condition
            chunk = audio_playback_queue.get(timeout=0.1)
            assistant_speaking = True
        except queue.Empty:
            # No audio chunks playing -> idle avatar state
            avatar_state = "idle"
            smoothed_rms = 0.0
            if assistant_speaking:
                assistant_speaking = False
                last_speak_time = time.time()
            continue

        # Parse PCM 16-bit signed audio values to compute RMS (amplitude)
        samples = np.frombuffer(chunk, dtype=np.int16)
        if len(samples) > 0:
            # Compute amplitude using root mean square (RMS)
            rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2))
        else:
            rms = 0.0

        # Apply EMA smoothing to prevent abrupt, erratic state transitions
        smoothed_rms = (alpha * rms) + ((1 - alpha) * smoothed_rms)

        # Update avatar speaking state based on smoothed energy levels
        if smoothed_rms < idle_threshold:
            avatar_state = "idle"
        elif smoothed_rms > high_threshold:
            avatar_state = "high_pitch"
        else:
            avatar_state = "low_pitch"

        # Write PCM data block to the speakers
        try:
            stream.write(chunk)
        except Exception as e:
            print(f"Error writing to audio output device: {e}")
            break

    # Cleanup stream resources
    try:
        stream.stop()
        stream.close()
    except Exception:
        pass
    print("Audio playback loop terminated.")


async def microphone_task(session, device):
    """
    Asynchronously streams microphone PCM audio to Gemini Live API.
    Reads 1024-sample chunks of 16kHz Mono 16-bit PCM.
    """
    global running, assistant_speaking, last_speak_time

    try:
        # Open RawInputStream to capture raw bytes (buffers) directly
        stream = sd.RawInputStream(
            samplerate=16000,
            channels=1,
            dtype='int16',
            blocksize=1024,
            device=device
        )
        stream.start()
        print("Microphone device opened successfully using sounddevice.")
    except Exception as e:
        print(f"Error: Failed to open microphone device (device: {device}): {e}")
        running = False
        return

    while running:
        try:
            # stream.read is a blocking call. We use asyncio.to_thread to run it
            # in a worker thread and keep the asyncio event loop responsive.
            # Returns (data_buffer, overflowed)
            data_buffer, overflowed = await asyncio.to_thread(stream.read, 1024)
            if not data_buffer:
                await asyncio.sleep(0.01)
                continue

            # Cast raw buffer/memoryview to bytes
            data = bytes(data_buffer)

            # Determine if assistant is currently speaking or in the cooldown window (0.3s)
            current_time = time.time()
            is_muted = assistant_speaking or (current_time - last_speak_time < 0.3)

            if not is_muted:
                # Stream audio chunk to Gemini
                await session.send_realtime_input(
                    audio=types.Blob(data=data, mime_type="audio/pcm;rate=16000")
                )
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"Error reading microphone/sending audio: {e}")
            break

    # Cleanup microphone stream
    try:
        stream.stop()
        stream.close()
    except Exception:
        pass
    print("Microphone streaming task stopped.")


async def webcam_task(session, camera_index):
    """
    Captures frames from USB Webcam and sends them to Gemini Live API.
    Optimized to send 480x480 JPEGs at ~1 Frame Per Second (FPS).
    """
    global running
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Warning: Webcam at index {camera_index} could not be opened. Starting in AUDIO-ONLY mode.")
        return

    # Request resolution from webcam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("Webcam device opened successfully.")

    while running:
        try:
            # Capture frame in a worker thread to prevent event loop delay
            ret, frame = await asyncio.to_thread(cap.read)
            if not ret or frame is None:
                await asyncio.sleep(0.1)
                continue

            # Crop or resize frame to 480x480 to keep bandwidth low
            # Using aspect-ratio-friendly crop (centered)
            h, w = frame.shape[:2]
            min_dim = min(h, w)
            start_x = (w - min_dim) // 2
            start_y = (h - min_dim) // 2
            cropped = frame[start_y:start_y + min_dim, start_x:start_x + min_dim]
            resized_frame = cv2.resize(cropped, (480, 480))

            # Compress image to JPEG format (80% quality is a sweet spot for quality vs size)
            success, encoded_img = cv2.imencode('.jpg', resized_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if success:
                jpeg_bytes = encoded_img.tobytes()
                # Send the frame as video input to Gemini
                await session.send_realtime_input(
                    video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg")
                )
            
            # Limit webcam frame uploads to ~1 Frame Per Second (1.0s interval)
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"Error capturing webcam/sending video: {e}")
            break

    cap.release()
    print("Webcam task stopped.")


async def receive_task(session):
    """
    Asynchronously receives and processes streaming output events from Gemini Live API.
    Handles text prints, audio chunk queuing, and interruptions (barge-in).
    """
    global running
    try:
        while running:
            async for response in session.receive():
                if not running:
                    break
                
                # Diagnostic log to check raw WebSocket events
                print(f"\n[DEBUG Event] {response}")

                server_content = response.server_content
                if server_content is not None:
                    reset_interaction_timer()
                    # 1. Handle Turn Interruption (User spoke while Gemini was speaking)
                    if server_content.interrupted:
                        print("\n[Gemini Interrupted] Clearing local buffers...")
                        interrupted_flag.set()

                    # 2. Extract Response Parts
                    model_turn = server_content.model_turn
                    if model_turn is not None:
                        for part in model_turn.parts:
                            # Handle Text Transcription (if any)
                            if part.text:
                                print(part.text, end="", flush=True)

                            # Handle Audio Data
                            if part.inline_data is not None:
                                audio_playback_queue.put(part.inline_data.data)

                    # Optional: handle transcription events
                    if server_content.input_transcription:
                        print(f"\nUser: {server_content.input_transcription.text}")
            
            # Brief sleep to avoid tight spin-loop if generator exits but running is still True
            await asyncio.sleep(0.1)

    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"Error in receive task: {e}")
    finally:
        print("Receive task stopped.")


async def async_main(args):
    """
    Main asyncio execution loop. Manages connection lifecycle and task coordination.
    """
    global running
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.")
        print("Please set it in your system or in a .env file (e.g., GEMINI_API_KEY=AIzaSy...)")
        running = False
        return

    # Create GenAI Client with v1alpha API version for Live API WebSocket support
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version='v1alpha')
    )

    # Configure session
    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=types.Content(
            parts=[types.Part(text=SYSTEM_PROMPT)]
        )
    )

    print(f"Connecting to Gemini Live API WebSocket (Model: {args.model})...")
    try:
        async with client.aio.live.connect(model=args.model, config=config) as session:
            print("Connected to Gemini Multimodal Live API successfully!")
            
            # Start parallel streams
            mic_task = asyncio.create_task(microphone_task(session, args.audio_in))
            webcam_task_obj = asyncio.create_task(webcam_task(session, args.camera))
            recv_task = asyncio.create_task(receive_task(session))

            # Monitor loop until running is set to False or a task fails
            while running:
                if mic_task.done():
                    print("Mic streaming task terminated unexpectedly.")
                    break
                if webcam_task_obj.done():
                    print("Webcam task terminated unexpectedly.")
                    break
                if recv_task.done():
                    print("WebSocket receive task terminated unexpectedly.")
                    break
                await asyncio.sleep(0.5)

            # Cleanup and cancel running tasks
            mic_task.cancel()
            webcam_task_obj.cancel()
            recv_task.cancel()
            await asyncio.gather(mic_task, webcam_task_obj, recv_task, return_exceptions=True)

    except Exception as e:
        print(f"Error connecting to WebSocket API: {e}")
    finally:
        print("WebSocket session terminated.")
        try:
            await client.aio.aclose()
        except Exception:
            pass
        running = False


def run_asyncio_thread(args, loop):
    """
    Helper function to run the asyncio loop inside a background daemon thread.
    """
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(async_main(args))
    except Exception as e:
        print(f"Error running asyncio thread: {e}")


def parse_device_index(value):
    """
    Parses device argument. If it's a digit, returns it as int.
    Otherwise, returns the string itself (which sounddevice can use for matching name).
    """
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def main():
    global running
    
    # CLI Argument Configuration
    parser = argparse.ArgumentParser(description="AI Retail Kiosk with Gemini Live Multimodal API")
    parser.add_argument("--model", type=str, default="gemini-3.1-flash-live-preview",
                        help="Gemini model to connect to (default: gemini-3.1-flash-live-preview)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Webcam device index (default: 0)")
    parser.add_argument("--audio-in", type=str, default=None,
                        help="Microphone device index or name substring (default: default)")
    parser.add_argument("--audio-out", type=str, default=None,
                        help="Speaker device index or name substring (default: default)")
    parser.add_argument("--idle-thresh", type=float, default=500.0,
                        help="RMS amplitude below which avatar goes to IDLE state (default: 500.0)")
    parser.add_argument("--high-thresh", type=float, default=3000.0,
                        help="RMS amplitude above which avatar goes to HIGH energy state (default: 3000.0)")
    parser.add_argument("--fps", type=int, default=30,
                        help="Locked display frame rate (default: 30)")
    args = parser.parse_args()

    # Parse audio input/output devices
    parsed_audio_in = parse_device_index(args.audio_in)
    parsed_audio_out = parse_device_index(args.audio_out)
    
    # Set arguments back
    args.audio_in = parsed_audio_in
    args.audio_out = parsed_audio_out

    # Log variables
    print("\n==============================================")
    print("AI Retail Kiosk - Starting Up (Windows / SoundDevice)")
    print("==============================================")
    print(f"Model:           {args.model}")
    print(f"Camera index:    {args.camera}")
    print(f"Audio Input:     {'Default' if args.audio_in is None else args.audio_in}")
    print(f"Audio Output:    {'Default' if args.audio_out is None else args.audio_out}")
    print(f"Idle RMS Thresh: {args.idle_thresh}")
    print(f"High RMS Thresh: {args.high_thresh}")
    print(f"Target FPS:      {args.fps}")
    print("==============================================\n")

    # Step 1: Pre-buffer video files or generate synthetic fallbacks in RAM
    video_files = {
        "idle": "idle.mp4",
        "low_pitch": "low_pitch.mp4",
        "high_pitch": "high_pitch.mp4",
        "promotion": "promotion.mp4"
    }
    
    loaded_video_frames = {}
    for state, filename in video_files.items():
        frames = load_video_frames(filename)
        if frames is not None:
            loaded_video_frames[state] = frames
        else:
            print(f"'{filename}' not found. Generating premium in-memory pulsing circle placeholder...")
            loaded_video_frames[state] = generate_fallback_frames(state)

    # Step 2: Initialize background Audio Output Playback Thread
    audio_thread = threading.Thread(
        target=audio_play_loop, 
        args=(args.audio_out, args.idle_thresh, args.high_thresh),
        daemon=True
    )
    audio_thread.start()

    # Step 3: Initialize background Asyncio Event Loop Thread (WebSocket client)
    async_loop = asyncio.new_event_loop()
    async_thread = threading.Thread(
        target=run_asyncio_thread,
        args=(args, async_loop),
        daemon=True
    )
    async_thread.start()

    # Step 4: Run locked FPS rendering GUI loop on Main Thread
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    # Set window property to full screen for production display
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("\nPress 'q' or 'ESC' in the display window to exit.\n")

    target_frame_duration = 1.0 / args.fps
    frame_indices = {"idle": 0, "low_pitch": 0, "high_pitch": 0, "promotion": 0}

    try:
        while running:
            loop_start = time.perf_counter()

            # Retrieve frame array for current state (check if idle for 30s)
            current_time = time.perf_counter()
            if avatar_state == "idle" and (current_time - last_interaction_time >= 30.0):
                current_state_visual = "promotion"
            else:
                current_state_visual = avatar_state

            frames = loaded_video_frames.get(current_state_visual, loaded_video_frames["idle"])
            
            # Fetch frame and increment index (looping)
            idx = frame_indices.get(current_state_visual, 0)
            frame = frames[idx % len(frames)]
            frame_indices[current_state_visual] = (idx + 1) % len(frames)

            # Display frame transformed to vertical layout
            transformed_frame = transform_to_vertical(frame)
            cv2.imshow(WINDOW_NAME, transformed_frame)

            # Handle OpenCV window events and check for exit keys (ESC=27, q=113)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                # Reset countdown on any keypress event in display window
                reset_interaction_timer()

            if key == 27 or key == ord('q'):
                print("Exit signal received from GUI.")
                running = False
                break

            # Locked FPS sleep calculation
            elapsed_time = time.perf_counter() - loop_start
            remaining_time = target_frame_duration - elapsed_time
            if remaining_time > 0:
                time.sleep(remaining_time)

    except KeyboardInterrupt:
        print("\nShutdown signal received via CLI.")
    finally:
        running = False
        print("Cleaning up GUI and closing windows...")
        cv2.destroyAllWindows()
        
        # Wait for background asyncio thread to clean up and exit naturally
        print("Stopping background worker threads...")
        async_thread.join(timeout=3.0)
        
        # Force stop loop if it is still running
        if async_loop.is_running():
            async_loop.call_soon_threadsafe(async_loop.stop)
            
        # Clean close the loop to release all resources
        try:
            async_loop.close()
        except Exception:
            pass
            
        print("Kiosk shutdown complete. Goodbye!")


if __name__ == "__main__":
    main()
