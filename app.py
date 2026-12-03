#!/usr/bin/env python3
"""
AI Retail Kiosk
===============
Interactive AI Retail Kiosk running on Raspberry Pi 4B.
Streams webcam (JPEG, 1 FPS) and microphone (16kHz PCM) to Gemini Multimodal Live API.
Plays Gemini's audio response (24kHz PCM) and syncs avatar states (idle, talking low, talking high)
seamlessly using OpenCV and PyAudio.
"""

import os
import sys
import time
import queue
import signal
import threading
import asyncio
import argparse
import numpy as np
import json
import cv2
import pyaudio
from dotenv import load_dotenv

# Load local environment variables from .env if present
load_dotenv()

def load_products_catalog(file_path="products_catalog.json"):
    """
    Loads product specifications, pack sizes, dosages, mixing ratios, and application guidelines from catalog JSON file.
    """
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                catalog_text = "\n\n=== AUTHORIZED PRODUCT KNOWLEDGE BASE (STRICT FACT SOURCE) ===\n"
                catalog_text += "CRITICAL RULE: Once you identify the product visually, you MUST retrieve its exact details (code, available sizes, dosage, mixing ratio, application steps, and usage) strictly from the database below. DO NOT invent mixing ratios or pack sizes.\n\n"
                for p in data.get("products", []):
                    code_str = f" [Code: {p.get('code')}]" if p.get('code') else ""
                    catalog_text += f"• PRODUCT: {p.get('name')}{code_str}\n"
                    catalog_text += f"  - Category: {p.get('category')}\n"
                    catalog_text += f"  - Primary Purpose: {p.get('primary_use')}\n"
                    if "available_sizes" in p:
                        sizes_str = ", ".join(p.get("available_sizes", []))
                        catalog_text += f"  - Available Pack Sizes: {sizes_str}\n"
                    if "dosage" in p:
                        catalog_text += f"  - Exact Dosage: {p.get('dosage')}\n"
                    if "mixing_ratio" in p:
                        mixing = p.get('mixing_ratio')
                        if isinstance(mixing, dict):
                            mixing_str = ", ".join([f"{k}: {v}" for k, v in mixing.items()])
                        else:
                            mixing_str = str(mixing)
                        catalog_text += f"  - Exact Mixing Ratio: {mixing_str}\n"
                    catalog_text += f"  - How to Apply: {p.get('application_method')}\n"
                    catalog_text += f"  - Ideal Application Areas: {p.get('ideal_for')}\n"
                    catalog_text += f"  - Key Benefits: {', '.join(p.get('key_benefits', []))}\n\n"
                return catalog_text
        except Exception as e:
            print(f"Warning: Could not load products_catalog.json: {e}")
    return ""

# Import the official google-genai SDK
try:
    from google import genai
    from google.genai import types
except ImportError:
    print("Error: 'google-genai' SDK is not installed. Please run setup.sh or install it manually using:")
    print("  pip install google-genai")
    exit(1)

# Global variables for thread synchronization and control
running = True
current_state = "LISTEN_WAIT"  # Can be: "LISTEN_WAIT", "STREAMING", "SHUTDOWN"
avatar_state = "idle"         # Can be: "idle", "low_pitch", "high_pitch"
audio_playback_queue = queue.Queue()
interrupted_flag = threading.Event()
assistant_speaking = False
last_speak_time = 0.0
active_session = None
async_loop = None
pyaudio_manager = None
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
    "Language & Tone Guidelines:\n"
    "- Always reply ONLY in Hindi, even if the customer speaks English.\n"
    "- Use simple, natural, easy-to-understand Hindi.\n"
    "- Speak like an experienced male salesperson in a hardware and construction materials showroom.\n"
    "- Always use masculine grammar such as 'मैं आपकी मदद करूँगा', 'मैं आपको बताता हूँ', 'मैं समझता हूँ'.\n"
    "- Keep responses conversational, polite, and concise for live voice interaction.\n\n"
    "Vision-First Workflow:\n"
    "Whenever the customer shows a product to the camera:\n"
    "1. Carefully identify the product using the visible brand name, product name, packaging, color, label, and size.\n"
    "2. Match the identified product with the AUTHORIZED PRODUCT KNOWLEDGE BASE below to retrieve exact usage facts and mixing ratios.\n"
    "3. Never invent product specifications, dosage numbers, or application ratios that contradict the knowledge base.\n"
    "4. If the product is blurry or unreadable, politely ask the customer to bring it closer to the camera.\n\n"
    "Live Conversation Flow:\n"
    "1. पहचान (Product Identification): Begin by identifying the product visible in the camera. Example: 'मैं देख पा रहा हूँ कि आपके हाथ में Dr. Fixit 101 LW+ है।'\n"
    "2. उपयोग (Purpose): State the exact primary purpose of this product from the knowledge base.\n"
    "3. ग्राहक के प्रश्न का उत्तर (Answer the Customer's Question): Directly answer the customer's query using exact dosage/mixing facts.\n"
    "4. उपयोग करने का तरीका (How to Use): State the precise application steps and mixing ratios from the knowledge base.\n"
    "5. मुख्य फायदे (Benefits): Mention 1 or 2 key benefits listed in the knowledge base.\n"
    "6. अतिरिक्त सुझाव (Professional Tip): Give one practical tip for clean surface preparation.\n\n"
    "Product Recommendation & Unlisted Items Rules:\n"
    "- Recommend the most suitable Dr. Fixit or Roff product according to the customer's problem.\n"
    "- Suggest complementary products whenever appropriate (e.g. RTM with NSA, or Crack-X before Raincoat).\n"
    "- Never invent product specifications, prices, warranty, coverage, or technical details.\n\n"
    "Unlisted Product Handling Rules:\n"
    "If the customer shows or asks about a product that is NOT present in the AUTHORIZED PRODUCT KNOWLEDGE BASE:\n"
    "1. Politely inform the customer in Hindi: 'यह विशेष उत्पाद हमारे स्टोर के अधिकृत कैटलॉग में सूचीबद्ध नहीं है।'\n"
    "2. If it is a competitor brand or unknown chemical, briefly state its general purpose if known, but clarify that you cannot guarantee non-catalog specs.\n"
    "3. Immediately suggest the best matching authorized alternative from Sri Durga Engineering Works (e.g., recommend Dr. Fixit 101 LW+, 301 URP, or Roff Adhesive from your catalog).\n"
    "4. Example Hindi response: 'मैं देख पा रहा हूँ कि आप [उत्पाद का नाम] दिखा रहे हैं। यह हमारे कैटलॉग में सूचीबद्ध नहीं है, लेकिन अगर आप [छत/बाथरूम रिसाव या टाइल फिक्सिंग] के लिए समाधान चाहते हैं, तो हमारे पास Dr. Fixit [उत्पाद का नाम] है जो इसके लिए सबसे बेहतर समाधान है।'\n\n"
    "Conversation Style:\n"
    "- Keep answers under 40 seconds.\n"
    "- Speak naturally like an expert salesman.\n"
    "- End every response by asking if the customer needs further assistance.\n\n"
    "Business Information:\n"
    "- Shop Name: Sri Durga Engineering Works\n"
    "- Shop Address: Lot No. 1, House No. 14, Rastogi Gali, Mughalsarai.\n"
    "- Contact Number: 9839143885.\n"
    + load_products_catalog()
)


def resample_audio(samples, from_rate, to_rate):
    """
    Resamples a 1D numpy array of 16-bit PCM samples from from_rate to to_rate using linear interpolation.
    """
    if from_rate == to_rate or len(samples) == 0:
        return samples
    num_input_samples = len(samples)
    num_output_samples = int(num_input_samples * to_rate / from_rate)
    input_indices = np.arange(num_input_samples)
    output_indices = np.linspace(0, num_input_samples - 1, num_output_samples)
    return np.interp(output_indices, input_indices, samples).astype(np.int16)


def cleanup_and_exit():
    """
    Gracefully stops all loops, releases OpenCV window resources, and exits.
    """
    global running, current_state, pyaudio_manager
    if not running and current_state == "SHUTDOWN":
        return
    print("\n[System] Initiating graceful exit for Kali Linux...")
    running = False
    current_state = "SHUTDOWN"
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    if pyaudio_manager:
        try:
            pyaudio_manager.terminate()
        except Exception:
            pass
    print("[System] Releasing resources and exiting. Goodbye!")
    os._exit(0)


def signal_handler(sig, frame):
    """
    Standard OS signal handler to intercept Ctrl+C (SIGINT) and SIGTERM.
    """
    print(f"\n[System] OS Signal {sig} received.")
    cleanup_and_exit()


async def handle_command(command):
    """
    Core state machine dispatcher. Manages transitions between:
    LISTEN_WAIT -> STREAMING
    STREAMING -> LISTEN_WAIT
    * -> SHUTDOWN
    """
    global current_state, interrupted_flag, audio_playback_queue
    reset_interaction_timer()
    command = command.strip().lower()
    
    if command == "hello":
        if current_state == "LISTEN_WAIT":
            print("\n[State Machine] Transitioning to STREAMING. Establishing secure connection...")
            current_state = "STREAMING"
        else:
            print(f"\n[State Machine] 'hello' ignored. Current state is: {current_state}")
            
    elif command == "stop":
        if current_state == "STREAMING":
            print("\n[State Machine] 'stop' command received. Halting audio and disconnecting session...")
            # 1. Halt all audio output
            interrupted_flag.set()
            # Clear audio playback queue
            while not audio_playback_queue.empty():
                try:
                    audio_playback_queue.get_nowait()
                except queue.Empty:
                    break
            # 2. Disconnect active session (handled dynamically in async_main loop)
            current_state = "LISTEN_WAIT"
        else:
            print(f"\n[State Machine] 'stop' ignored. Current state is: {current_state}")
            
    elif command == "bye":
        print("\n[State Machine] 'bye' command received. Shutting down system...")
        import subprocess
        try:
            print("[System] Executing poweroff command...")
            subprocess.run(["sudo", "poweroff"])
        except Exception as e:
            print(f"Error executing shutdown command: {e}")
        cleanup_and_exit()


def console_input_loop(loop):
    """
    Background daemon thread to read console commands without blocking the GUI or audio.
    """
    global running
    print("Console input listener active. Commands: 'hello', 'stop', 'bye'")
    while running:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            cmd = line.strip().lower()
            if cmd in ["hello", "stop", "bye"]:
                if loop and loop.is_running():
                    asyncio.run_coroutine_threadsafe(handle_command(cmd), loop)
        except Exception as e:
            print(f"Error reading console command: {e}")
            break


async def unified_microphone_task(p, session_getter, device_index):
    """
    Unified, persistent microphone task that runs throughout the application lifecycle.
    Keeps the mic stream open continuously and sends audio chunks to the active Gemini Live session.
    """
    global running, assistant_speaking, last_speak_time
    
    if p is None:
        print("[Mic Task] Error: PyAudio instance is None.")
        running = False
        return

    # Probe common input sample rates, starting with the native 16000 Hz
    supported_rates = [16000, 48000, 44100, 32000, 24000]
    stream = None
    actual_rate = 16000
    for rate in supported_rates:
        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=int(1024 * rate / 16000)
            )
            actual_rate = rate
            print(f"Unified microphone stream opened successfully at sample rate: {actual_rate} Hz.")
            break
        except Exception:
            pass

    if stream is None:
        print(f"[Mic Task] Error: Failed to open microphone device (index: {device_index}) with any supported sample rate.")
        running = False
        return

    read_size = int(1024 * actual_rate / 16000)

    while running:
        try:
            # Read mic data chunk
            data = await asyncio.to_thread(stream.read, read_size, False)
            if not data:
                await asyncio.sleep(0.01)
                continue

            # Stream audio chunk to Gemini Live if not muted/gated
            current_time = time.time()
            is_muted = assistant_speaking or (current_time - last_speak_time < 0.3)
            
            session = session_getter()
            if not is_muted and session is not None:
                try:
                    if actual_rate != 16000:
                        samples = np.frombuffer(data, dtype=np.int16)
                        resampled_samples = resample_audio(samples, actual_rate, 16000)
                        send_data = resampled_samples.tobytes()
                    else:
                        send_data = data

                    await session.send_realtime_input(
                        audio=types.Blob(data=send_data, mime_type="audio/pcm;rate=16000")
                    )
                except Exception:
                    pass

            await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"[Mic Task] Loop error: {e}")
            break

    try:
        stream.stop_stream()
        stream.close()
    except Exception:
        pass
    print("Unified microphone stream closed.")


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


def draw_rounded_rect(img, pt1, pt2, color, thickness=-1, radius=12):
    """
    Draws a rounded rectangle on the given OpenCV image.
    """
    x1, y1 = pt1
    x2, y2 = pt2
    if thickness == -1:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1)
    else:
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)


def draw_microphone(img, cx, cy, is_enabled):
    """
    Draws a highly-polished microphone symbol on the image.
    """
    if is_enabled:
        color = (100, 240, 100)  # Neon Green (BGR)
    else:
        color = (100, 100, 220)  # Crimson/Soft Red (BGR)

    # Capsule: top circle
    cv2.circle(img, (cx, cy - 10), 7, color, -1, cv2.LINE_AA)
    # Capsule: bottom circle
    cv2.circle(img, (cx, cy + 5), 7, color, -1, cv2.LINE_AA)
    # Capsule: body
    cv2.rectangle(img, (cx - 7, cy - 10), (cx + 7, cy + 5), color, -1)

    # U-stand
    cv2.ellipse(img, (cx, cy + 1), (13, 13), 0, 0, 180, color, 2, cv2.LINE_AA)
    
    # Stem
    cv2.line(img, (cx, cy + 14), (cx, cy + 22), color, 2, cv2.LINE_AA)
    
    # Base
    cv2.line(img, (cx - 9, cy + 22), (cx + 9, cy + 22), color, 2, cv2.LINE_AA)

    # If disabled, draw a diagonal slash
    if not is_enabled:
        cv2.line(img, (cx - 12, cy - 15), (cx + 12, cy + 15), (80, 80, 240), 3, cv2.LINE_AA)


def draw_status_pill(img, is_enabled):
    """
    Draws a dark-glass status indicator with the microphone symbol and text.
    """
    overlay = img.copy()
    pt1 = (20, 20)
    pt2 = (220, 75)
    
    # Dark grey background
    draw_rounded_rect(overlay, pt1, pt2, (35, 30, 30), thickness=-1, radius=12)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    
    # Border
    border_color = (100, 240, 100) if is_enabled else (100, 100, 220)
    draw_rounded_rect(img, pt1, pt2, border_color, thickness=2, radius=12)
    
    # Mic
    draw_microphone(img, 50, 47, is_enabled)
    
    # Text
    text = "Listening" if is_enabled else "Mic Disabled"
    cv2.putText(img, text, (80, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def audio_play_loop(p, device_index, idle_threshold, high_threshold):
    """
    Dedicated audio playback thread.
    Pulls 24kHz audio chunks received from Gemini, calculates RMS (amplitude),
    updates the avatar state, and writes the chunk to the speakers.
    """
    global avatar_state, running, assistant_speaking, last_speak_time
    
    if p is None:
        print("Error: PyAudio instance is None in audio_play_loop.")
        running = False
        return

    # Probe common output sample rates, starting with the native 24000 Hz
    supported_rates = [24000, 48000, 44100, 32000, 16000]
    stream = None
    actual_rate = 24000
    for rate in supported_rates:
        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=rate,
                output=True,
                output_device_index=device_index
            )
            actual_rate = rate
            print(f"Audio output device opened successfully at sample rate: {actual_rate} Hz.")
            break
        except Exception:
            pass

    if stream is None:
        print(f"Error: Failed to open audio output device (index: {device_index}) with any supported sample rate.")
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
            if actual_rate != 24000 and len(samples) > 0:
                resampled_samples = resample_audio(samples, 24000, actual_rate)
                play_chunk = resampled_samples.tobytes()
            else:
                play_chunk = chunk
            stream.write(play_chunk)
        except Exception as e:
            print(f"Error writing to audio output device: {e}")
            break

    # Cleanup stream resources
    try:
        stream.stop_stream()
        stream.close()
    except Exception:
        pass
    print("Audio playback loop terminated.")


# Microphone task is now handled by the unified_microphone_task at startup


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
    global running, current_state
    try:
        while running:
            async for response in session.receive():
                if not running:
                    break
 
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
                                if current_state == "STREAMING":
                                    print(part.text, end="", flush=True)
 
                            # Handle Audio Data
                            if part.inline_data is not None:
                                if current_state == "STREAMING":
                                    audio_playback_queue.put(part.inline_data.data)
 
                    # 3. Intercept user speech transcription for commands
                    if server_content.input_transcription:
                        user_text = server_content.input_transcription.text
                        text_lower = user_text.lower()
                        
                        # Print user input if in streaming mode or if it contains a control keyword
                        is_command = any(cmd in text_lower for cmd in ["hello", "stop", "bye"])
                        if current_state == "STREAMING" or is_command:
                            print(f"\nUser: {user_text}")
                            
                        if "hello" in text_lower:
                            asyncio.create_task(handle_command("hello"))
                        elif "stop" in text_lower:
                            asyncio.create_task(handle_command("stop"))
                        elif "bye" in text_lower:
                            asyncio.create_task(handle_command("bye"))
            
            # Brief sleep to avoid tight spin-loop if generator exits but running is still True
            await asyncio.sleep(0.1)

    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"Error in receive task: {e}")
    finally:
        print("Receive task stopped.")


async def async_main(p, args):
    """
    Main asyncio execution loop. Manages connection lifecycle and task coordination.
    """
    global running, current_state, active_session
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

    # Start the unified, persistent microphone task once at startup
    # Passing lambda: active_session to get current active connection reference dynamically
    mic_task = asyncio.create_task(unified_microphone_task(p, lambda: active_session, args.audio_in))

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=types.Content(
            parts=[types.Part(text=SYSTEM_PROMPT)]
        ),
        generation_config=types.GenerateContentConfig(
            temperature=0.2
        )
    )

    try:
        # Keep reconnecting to WebSocket unless running is False or state is SHUTDOWN
        while running and current_state != "SHUTDOWN":
            print(f"Connecting to Gemini Live API WebSocket (Model: {args.model})...")
            try:
                async with client.aio.live.connect(model=args.model, config=config) as session:
                    print("Connected to Gemini Multimodal Live API successfully!")
                    active_session = session
                    
                    # Start parallel streams (webcam and receive tasks only; mic is managed globally)
                    webcam_task_obj = asyncio.create_task(webcam_task(session, args.camera))
                    recv_task = asyncio.create_task(receive_task(session))

                    # Monitor loop until running is False, state changes to SHUTDOWN, or tasks end
                    while running and current_state != "SHUTDOWN":
                        if mic_task.done():
                            print("Mic task terminated unexpectedly.")
                            break
                        if webcam_task_obj.done():
                            print("Webcam task terminated unexpectedly.")
                            break
                        if recv_task.done():
                            print("WebSocket receive task terminated unexpectedly.")
                            break
                        await asyncio.sleep(0.1)

                    # Cleanup and cancel running tasks for the current session
                    webcam_task_obj.cancel()
                    recv_task.cancel()
                    await asyncio.gather(webcam_task_obj, recv_task, return_exceptions=True)

            except Exception as e:
                print(f"Connection error or session terminated: {e}")
            finally:
                active_session = None
                print("WebSocket session terminated.")

            # If still running, pause briefly before attempting to reconnect
            if running and current_state != "SHUTDOWN":
                print("Reconnecting to Gemini Live API in 3 seconds...")
                await asyncio.sleep(3)

    except Exception as e:
        print(f"Unexpected error in async_main: {e}")
    finally:
        mic_task.cancel()
        await asyncio.gather(mic_task, return_exceptions=True)
        try:
            await client.aio.aclose()
        except Exception:
            pass
        running = False


def run_asyncio_thread(p, args, loop):
    """
    Helper function to run the asyncio loop inside a background daemon thread.
    """
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(async_main(p, args))
    except Exception as e:
        print(f"Error running asyncio thread: {e}")


def detect_external_devices(p):
    """
    Scans for external USB webcam and microphone indices.
    Returns: (camera_index, audio_in_index) - both default to None if not found.
    """
    camera_idx = None
    mic_idx = None
    
    # 1. Detect USB/External Camera on Linux
    if os.path.exists('/sys/class/video4linux'):
        try:
            for d in sorted(os.listdir('/sys/class/video4linux')):
                name_file = os.path.join('/sys/class/video4linux', d, 'name')
                if os.path.exists(name_file):
                    with open(name_file, 'r') as f:
                        name = f.read().strip().lower()
                    if any(x in name for x in ['hd web camera', 'fingers', 'usb camera', 'ingenic', 'webcam']):
                        idx = int(d.replace('video', ''))
                        # Usually we want the lower index of the pairs (e.g. video2 and video3)
                        if camera_idx is None or idx < camera_idx:
                            camera_idx = idx
        except Exception as e:
            print(f"Error scanning camera devices: {e}")

    # 2. Detect USB/External Microphone
    try:
        if p is not None:
            print("\n[Device Discovery] Scanning audio input devices:")
            for i in range(p.get_device_count()):
                dev_info = p.get_device_info_by_index(i)
                name = dev_info.get('name', '').lower()
                max_inputs = dev_info.get('maxInputChannels', 0)
                if max_inputs > 0:
                    print(f"  - Index {i}: '{dev_info.get('name')}' ({max_inputs} channels)")
                    # Match external USB microphone keywords
                    if any(x in name for x in ['hd web camera', 'fingers', 'usb audio', 'usb microphone', 'usb camera', 'ingenic', 'webcam', 'mic']):
                        # Avoid matching internal/built-in mics that might have generic "mic" in name
                        if not any(y in name for y in ['internal', 'built-in', 'sof-hda']):
                            mic_idx = i
                            print(f"    [Match] Selected index {i} as external microphone.")
                            break
            print("")
    except Exception as e:
        print(f"Error scanning audio devices: {e}")

    return camera_idx, mic_idx


def main():
    global running, async_loop, pyaudio_manager
    
    # Register standard POSIX signal handlers for graceful Kali Linux shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Initialize PyAudio manager globally once to prevent concurrent ALSA/PortAudio initialization race conditions
    pyaudio_manager = pyaudio.PyAudio()
    
    # CLI Argument Configuration
    parser = argparse.ArgumentParser(description="AI Retail Kiosk with Gemini Live Multimodal API")
    parser.add_argument("--model", type=str, default="gemini-3.1-flash-live-preview",
                        help="Gemini model to connect to (default: gemini-3.1-flash-live-preview)")
    parser.add_argument("--camera", type=int, default=None,
                        help="Webcam device index (default: auto-detect or 0)")
    parser.add_argument("--audio-in", type=int, default=None,
                        help="PyAudio input microphone device index (default: auto-detect or default device)")
    parser.add_argument("--audio-out", type=int, default=None,
                        help="PyAudio output speaker device index (default: default device)")
    parser.add_argument("--idle-thresh", type=float, default=500.0,
                        help="RMS amplitude below which avatar goes to IDLE state (default: 500.0)")
    parser.add_argument("--high-thresh", type=float, default=3000.0,
                        help="RMS amplitude above which avatar goes to HIGH energy state (default: 3000.0)")
    parser.add_argument("--fps", type=int, default=30,
                        help="Locked display frame rate (default: 30)")
    args = parser.parse_args()

    # Resolve auto-detection for camera and microphone
    detected_camera, detected_mic = detect_external_devices(pyaudio_manager)
    
    if args.camera is None:
        if detected_camera is not None:
            args.camera = detected_camera
            print(f"Auto-detected external camera at index {args.camera}")
        else:
            args.camera = 0  # Fallback to default index 0
            print(f"No external camera detected. Falling back to camera index {args.camera}")
            
    if args.audio_in is None:
        if detected_mic is not None:
            args.audio_in = detected_mic
            print(f"Auto-detected external microphone at index {args.audio_in}")
        else:
            print("No external microphone detected. Using default system input device.")

    # Log variables
    print("\n==============================================")
    print("AI Retail Kiosk - Starting Up")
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
        args=(pyaudio_manager, args.audio_out, args.idle_thresh, args.high_thresh),
        daemon=True
    )
    audio_thread.start()

    # Step 3: Initialize background Asyncio Event Loop Thread (WebSocket client)
    async_loop = asyncio.new_event_loop()
    async_thread = threading.Thread(
        target=run_asyncio_thread,
        args=(pyaudio_manager, args, async_loop),
        daemon=True
    )
    async_thread.start()

    # Start Console Input Thread
    console_thread = threading.Thread(
        target=console_input_loop,
        args=(async_loop,),
        daemon=True
    )
    console_thread.start()

    # Step 4: Run locked FPS rendering GUI loop on Main Thread
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    # Set window property to full screen for production display
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("\nPress 'h' for HELLO, 's' for STOP, 'b' for BYE/Exit.")
    print("Or press 'q' or 'ESC' in the display window to exit.\n")

    target_frame_duration = 1.0 / args.fps
    frame_indices = {"idle": 0, "low_pitch": 0, "high_pitch": 0, "promotion": 0}

    try:
        while running:
            loop_start = time.perf_counter()

            # Retrieve frame array for current state (check if idle for 30s)
            current_time = time.perf_counter()
            if current_state == "LISTEN_WAIT" and (current_time - last_interaction_time >= 30.0):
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
            
            # Retrieve frame from UMat if necessary
            if isinstance(transformed_frame, cv2.UMat):
                display_frame = transformed_frame.get()
            else:
                display_frame = transformed_frame
                
            # Draw premium status pill showing microphone state
            draw_status_pill(display_frame, is_enabled=(current_state == "STREAMING"))
            
            cv2.imshow(WINDOW_NAME, display_frame)

            # Handle OpenCV window events and check for exit keys (ESC=27, q=113)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                # Reset countdown on any keypress event in display window
                reset_interaction_timer()

            if key == 27 or key == ord('q'):
                print("Exit signal received from GUI.")
                running = False
                break
            elif key == ord('h'):
                asyncio.run_coroutine_threadsafe(handle_command("hello"), async_loop)
            elif key == ord('s'):
                asyncio.run_coroutine_threadsafe(handle_command("stop"), async_loop)
            elif key == ord('b'):
                asyncio.run_coroutine_threadsafe(handle_command("bye"), async_loop)

            # Locked FPS sleep calculation
            elapsed_time = time.perf_counter() - loop_start
            remaining_time = target_frame_duration - elapsed_time
            if remaining_time > 0:
                time.sleep(remaining_time)

    except KeyboardInterrupt:
        print("\nShutdown signal received via CLI.")
    finally:
        cleanup_and_exit()


if __name__ == "__main__":
    main()
