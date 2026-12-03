#!/bin/bash
# AI Retail Kiosk - Environment Setup Script
# Run this on your Raspberry Pi 4B

set -e # Exit immediately on error

echo "=== 1. Updating System Packages ==="
sudo apt update && sudo apt upgrade -y

echo "=== 2. Installing System-Level Dependencies ==="
# These are necessary for building and running audio and video processing packages
sudo apt install python3-opencv portaudio19-dev libasound2-dev libvlc-dev python3-dev build-essential -y

echo "=== 3. Creating Python Virtual Environment ==="
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "Virtual environment 'venv' created."
else
    echo "Virtual environment 'venv' already exists."
fi

echo "=== 4. Activating Virtual Environment and Installing Dependencies ==="
source venv/bin/activate

# Upgrade pip first
pip install --upgrade pip

# Install Python packages
pip install google-genai pyaudio numpy opencv-python python-dotenv

echo "=== Setup Complete! ==="
echo "To run the app, activate the virtual environment and set your API key:"
echo "  source venv/bin/activate"
echo "  export GEMINI_API_KEY='your_api_key_here'"
echo "  python app.py"
