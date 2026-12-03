@echo off
echo ==============================================
echo AI Retail Kiosk - Windows Setup Script
echo ==============================================

echo === 1. Creating Python Virtual Environment ===
python -m venv venv
if %ERRORLEVEL% neq 0 (
    echo Error: Failed to create virtual environment. Make sure Python 3.9+ is installed and added to your System PATH.
    pause
    exit /b %ERRORLEVEL%
)
echo Virtual environment 'venv' created successfully.

echo === 2. Activating Virtual Environment and Installing Dependencies ===
call venv\Scripts\activate

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing Python packages (google-genai, sounddevice, numpy, opencv-python, python-dotenv)...
pip install google-genai sounddevice numpy opencv-python python-dotenv
if %ERRORLEVEL% neq 0 (
    echo Error: Failed to install Python dependencies.
    pause
    exit /b %ERRORLEVEL%
)

echo ==============================================
echo Setup Complete!
echo ==============================================
echo To run the app, run the following commands:
echo   call venv\Scripts\activate
echo   set GEMINI_API_KEY=your_api_key_here
echo   python app.py
echo ==============================================
pause
