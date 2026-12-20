@echo off
cd /d "%~dp0"
echo Starting Speech Emotion Recognition Web App...
".venv\Scripts\python.exe" app.py
pause
