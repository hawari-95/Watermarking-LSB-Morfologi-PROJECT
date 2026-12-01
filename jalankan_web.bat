@echo off
title Digital Watermarking Studio - PCD
echo ============================================================
echo   Menjalankan Digital Watermarking Studio (Localhost:5000)
echo ============================================================
cd /d "%~dp0"
echo Membuka browser ke http://localhost:5000 ...
timeout /t 2 >nul
start http://localhost:5000
python app.py
pause
