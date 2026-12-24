@echo off
setlocal
cd /d "%~dp0"
"..\.pcb-demo-env\Scripts\python.exe" app.py
if errorlevel 1 pause
