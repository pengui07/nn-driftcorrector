@echo off
cd /d "%~dp0"
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 app_nn.py
) else (
    python app_nn.py
)
if errorlevel 1 pause
