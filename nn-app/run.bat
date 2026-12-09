@echo off
cd /d "%~dp0"
py -3.12 --version >nul 2>&1
if %errorlevel%==0 (
    py -3.12 app_nn.py
    goto :done
)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 app_nn.py
    goto :done
)
python app_nn.py
:done
if errorlevel 1 pause
