@echo off
cd /d "%~dp0"
if not exist "..\.venv\Scripts\python.exe" (
    echo First run: creating Python 3.12 virtual environment...
    py -3.12 -m venv ..\.venv
    ..\.venv\Scripts\python.exe -m pip install -r requirements.txt
)
..\.venv\Scripts\python.exe app_nn.py
pause
