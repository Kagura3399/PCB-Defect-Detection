@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment and install requirements first.
  pause
  exit /b 1
)
if not exist "results\PCB_YOLO26s_Final_Exploratory\weights\best.pt" (
  echo Model weights are missing. See docs\REPRODUCIBILITY.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run 14_app_v2.py --server.address 127.0.0.1 --server.port 8501
endlocal
