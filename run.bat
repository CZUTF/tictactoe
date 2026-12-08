@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\uvicorn.exe" (
  echo Chybi virtualni prostredi .venv. Spustte nejprve instalaci zavislosti.
  pause
  exit /b 1
)
echo Spoustim UR Piskvorky 3x3 na http://localhost:8000 ...
.venv\Scripts\uvicorn.exe backend.app:app --host 0.0.0.0 --port 8000
