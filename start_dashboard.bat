@echo off
echo Starting VinSAR Dashboard...

:: Start Backend
start "VinSAR Backend" cmd /k "python web/server/app.py"

:: Start Frontend
cd web
start "VinSAR Frontend" cmd /k "npm run dev"

:: Wait a bit for servers to start
timeout /t 5

:: Open Browser
start http://localhost:5173

echo Dashboard started!
