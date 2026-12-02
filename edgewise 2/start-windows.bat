@echo off
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py
echo EdgeWise is starting at http://localhost:8000
echo Keep this window open. Press Ctrl+C to stop.
start "" http://localhost:8000
%PY% -m http.server 8000 --bind 127.0.0.1
pause
