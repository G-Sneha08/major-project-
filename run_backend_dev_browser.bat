@echo off
setlocal
for /f "delims=" %%U in ('.\.venv\Scripts\python.exe backend\scripts\init_dev_browser_db.py --print-uri') do set "DATABASE_URL=%%U"
echo Starting FastAPI Backend on http://127.0.0.1:8000 with isolated dev DB:
echo   DATABASE_URL=%DATABASE_URL%
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
