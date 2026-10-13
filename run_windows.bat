@echo off
cd /d "%~dp0"
echo Installing packages (first time only)...
python -m pip install -r requirements.txt
echo.
echo Running self-test...
python selftest.py
echo.
echo Starting CareerAI at http://localhost:8501 ...
python -m streamlit run app.py
pause
