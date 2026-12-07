@echo off
REM Launch the Plant Disease Detector Streamlit app.
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] No venv found. Create it first:
    echo    py -3.12 -m venv venv
    echo    venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "models\track_a.joblib" if not exist "models\model.pt" (
    echo [WARN] No trained model found in models\. The app will show random predictions.
    echo        Train one first:  venv\Scripts\python -m src.train --track a
)

call venv\Scripts\activate
streamlit run app.py

pause
