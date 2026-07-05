@echo off
chcp 65001 > nul
echo ==========================================
echo Hardhat Detection App
echo ==========================================
echo.

python -m venv venv
call venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt

echo.
echo Запуск Streamlit-приложения...
streamlit run app.py

pause
