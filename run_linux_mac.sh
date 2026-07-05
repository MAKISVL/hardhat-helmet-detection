#!/bin/bash

echo "=========================================="
echo "Hardhat Detection App"
echo "=========================================="

python3 -m venv venv
source venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

echo "Запуск Streamlit-приложения..."
streamlit run app.py
