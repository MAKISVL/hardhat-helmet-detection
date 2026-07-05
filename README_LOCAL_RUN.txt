README_LOCAL_RUN.txt

Локальный запуск демонстрационного приложения
=============================================

1. Скопируйте папку hardhat_local_run с Google Drive на компьютер.

2. Структура папки должна быть примерно такой:

hardhat_local_run/
├── app.py
├── requirements.txt
├── run_windows.bat
├── run_linux_mac.sh
├── weights/
│   ├── yolov8_binary_best.pt
│   ├── yolov5_binary_best.pt
│   ├── faster_rcnn_binary_best.pt
│   ├── yolov10_binary_best.pt
│   └── retinanet_binary_best.pt
├── results/
│   ├── architecture_1_yolov8_binary.json
│   ├── architecture_2_yolov5_binary.json
│   ├── architecture_3_faster_rcnn_binary.json
│   ├── architecture_4_yolov10_binary.json
│   ├── architecture_5_retinanet_binary.json
│   ├── comparison_table.csv
│   ├── comparison_table.xlsx
│   └── demo_history.json
└── history_images/

3. Рекомендуется установить Python 3.10 или Python 3.11.

4. Запуск на Windows:

Откройте папку hardhat_local_run и дважды нажмите:

run_windows.bat

Либо выполните в командной строке:

python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py

5. Запуск на Linux или macOS:

Откройте терминал в папке hardhat_local_run и выполните:

chmod +x run_linux_mac.sh
./run_linux_mac.sh

Либо вручную:

python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py

6. После запуска в терминале появится адрес вида:

http://localhost:8501

Откройте этот адрес в браузере.

7. В приложении можно:

- загрузить изображение;
- выбрать модель;
- настроить порог confidence;
- запустить детекцию;
- посмотреть результат с рамками;
- сохранить историю запусков;
- сформировать PDF-отчёт.

8. Если приложение не находит модели:

Проверьте, что файлы весов находятся в папке weights/.

Ожидаемые имена файлов:

yolov8_binary_best.pt
yolov5_binary_best.pt
faster_rcnn_binary_best.pt
yolov10_binary_best.pt
retinanet_binary_best.pt

9. Если возникла ошибка с установкой torch:

Установите PyTorch вручную с официального сайта:

https://pytorch.org/get-started/locally/

После этого снова выполните:

pip install -r requirements.txt
streamlit run app.py

10. Если приложение не запускается из-за путей:

Проверьте, что в файле app.py не осталось абсолютных путей Google Colab вида:

/content/drive/MyDrive/hardhat_practice

В локальной версии приложение должно работать из текущей папки hardhat_local_run.
