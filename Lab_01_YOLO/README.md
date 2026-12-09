# Детекция объектов YOLO и оптимизация

## Данные и метод

Ноутбук автоматически загружает `yolo11n.pt`, COCO128 (изображения калибровки), архив разметки COCO и 64 фото из COCO val2017 и видео `vtest.avi` из репозитория OpenCV. В автономном режиме заранее положите `coco2017labels.zip`, `coco128.zip` и `vtest.avi` в папку `datasets/yolo`, а `yolo11n.pt` в `models`. Локальные копии моделей включены в архив. Пакеты `onnx` и `onnxruntime` выполняют экспорт и статическое квантование свёрток QDQ S8S8.

В разделе 2 `model_input` выполняет letterbox-преобразование. В разделе 3 `detect` переводит координаты в исходный кадр и выполняет NMS. В разделе 4 `forward` работает с одинаковым видео для всех вариантов. В разделе 5 COCOeval оценивает AP на размеченных фото. Основные величины — IoU = площадь пересечения / площадь объединения, FPS = кадры / время, q = round(x/s) + z с обрезанием по диапазону INT8. YOLO11n выбран как компактный предобученный детектор COCO. Размер 416 × 416 используется для сравнения форматов при неизменной форме входа.

Файлы `metrics.csv` и `comparison.png` содержат сравнение. Для защиты сопоставьте отдельно размеры двух ONNX-файлов и их FPS. AP на 64 изображениях описывает только эту выборку. Выбор исходного видео, числа кадров и оборудования указан в ноутбуке. Видео с рамками сохранено в `results/annotated.mp4`.

## Запуск

Выполняйте команды из каталога этой лабораторной. Проверенная версия Python — 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

В Jupyter откройте ноутбук и выберите **Restart Kernel and Run All Cells**. В PyCharm выберите интерпретатор `.venv/bin/python` для локального Jupyter-сервера. Для быстрой проверки запустите сервер командой `LAB_MODE=smoke python -m jupyterlab`. Результаты быстрой проверки сохраняются в подкаталогах `smoke`. Обычный запуск использует режим `full`.

Ноутбук ищет данные в общей папке `Deep_Learning_Labs/datasets` или в локальной папке `datasets`, если лабораторная распакована отдельно. Пути вычисляются относительно рабочего каталога ноутбука.

## Дополнительно. C++ на Apple Silicon

Используется [ONNX Runtime SDK 1.23.2 для macOS arm64](https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-osx-arm64-1.23.2.tgz). Распакуйте SDK рядом с каталогом лабораторной или укажите его путь в переменной `ORT_SDK`. Программа принимает простое RGB-изображение PPM P6 и выводит CSV с индексами классов COCO с нуля, оценками и координатами исходного изображения. Запускайте команды из каталога лабораторной после активации её окружения.

```bash
ORT_SDK="../onnxruntime-osx-arm64-1.23.2"
clang++ -O3 -std=c++20 -Wall -Wextra -I "$ORT_SDK/include" yolo_cpp.cpp \
  -L "$ORT_SDK/lib" -Wl,-rpath,"$(cd "$ORT_SDK/lib" && pwd)" -lonnxruntime -o yolo_cpp
python -c 'from PIL import Image; Image.open("frame.jpg").convert("RGB").save("frame.ppm")'
./yolo_cpp models/yolo11n_int8.onnx frame.ppm
```

В качестве `frame.jpg` можно взять собственный кадр или фото COCO из каталога данных. Проведена сверка обеих версий ONNX на восьми фото с результатами Python. Сводка в `results/cpp_verification.csv`.
