# VAE для сжатия изображений

## Данные и метод

Используется [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) из [зеркала flwrlabs](https://huggingface.co/datasets/flwrlabs/celeba). Ноутбук загружает первый Parquet из официальных train и valid. При ручной загрузке положите `train-00000-of-00019.parquet` как `datasets/celeba/train.parquet`, а `valid-00000-of-00003.parquet` как `datasets/celeba/valid.parquet`. LPIPS автоматически кэширует предобученные веса SqueezeNet. PNG после ресайза создаются на диске. Основной опыт использует 4000 train, 192 validation, 10 эпох, Adam с LR 0,001, глобальный порог 2, латент 192 и четыре шага квантования.

В разделе 2 `VAE.encode` выдаёт μ и log σ². `VAE.forward` реализует репараметризацию z = μ + σ ε и округление со straight-through. `rate_proxy` оценивает скорость по массе нормального априора, а `compute_loss` объединяет MSE, MS-SSIM, LPIPS, BPP-прокси и KL. В разделе 3 `training_checkpoint.pt` сохраняет модель и Adam. Раздел 4 записывает int16-латент, сжатый zlib. `read_latent` читает файл и возвращает вход декодера. Артефакты `results/bitstreams` читаются декодером из файла `models/vae.pt`. Графики используют реальные размеры файлов вместе с заголовками.

На Apple Silicon по умолчанию используется MPS, если пробный прямой и обратный шаг прошли. `LAB_DEVICE=cpu` принудительно выбирает CPU. `LAB_RESUME=1 LAB_EPOCHS=15` продолжит основной запуск из последней контрольной точки при прежнем устройстве и размере батча. Для стандартного повторного запуска переменную `LAB_RESUME` можно оставить незаданной.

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
