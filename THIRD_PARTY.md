# Сторонние компоненты AeroVision

Скрипт [fetch_models.sh](scripts/fetch_models.sh) фиксирует ревизии и SHA-256 каждого файла. Файлы лицензии и уведомления YOLOX загружаются рядом с весами. Для Python зафиксированы версии в [requirements](requirements/). Оригинальные лицензионные файлы библиотек входят в их пакеты.

## Модели

| Компонент | Происхождение и лицензия | Назначение |
|---|---|---|
| `plate_yolox_tiny_640.onnx` | [Faisal Thaheem, open-lpr-models](https://huggingface.co/faisalthaheem/open-lpr-models/tree/aed0df35ec2891c5a90437041ebeadb592cc516b), Apache-2.0. Основан на [YOLOX от Megvii](https://github.com/Megvii-BaseDetection/YOLOX), Apache-2.0. | Детектор одной категории `plate`. Авторы описывают предварительное обучение на COCO, дообучение на Simanno и псевдоразмеченных изображениях сообщества. Исходные фотографии сообщества не опубликованы. Используется опубликованный ONNX-файл. |
| `eslav.onnx`, `eslav.yml` | [PaddlePaddle, eslav_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/tree/9a32171fc5718746875e1a261818884517975013), Apache-2.0 по карточке модели. [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), Apache-2.0. | Официальный ONNX-экспорт OCR восточнославянских языков, включая русский. YAML содержит алфавит и параметры. Декодирование CTC выполняет AeroVision. |

Рассматривались варианты Ultralytics YOLO, YOLOX и OCR Tesseract. Выбраны опубликованные веса YOLOX с явно указанной Apache-2.0 и официальный экспорт PaddleOCR. Оба этапа используют один ONNX Runtime. На тестовой синтетике проверены форматы с двухзначным и трёхзначным регионом. [Лицензирование Ultralytics](https://www.ultralytics.com/license), [Tesseract OCR](https://github.com/tesseract-ocr/tesseract), [поддерживаемые языки PP-OCRv5](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.en.md).

## Библиотеки и инструменты

| Компоненты | Лицензия и источник |
|---|---|
| OpenCV, opencv-python-headless | Apache-2.0. [OpenCV](https://github.com/opencv/opencv), [дистрибутив PyPI](https://github.com/opencv/opencv-python). Официальное колесо включает FFmpeg по LGPL-2.1-or-later и другие компоненты. См. `LICENSE-3RD-PARTY.txt` в установленном колесе. Симулятор использует встроенные шрифты Hershey из OpenCV. |
| NumPy | BSD-3-Clause, зависимости колеса с собственными уведомлениями. [NumPy Developers](https://github.com/numpy/numpy). |
| ONNX Runtime, ONNX Runtime GPU | MIT, [Microsoft](https://github.com/microsoft/onnxruntime). Используется официальный CPU или CUDA wheel. |
| CUDA Runtime, cuBLAS, cuFFT, cuRAND, NVRTC, nvJitLink, cuDNN | [NVIDIA CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html), [NVIDIA cuDNN SLA](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/sla.html). Точные пакеты NVIDIA на PyPI перечислены в [cuda.txt](requirements/cuda.txt). Драйвер устанавливается на хосте. |
| FastAPI, annotated-doc | MIT. [FastAPI](https://github.com/fastapi/fastapi), [annotated-doc](https://github.com/fastapi/annotated-doc). |
| Starlette, Uvicorn, Click, HTTPX, HTTPCore | BSD-3-Clause. [Starlette](https://github.com/Kludex/starlette), [Uvicorn](https://github.com/Kludex/uvicorn), [Click](https://github.com/pallets/click), [HTTPX](https://github.com/encode/httpx), [HTTPCore](https://github.com/encode/httpcore). HTTPX и HTTPCore используются тестами. |
| AnyIO, h11 | MIT. [AnyIO](https://github.com/agronholm/anyio), [h11](https://github.com/python-hyper/h11). |
| Pydantic, pydantic-core, annotated-types, typing-inspection | MIT. [Pydantic](https://github.com/pydantic/pydantic), [annotated-types](https://github.com/annotated-types/annotated-types), [typing-inspection](https://github.com/pydantic/typing-inspection). |
| typing-extensions | PSF-2.0, [Python](https://github.com/python/typing_extensions). |
| FlatBuffers, protobuf | Apache-2.0 и BSD-3-Clause соответственно. [FlatBuffers](https://github.com/google/flatbuffers), [Protocol Buffers](https://github.com/protocolbuffers/protobuf). |
| packaging | Apache-2.0 или BSD-2-Clause, [PyPA](https://github.com/pypa/packaging). |
| idna, certifi | BSD-3-Clause и MPL-2.0 соответственно. [idna](https://github.com/kjd/idna), [certifi](https://github.com/certifi/python-certifi). |
| PyYAML, psutil | MIT и BSD-3-Clause соответственно. [PyYAML](https://github.com/yaml/pyyaml), [psutil](https://github.com/giampaolo/psutil). |
| CPython, SQLite | PSF-2.0 для CPython, public domain для SQLite. [CPython](https://github.com/python/cpython), [SQLite](https://sqlite.org/copyright.html). |
| uv, curl | MIT или Apache-2.0 для uv, curl license для curl. [Astral](https://github.com/astral-sh/uv), [curl](https://curl.se/docs/copyright.html). |
| Linux V4L2 | Системный интерфейс Linux. [Документация ядра](https://www.kernel.org/doc/html/latest/userspace-api/media/v4l/vidioc-querycap.html). |
| librsvg, DejaVu Sans, DejaVu Sans Mono | Генерация независимых цифровых сцен и печатной карточки. librsvg распространяется по LGPL и вызывается как системная программа. DejaVu сохраняет лицензию Bitstream Vera и уведомления авторов глифов. [GNOME librsvg](https://gnome.pages.gitlab.gnome.org/librsvg/), [DejaVu Fonts](https://github.com/dejavu-fonts/dejavu-fonts/blob/master/LICENSE). |
