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

## OCR Research 0.3

Эти компоненты используются только исследовательскими скриптами. Рабочий PP-OCRv5 eslav описан в таблице выше. Ревизии и SHA-256 всех OCR-файлов закреплены в [assets.json](research/ocr/assets.json).

| Компонент | Источник и лицензия |
|---|---|
| CCT-XS v2 Global | Авторские ONNX и YAML из [релиза arg-plates](https://github.com/ankandrew/fast-plate-ocr/releases/tag/arg-plates), MIT для кода и весов по [уточнению автора](https://github.com/ankandrew/fast-plate-ocr/issues/98). Автор fast-plate-ocr — ankandrew. Исследование получает только веса и конфигурацию. Перечень регионов в конфигурации не включает Россию. |
| Tesseract OCR 5.5.4 и tessdata_best eng | Apache-2.0. [Движок Tesseract](https://github.com/tesseract-ocr/tesseract/tree/5.5.4), [английские веса tessdata_best на ревизии 9ddc24e](https://github.com/tesseract-ocr/tessdata_best/tree/9ddc24e750eec0994223a9edc3fcb434a2244f3b). Используется системная libtesseract с её зависимостью Leptonica. [Руководство Tesseract](https://tesseract-ocr.github.io/tessdoc/) |
| Liberation Sans и Noto Sans | SIL Open Font License 1.1. [Liberation Fonts](https://github.com/liberationfonts/liberation-fonts/blob/main/LICENSE), [Noto Fonts](https://github.com/notofonts/latin-greek-cyrillic/blob/main/OFL.txt). Две гарнитуры DejaVu с исходным авторством указаны выше. |
| Matplotlib 3.10.8 | Лицензия Matplotlib Development Team на основе PSF. [Авторство и лицензия](https://matplotlib.org/stable/project/license.html). Зависимости и версии выделены в [research.txt](requirements/research.txt), их оригинальные уведомления поставляются в колёсах. |

## OCR Training 0.4

| Компонент | Источник и лицензия |
|---|---|
| PyTorch 2.15.0+cu132 | [PyTorch Contributors](https://github.com/pytorch/pytorch/blob/v2.15.0/LICENSE), BSD-3-Clause для основной части. Колесо включает компоненты с отдельными уведомлениями, перечисленными в его метаданных. |
| ONNX 1.23.2, ONNX IR 1.2.0, ONNX Script 0.7.2 | [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) и [ONNX IR](https://github.com/onnx/ir-py) — Apache-2.0. [ONNX Script](https://github.com/microsoft/onnxscript) — MIT. |
| CUDA 13.2 и cuDNN 9.26 | Для обучения используются закреплённые колёса NVIDIA из [train.txt](requirements/train.txt) и установленный системный драйвер. [NVIDIA CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html) · [NVIDIA cuDNN SLA](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/sla.html). |
| Liberation Mono и Noto Serif | SIL Open Font License 1.1 для ранее атрибутированных семейств. Использованы в выборе новых шрифтов. SHA-256 конкретных файлов приведены в [dataset-lock.json](research/ocr_training/dataset-lock.json). |

## AeroVision 0.5 Research

Локальный инструмент разметки использует Pillow 13.0.0 из существующих исследовательских зависимостей для чтения JPEG/PNG и нормализации ориентации EXIF. Авторы Pillow — Jeffrey «Alex» Clark и участники проекта. Репозиторий Pillow называет лицензию MIT-CMU и сохраняет авторские уведомления PIL. [Лицензия Pillow 13.0.0](https://github.com/python-pillow/Pillow/blob/13.0.0/LICENSE)
| Методы OCR | CTC по [Graves et al.](https://www.cs.toronto.edu/~graves/icml_2006.pdf), схема CNN + рекуррентный блок по мотивам [Shi, Bai и Yao](https://arxiv.org/abs/1507.05717), вариант последовательностных свёрток сопоставлен с подходом [Bai, Kolter и Koltun](https://arxiv.org/abs/1803.01271). Экспериментальная реализация и обученные веса AeroVision содержат локальную конфигурацию и собственный синтетический корпус. |

## Windows CPU Portable 0.8

- [Встроенный CPython 3.14.10](https://www.python.org/ftp/python/3.14.10/) поставляется с лицензией в `runtime/LICENSE.txt`. Системные библиотеки C++ из [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files/) устанавливаются только в каталог приложения. DirectShow входит в Windows.
- [cv2-enumerate-cameras 1.4.0](https://pypi.org/project/cv2-enumerate-cameras/1.4.0/) распространяется по MIT, [Colorama](https://github.com/tartley/colorama) по BSD-3-Clause. Состав колёс и хеши зафиксированы в `requirements/windows.txt`. Тексты лицензий поставляются в `runtime/Lib`, включая каталоги `*.dist-info`, `onnxruntime` и `cv2`.
- Windows DLL FFmpeg 4.4.6 динамически загружается из `runtime/Lib/cv2`. Лицензия LGPL-2.1 приведена в `LICENSE-3RD-PARTY.txt` рядом с DLL. [Исходники FFmpeg](https://github.com/FFmpeg/FFmpeg/tree/n4.4.6), [ревизии и сценарии сборки плагина OpenCV](https://github.com/opencv/opencv_3rdparty/tree/d82ad9a54a7b42a1648a9cae8fed5c2f20ea396c/ffmpeg). Допускается замена библиотеки совместимой сборкой.
- Веса YOLOX и PaddlePaddle и словарь включены без изменений. Текст Apache-2.0 в `app/models/YOLOX-LICENSE.txt` также применим к PaddleOCR и FlatBuffers. Уведомления для детектора находятся в `app/models/YOLOX-NOTICE.txt`. Собственный экспорт CNN + BiGRU и метаданные хранятся в `app/exports/ocr-training`.

## Linux CPU Portable 0.8

Сборка использует [python-build-standalone](https://github.com/astral-sh/python-build-standalone), CPython 3.14.10 для glibc и колёса из `requirements/cpu.txt`. Лицензия CPython и уведомления библиотек сохраняются в `runtime/lib/python3.14` и `site-packages`. В дистрибутив OpenCV для Linux входит динамически связанный [FFmpeg 8.0.1](https://github.com/FFmpeg/FFmpeg/tree/n8.0.1). Лицензия LGPL-2.1 приведена в `cv2/LICENSE-3RD-PARTY.txt`. Исходные материалы FFmpeg для обеих платформ доступны рядом с приложением в [Releases](https://github.com/wiseakk/AeroVision/releases/tag/v0.8.0).
