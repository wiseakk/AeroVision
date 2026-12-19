# AeroVision

**[Скачать AeroVision 1.0 RC 1](https://github.com/wiseakk/AeroVision/releases/tag/v1.0.0-rc.1)** · [Инструкция](docs/RELEASE_RC1.md) · [Методика и результаты](docs/ACCURACY_RC.md)

На независимой синтетической выборке CPU полностью прочитано 579/600 (96,50%) однострочных и 591/600 (98,50%) двухстрочных номеров. На 600 негативных кадрах получен один ложный ответ. Испытания реального FPV не проводились.

**Предыдущий предрелиз · [AeroVision 0.9 Alpha 3](docs/RELEASE_ALPHA3.md)** · [Главный экран](docs/screenshots/alpha3-start.png) · [Фото](docs/screenshots/alpha3-photo.png) · [Видео](docs/screenshots/alpha3-video.png)

## Скачать AeroVision

**[Скачать для Windows x64 · CPU Portable ZIP](https://github.com/wiseakk/AeroVision/releases/download/v0.8.0/AeroVision-0.8-Windows-x64-CPU-Portable.zip)** · [Установщик Windows](https://github.com/wiseakk/AeroVision/releases/download/v0.8.0/AeroVision-0.8-Windows-x64-Setup.exe) · [Установка Linux](#linux) · [Все релизы](https://github.com/wiseakk/AeroVision/releases) · [Документация](docs/WINDOWS.md)

1. Скачайте ZIP для Windows 10 или 11 x64.
2. Распакуйте его в любую папку.
3. Откройте **AeroVision.exe**.
4. Дождитесь открытия Studio в браузере.

Для остановки нажмите **Enter** в окне приложения. Python, отдельная видеокарта и интернет для обработки не требуются. Модели включены. [Контрольные суммы](https://github.com/wiseakk/AeroVision/releases/download/v0.8.0/SHA256SUMS.txt) · [Что проверено](docs/WINDOWS_TESTS.md)

[Read in English](README.en.md) · [Инструкция первого запуска](docs/FPV_FIRST_RUN.md) · [Исследовательские отчёты](#результаты)

AeroVision — локальная лаборатория для исследования распознавания автомобильных регистрационных знаков на согласованных учебных сценах. Она связывает захват, моделирование аналоговых помех, распознавание текста и воспроизводимые измерения. Для большинства сценариев достаточно телефона с учебными макетами или синтетического видео. Аппаратные испытания FPV имеют статус **NOT RUN**.

![FPV-монитор Studio на учебном AVI](docs/screenshots/aerovision-07-fpv.png)

## Возможности Studio

- **FPV-монитор** показывает учебный AVI или сигнал USB через DirectShow на Windows и V4L2 на Linux. Интервалы измеряются по кадрам, аппаратные пропуски показываются только при наличии номеров пакетов. Весов для просмотра не требуется.
- **Распознавание** обрабатывает изображения и видео, показывает вырезки, причины отказа, контроль формата и согласование последовательных кадров.
- **Лаборатория** создаёт искусственные сцены и помехи, сравнивает PP-OCRv5 и экспериментальную CNN + BiGRU на одинаковых вырезках и экспортирует JSON.
- **Исследования** объединяют результаты по зафиксированным выборкам, графики обучения и калибровки, запуск benchmark и CSV/JSON.
- **Физические испытания** дают печатный лист, локальную разметку и манифест с SHA-256 для согласованных макетов.

[Обзор](docs/screenshots/aerovision-07-overview.png) · [Распознавание](docs/screenshots/aerovision-07-recognition.png) · [Лаборатория](docs/screenshots/aerovision-07-laboratory.png) · [Исследования](docs/screenshots/aerovision-07-research.png) · [Физические испытания](docs/screenshots/aerovision-07-physical.png) · [Настройки](docs/screenshots/aerovision-07-settings.png)

## Архитектура

```mermaid
flowchart LR
    A["DirectShow, V4L2 или локальный файл"] --> B["Источники кадров"]
    B --> C["Тайминги и JPEG-превью"]
    B --> D["YOLOX и Enhance"]
    D --> E["PP-OCRv5 и проверка формата"]
    E --> F["Исходные вырезки и отчёт"]
    G["Синтетика и размеченные макеты"] --> H["Лабораторное сравнение OCR"]
    H --> I["Эксперименты, CSV и JSON"]
```

Экспериментальная модель — свёрточный экстрактор и двунаправленная GRU с CTC, **152 815 обучаемых параметров**. Веса обучены в проекте на 10 240 синтетических карточках, экспортированы в ONNX и работают через ONNX Runtime. CNN, GRU и CTC — известные методы. Штатный OCR остаётся PP-OCRv5. [Архитектура проекта](docs/ARCHITECTURE.md) · [Обучение и ONNX](docs/OCR_TRAINING.md)

## Результаты

### Final 0.3 · CPU, 240 положительных и 96 отрицательных карточек

| Модель | Точные принятые | CER до проверки | Ошибочно принято |
|---|---:|---:|---:|
| PP-OCRv5 eslav | 121/240 | 8,77% | 24 |
| CCT-XS v2 | 16/240 | 28,04% | 3 |
| Tesseract LSTM | 2/240 | 59,90% | 0 |

### Закрытые тесты 0.4 · CPU

| Выборка | Точные PP-OCRv5 → CNN + BiGRU | CER до проверки | Ошибочно принято |
|---|---:|---:|---:|
| Знакомые шрифты | 176 → 266 из 384 | 11,06% → 5,02% | 36 → 81 |
| Шрифты вне обучения | 162 → 200 из 384 | 12,71% → 10,02% | 28 → 126 |

Калибровка 0.5 снизила ECE компактной модели на новой выборке незнакомых шрифтов с 35,46% до 10,65%. При охвате 30% на той же выборке доля ошибок составила 20,37% у компактной модели и 9,72% у PP-OCRv5. Перенос калибровки на физический сигнал предстоит измерить. [Сравнение 0.3](docs/OCR_RESEARCH.md) · [Обучение 0.4](docs/OCR_TRAINING.md) · [Калибровка 0.5](docs/OCR_VALIDATION.md) · [Сводка JSON](docs/validation/research-center.json)

<a id="linux"></a>

## Установка и запуск на Linux

[Linux x64 CPU Portable](https://github.com/wiseakk/AeroVision/releases/download/v0.8.0/AeroVision-0.8-Linux-x64-CPU-Portable.tar.gz) проверен на CachyOS с glibc. Распакуйте tar.gz и выполните `./AeroVision.sh` из папки AeroVision. Для остановки нажмите Enter. Результаты находятся в `~/.local/share/AeroVision/data` или в `$XDG_DATA_HOME/AeroVision/data`.

Если в Linux переменная `BROWSER` задаёт команду, которая ждёт закрытия браузера, запустите `./AeroVision.sh --no-browser` и откройте указанный адрес вручную.

### Запуск из исходного кода

Проверенная среда — CachyOS / Arch Linux x86‑64, CPython 3.14.10. Базовый вариант работает на CPU. Для CUDA нужен подходящий драйвер NVIDIA. Физический FPV-приёмник и учётная запись не требуются. Модели загружаются отдельно и сверяются по SHA-256.

```bash
git clone https://github.com/wiseakk/AeroVision.git
cd AeroVision
./scripts/install.sh
./scripts/run.sh
```

Откройте `http://127.0.0.1:8765`. Для установки CUDA используйте `./scripts/install.sh --cuda`. Для мониторинга без весов доступно `./scripts/install.sh --without-models`. Для включения экспериментальной модели в новой копии проекта выполните `mkdir -p exports/ocr-training && cp -n packaging/windows/ocr/compact-ocr.* exports/ocr-training/`. [Первый аппаратный запуск и архивирование](docs/FPV_FIRST_RUN.md)

## Контролируемые испытания и статус

Фотографируйте согласованные печатные макеты. В комплекте есть 8 искусственных комбинаций, 4 отрицательных образца и план съёмки с разными условиями. Studio по умолчанию слушает loopback. Финальный аудит проверил общую блокировку захвата, отмену HTTP и 30-минутную программную нагрузку. [Печатный лист](docs/validation/physical-cards.pdf) · [Протокол макетов](docs/PHYSICAL_TEST.md) · [Аудит](docs/STABILITY_AUDIT.md)

[Источники моделей, сторонние библиотеки и лицензии](THIRD_PARTY.md) · [Ход ночной сессии](docs/NIGHTLY_PROGRESS.md)

Часовой программный прогон и итог 0.7 доступны отдельно. [Ночной отчёт](docs/NIGHTLY_REPORT.md) · [Графики нагрузки](docs/figures/nightly-stability.png) · [Двуязычный сайт](https://wiseakk.github.io/AeroVision/)
