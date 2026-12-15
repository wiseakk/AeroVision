# Проверка AeroVision 0.8.0

15 декабря 2026 года. Целевые клиентские системы — Windows 10 и 11 x64. [Windows CI](https://github.com/wiseakk/AeroVision/actions/workflows/windows.yml) работает на Microsoft Windows Server 2022 x64. Результаты CI относятся к этому образу.

## Релизный тег v0.8.0

[Прогон 49640039109](https://github.com/wiseakk/AeroVision/actions/runs/49640039109) для [43c6f1b](https://github.com/wiseakk/AeroVision/commit/43c6f1b2a6ccbe2b1ede56371cc4f1eabe8a608f) завершён успешно. Повторены тесты, проверка извлечённого архива и цикл установки и удаления. SHA-256 файлов, скачанных из Actions, совпали с журналом сборки. После распаковки проверены 75 записей манифеста Windows и 76 записей Linux. Оба архива содержат три ONNX-модели. [Контрольные суммы выпуска](https://github.com/wiseakk/AeroVision/releases/download/v0.8.0/SHA256SUMS.txt).

| Файл | Байт |
|---|---:|
| Windows CPU Portable ZIP | 118 783 082 |
| Windows Setup EXE | 104 663 588 |
| Linux CPU Portable tar.gz | 169 560 565 |

## Windows

[Первый прогон](https://github.com/wiseakk/AeroVision/actions/runs/49638556458) выявил ошибку кэша словаря при перезаписи YAML с тем же размером и временем изменения. Исправление `7fbeb21` использует содержимое словаря. [Повторная сборка](https://github.com/wiseakk/AeroVision/actions/runs/49638942297) прошла полный цикл. Для выпуска дополнительно исключены примеры ONNX Runtime, неиспользуемые каскады OpenCV, тесты NumPy и служебные EXE из колёс.

| Проверка | Результат |
|---|---|
| unittest, 70 тестов | 59 PASS, 11 SKIP, 0 FAIL. Пропущены 9 тестов V4L2, один с датасетом карточек, один с PyTorch |
| ZIP, папка «Учебный стенд», кириллица и пробелы в TEMP | PASS |
| Без Python в PATH, с проверкой загруженной DLL из runtime | PASS |
| Без провайдера CUDA, CPU-инференс YOLOX, PP-OCRv5, CNN + BiGRU | PASS |
| Ограничение исходящей сети EXE до loopback правилом Windows Firewall | PASS |
| HTTP, статика, загрузка Studio в Edge headless, версия в DOM | PASS |
| Лаборатория, синтетические PNG и AVI, FPV replay, список исследований и сводка JSON | PASS |
| Benchmark, CSV, JSON, история SQLite после перезапуска | PASS |
| Enter, выход с кодом 0, отсутствие дочерних процессов и закрытие порта | PASS |
| Setup, установка в выбранную папку, повторный запуск тестов, удаление | PASS |
| Перенумерация, потеря и освобождение DirectShow | PASS на имитации |
| Приёмник 534d:0021, EWRF OTG, Геоскан Pioneer FPV | NOT RUN |
| Чистые клиентские Windows 10 и 11 без установленного Python, ручной двойной щелчок, запуск системного браузера по умолчанию | NOT RUN |
| Windows CUDA | NOT RUN |

Автотест запускает EXE с `--no-browser` и открывает Edge отдельно. На runner установлен Python сборочной среды. Правило сети применяется только к Portable EXE на одноразовом runner. Физическое отключение сети всего компьютера не проверялось.

## Linux

CachyOS x86_64, CPython 3.14.10. В рабочем каталоге прошли 69 из 70 тестов, один тест требует PyTorch. В отдельном окружении обучения все пять тестов `test_ocr_training.py` прошли. В чистой копии из Git без локальных данных прошли 68 из 70 тестов, пропущены PyTorch и карточка из датасета. Команды `scripts/install.sh` и `scripts/run.sh` проверены в папке с кириллицей и пробелами. HTTP 200 и штатный выход по SIGINT с кодом 0.

Распакованный Linux CPU Portable прошёл обработку PNG и AVI, проверку лаборатории, трёх моделей, FPV replay, исследований, экспорта и повторного запуска. Автоматическое открытие в Chromium headless через фоновую команду `BROWSER` проверено по версии в DOM. При заданной вручную синхронной команде `BROWSER`, ожидающей завершения процесса, загрузка страницы зависает до выхода из браузера. Для этого случая используйте `./AeroVision.sh --no-browser`. Другие дистрибутивы и физическое оборудование — NOT RUN.

## Воспроизведение

- Для Windows запустите `Windows CPU Portable` через Actions или отправьте релизный тег. Журналы находятся в `windows-test-report`, файлы сборки в `Windows-x64-CPU`.
- На Linux после установки выполните `.venv/bin/python -m unittest discover -s tests -v`. Для сборки и проверки локального архива выполните `./scripts/linux_portable.sh`.
- Для сверки собственной модели SHA-256 файла `compact-ocr.onnx` равен `ec13430b6e045ed92012370324b8258a26d7ff36f08dcfaa943ac73ee30a60bb`. Совпадение проверено с тремя локальными архивами, метаданными и калибровкой.
