# GitHub Pages

Ожидаемый адрес — `https://wiseakk.github.io/AeroVision/`. Сайт статический. Скрипт копирует только перечисленные в нём изображения, опубликованные агрегаты, стили и JavaScript. Пути внутри сайта относительные. Английская версия находится в `en/`.

## Локальная проверка под префиксом

```bash
.venv/bin/python -m scripts.research_snapshot
.venv/bin/python -m scripts.build_site exports/pages-preview/AeroVision
.venv/bin/python -m http.server 8768 --bind 127.0.0.1 --directory exports/pages-preview
```

Откройте `http://127.0.0.1:8768/AeroVision/` и `/AeroVision/en/`. Смена выборки и метрики использует тот же JSON, что и Studio.

## Настройка публикации

В репозитории AeroVision откройте **Settings → Pages → Build and deployment → Source → GitHub Actions**. Затем запустите **Actions → AeroVision Pages → Run workflow** для `main`, если запуск сам не появился после push. Убедитесь, что job `publish` успешен и публичный URL возвращает обе страницы. [Руководство GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
