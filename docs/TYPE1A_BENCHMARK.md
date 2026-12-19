# Type 1A synthetic offline evaluation

Run from the checkout root with the pinned CPU requirements and the assets from
`scripts/fetch_models.sh` (the benchmark itself works offline):

```bash
python -m scripts.type1a_benchmark --split tuning --models ./models
python -m scripts.type1a_benchmark --split heldout --models ./models > result.json
```

Use only **tuning** (120 positives / 60 negatives) when changing thresholds,
rules or geometry. Freeze code before opening **heldout** (480 / 240).
The two splits use independent fixed RNG seeds and disjoint rendered serial
numbers (even vs. odd). Treat the held-out results as a comparison set, not as
a training dataset. Start a newly seeded study if using its results to tune.

Each positive group has the same number of examples: clear, small, perspective,
low light with noise, directional blur, and local glare. Card typography,
stroke, location, colors and two-/three-digit region fields also vary.
Negative groups include blank backgrounds, non-plate signs, single-line
placards and compact placards with the two lines switched. These are synthetic
classroom placards, not frames from actual plates, cameras, or flights; the
scores must not be used to claim real-world accuracy.

The JSON records the source commit, model hashes, runtime versions and a
fixture hash over pixels, labels, box coordinates and oracle pixels. Compare
only matching fixture hashes and intended model/configuration. It reports
counts and explicit numerator/denominator for:

- **Geometry:** a standalone 1A geometry candidate overlaps the expected box
  at IoU ≥ 0.5. This is measured independently of neural confirmation.
- **Pipeline localization:** any returned observation overlaps the box
  at IoU ≥ 0.5, even if its OCR was rejected.
- **Oracle OCR:** direct Type 1A OCR on a crop rectified with the true synthetic
  corners after degrading the frame. It still sees the scene's lost detail.
  Report exact over all positives and wrong over accepted oracle reads.
- **End to end:** a matched observation has an exact accepted label, over all
  positives. A positive frame that also produces a different accepted string,
  or an accepted string off-target, contributes to wrong accepts as well.
- **Wrong accepts:** positive frames with at least one such wrong acceptance,
  divided by all positives and separately by accepted positive frames. Raw
  accepted observation counts are retained. For negatives, count any accepted
  observation as a false acceptance divided by all negative frames, not by
  positives or all frames.

Geometry and YOLOX are run separately by default. Optional `--detectors`
restricts modes or adds hybrid. `Enhance` is disabled, CPU forced, and the same
pipeline defaults are used for each revision. Reported latencies are pipeline
only, include cold-start samples, and are not measurements of video/UI latency.

## Сравнение Alpha 1 и Alpha 2

Linux x64 CPU, OpenCV 4.13.0 / ONNX Runtime 1.30.0. Один и тот же seed
`814730`, одинаковые SHA-256 моделей и набора
`ee77a0dff4ce831274af4b192d18a1abc00f8016a9c1a4559a8d079cd0187664`.
Сравнивались исходники Alpha 1 `63b5c20` с добавленным измерителем и те
же модели с изменённым OCR Alpha 2. Счётчики во всех группах совпали.

| Путь | Детекция IoU≥0,5 | OCR на эталонной вырезке | Верно на полном кадре | Ошибок среди принятых положительных | Принятые негативы |
|---|---:|---:|---:|---:|---:|
| Геометрия | 395/480 | 370/480 | 306/480 | 0/306 | 0/240 |
| YOLOX | 448/480 | 370/480 | 347/480 | 1/348 | 0/240 |

Каждая из шести положительных групп содержит 80 примеров:
чистый кадр, маленькая карточка, перспектива, низкая освещённость,
смаз, блики. На низкой освещённости геометрия нашла 0/80 карточек,
хотя OCR на эталонной вырезке прочитал 60/80. YOLOX на той же группе
нашёл 79/80 и прочитал 57/80; там же одна ошибочная принятая строка.
Негативы: по 60 пустых сцен, посторонних вывесок, однострочных знаков
и карточек с переставленными строками. Однострочный знак считается
отрицательным только для пути чтения формата 1А.

### Три отказа из малой выборки Alpha 1

- **E294…:** OCR теряет одну из двух букв. На полном кадре разделение и
  подтверждение отдельно прочитанных символов пока недостаточны; отказ оставлен.
- **X527…:** одна буква пропала из нижнего ряда. Повторное чтение двух
  раздельных букв восстанавливает правильный текст на эталонной
  вырезке. На полном кадре пробела для уверенного разделения не хватает.
- **O285…:** модель уверенно читает начальную «O» как «0». Автоматической
  подстановки нет, пример остаётся отклонённым.

Малая выборка: вырезки **5/8 → 6/8**, полные кадры **5/8 → 5/8**;
новых ошибочных принятий нет. Порог не снижен: повторная проверка
требует видимой границы региона, двух раздельных знаков и согласия
с уверенно прочитанной частью исходного результата. Большой синтетический
набор не выделяет этот разделитель как отдельную ось вариации.
Равенство метрик на нём не доказывает прирост OCR и не описывает
качество настоящих кадров с USB-оборудования.
