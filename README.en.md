# AeroVision

[1.0 RC 1 guide](docs/RELEASE_RC1.md) · [Synthetic CPU evaluation](docs/ACCURACY_RC.md) · Physical FPV remains untested.

**Published pre-release · [AeroVision 0.9 Alpha 3 guide (Russian)](docs/RELEASE_ALPHA3.md)** · [Home](docs/screenshots/alpha3-start.png) · [Photo](docs/screenshots/alpha3-photo.png) · [Video](docs/screenshots/alpha3-video.png)

**Local OCR research for analog FPV.**

[Русская документация](README.md) · [First receiver run](docs/FPV_FIRST_RUN.md) · [Research data](docs/validation/research-center.json)

AeroVision is a local workstation for studying license plate text recognition in controlled teaching scenes with analog video interference. It connects acquisition, signal simulation, OCR and reproducible evaluation. **Physical FPV tests are NOT RUN.**

![Studio measurements on a synthetic AVI](docs/screenshots/aerovision-07-fpv.png)

## Studio and architecture

V4L2 and local files feed a model-independent FPV monitor. The recognition pipeline uses YOLOX, optional enhancement, PP-OCRv5 and format validation. The research lab compares both OCR models on identical crops, exports results and uses annotated teaching props. Studio also exposes benchmark history and saved reliability diagrams.

The experimental CNN + BiGRU has **152,815 trainable parameters**, trained on 10,240 synthetic cards and exported to ONNX. The project trained its own weights using established CNN, GRU and CTC techniques. Production recognition uses PP-OCRv5. [Architecture](docs/ARCHITECTURE.md) · [Model training](docs/OCR_TRAINING.md) · [Studio lab](docs/screenshots/aerovision-07-laboratory.png) · [Research center](docs/screenshots/aerovision-07-research.png)

## Measured results

The fixed 0.3 Final CPU set contained 240 positive and 96 negative cards. PP-OCRv5, CCT-XS v2 and Tesseract LSTM produced 121, 16 and 2 exact accepted reads respectively. On the separate held-out 0.4 set, the compact model improved pre-validation CER from 11.06% to 5.02% and exact accepts from 176 to 266 out of 384. Incorrect accepts rose from 36 to 81. On unseen fonts they rose from 28 to 126. Calibration is evaluated on synthetic cards. [Model comparison](docs/OCR_RESEARCH.md) · [Calibration](docs/OCR_VALIDATION.md)

## Run locally

Validated on CachyOS / Arch Linux x86-64 with CPython 3.14.10. CPU is supported. NVIDIA CUDA uses the separate installer option `--cuda`. Use `--without-models` for video monitoring without weight downloads.

```bash
git clone https://github.com/wiseakk/AeroVision.git
cd AeroVision
./scripts/install.sh
./scripts/run.sh
```

Open `http://127.0.0.1:8765`. The app binds to loopback by default. Use synthetic data or agreed printed teaching props for evaluation. [Printed cards](docs/validation/physical-cards.pdf) · [Operator guide](docs/FPV_FIRST_RUN.md) · [Stability audit](docs/STABILITY_AUDIT.md) · [Third-party licenses](THIRD_PARTY.md)

[One-hour software stability report](docs/NIGHTLY_REPORT.md) · [Repository site](https://wiseakk.github.io/AeroVision/en/)
