# Intelligent Plant Disease Detection & Automated Sprinkling

A laboratory-scale computer vision and embedded systems prototype that connects plant disease classification to controlled water-pump actuation. Built using PyTorch, OpenCV, Streamlit and Arduino Uno.

**Status:** V5 water-only prototype. Agricultural field performance, treatment efficacy and physical resource savings are not yet validated.

[Model release](https://github.com/Navnith-7/intelligent-pesticide-sprinkling-system/releases/tag/v5.0.0) · [Detailed experiments and setup](docs/EXPERIMENTS.md) · [MIT license](LICENSE)

## Demonstrations

**Hardware integration**

https://github.com/user-attachments/assets/464b7ec5-434d-4a9f-9c90-0df534bf94f5

**Streamlit control console (dry-run and spray-cap demonstration)**

https://github.com/user-attachments/assets/cc8bf4f7-4ea2-4e01-91cf-e7933b6d1dd9

## Reported results

| Metric | Result |
| --- | --- |
| PlantVillage dataset | 54,305 images, 38 classes |
| Held-out test accuracy | 99.37% (8,096 / 8,147) |
| Held-out macro-F1 | 0.9906 |
| Synthetic motion blur | 29.47% → 94.21% |
| Synthetic quarter-resolution | 41.05% → 94.21% |
| Median vision latency | 29.4 ms on RTX 5050 Laptop GPU |

![Model progression](reports/figures/model_progression_4stage.png)

The stress benchmark uses 190 validation images, not independent field images. Latency excludes camera capture, UI and serial communication. Stage 3 combines full-network fine-tuning and robust augmentation; their individual effects have not been isolated.

## Engineering approach

- Exact-duplicate-aware SHA-256 dataset splitting; near-duplicates remain a limitation.
- Custom CNN baseline and three-stage MobileNetV2 transfer learning.
- Training augmentation for camera degradation, OpenCV leaf extraction and conditional glare correction.
- Temporal probability smoothing, consecutive-frame confirmation, cooldown and a session-based spray cap.
- Arduino firmware watchdog and serial-fault blocking, with a Streamlit monitoring console.

```mermaid
flowchart LR
 A[Camera] --> B[Leaf ROI and glare correction]
 B --> C[MobileNetV2]
 C --> D[Temporal confirmation]
 D --> E[Spray controller]
 E --> F[Arduino relay and water pump]
 D --> G[Streamlit monitoring]
```

## Quick start (Windows)

Download `best_mobilenet_v2_robust.pth` from the [V5 release](https://github.com/Navnith-7/intelligent-pesticide-sprinkling-system/releases/tag/v5.0.0) and place it in `models/`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run src/inference/streamlit_app.py
```

The console defaults to dry-run mode. A camera is required only for Live Control; Image Diagnostics works with a local image and the model checkpoint, without Arduino or camera hardware. For GPU-specific PyTorch installation, dataset preparation, training, benchmarks and hardware configuration, see [the technical documentation](docs/EXPERIMENTS.md).

## Try the model without hardware

1. Follow the setup above and download the V5 checkpoint.
2. Start Streamlit and keep **Dry-Run Simulation** enabled. Do not start the live stream.
3. Open **Image Diagnostics** and upload a JPG, PNG or BMP leaf photograph (or an example from `reports/figures/robustness_previews/original.jpg`).
4. Inspect the predicted class, top-5 softmax scores and image preprocessing. The offline view does not actuate the pump.

This is a laboratory-model demonstration, not a validated field diagnosis. Softmax confidence is not calibrated probability of correctness.

See [environment reproduction notes](docs/ENVIRONMENT.md) for the reported benchmark environment and instructions to capture a local dependency snapshot.

## Limitations and next steps

- Independent field-image evaluation and confidence calibration are pending.
- Synthetic low-light noise accuracy remains 52.11%.
- Dashboard chemical-savings percentages are frame-count proxies, not measured chemical savings. Volume is estimated from an uncalibrated flow rate.
- Severity and treatment displays are unvalidated demonstration heuristics, not agronomic advice. Use water only.
- Future work: independent evaluation, multi-leaf localization, physical targeting and measured resource consumption.

## Repository guide

| Directory | Contents |
| --- | --- |
| `src/data/` | Dataset preparation and augmentations |
| `src/models/` | Model training and evaluation |
| `src/inference/` | Vision, control and dashboard |
| `arduino/` | Relay controller firmware |
| `reports/` | Benchmark results and figures |
| `tests/` | Dataset checks |
| `docs/EXPERIMENTS.md` | Detailed V5 documentation |

**Author:** Navnith N Reddy · [GitHub](https://github.com/Navnith-7) · [LinkedIn](https://linkedin.com/in/navnith-n-reddy)
