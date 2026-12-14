# Environment reproduction

The V5 benchmark documentation reports Windows 11, Python 3.13.12, PyTorch 2.14.1+cu130, CUDA 13.0 and an RTX 5050 Laptop GPU. These are recorded experiment metadata, not a verified cross-platform dependency lock.

## Set up

Install a compatible Python interpreter, create a fresh virtual environment, and install a matching PyTorch / torchvision pair using the official PyTorch installation instructions for your CPU or GPU. Then install the project's requirements and obtain the V5 checkpoint as described in the README.

## Capture the actual working environment

From the project root, with the original working virtual environment activated:

```powershell
python --version
python -m pip check
python -m pip freeze > requirements-windows-lock.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Review the snapshot for machine-specific paths and private URLs before committing it. Preserve the PyTorch wheel index used during installation separately. Test the snapshot in a clean environment before treating it as a reproducible lock. Do not overwrite the working environment.

The unpinned requirements file is intentionally unchanged until a real environment snapshot can be validated. CPU and CUDA environments may need separate locks.

## Offline image demo

The existing Streamlit Image Diagnostics tab uses the V5 checkpoint and uploaded images without a camera or Arduino. Keep Dry-Run Simulation enabled and leave the live stream stopped. See the README for the procedure.
