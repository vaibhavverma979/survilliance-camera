# INSTALLATION TROUBLESHOOTING GUIDE

## Issue: Python 3.13 Compatibility

The `insightface` package has issues building on Python 3.13 for Windows. Here are the solutions:

## Solution 1: Use CPU Runtime (RECOMMENDED)

Since onnxruntime-gpu installation can be problematic, use CPU version instead:

```bash
pip install onnxruntime  # CPU version is more stable
```

## Solution 2: Use Python 3.10 or 3.11 (Most Reliable)

Install Python 3.11 and create a virtual environment:

```bash
# Download Python 3.11 from python.org
# Then create a virtual environment:
python -m venv venv
venv\Scripts\activate
pip install -r requirements_stable.txt
```

## Solution 3: Install Without InsightFace Library

The code is written to work with direct ONNX models. You don't need the insightface Python library if you download the models manually.

### What You Already Have Installed:
✅ numpy
✅ scipy
✅ opencv-python
✅ opencv-contrib-python
✅ Pillow
✅ tqdm
✅ pyyaml
✅ onnx (1.20.1)
✅ onnxruntime-gpu
✅ pymilvus
✅ scikit-image

### What's Missing:
❌ insightface (not compatible with Python 3.13)

### Workaround:
The `insightface` library is only needed for the simplified `main_simplified.py`. The main implementation in `main.py` and `core/face_engine.py` works with just ONNX models directly!

## Quick Fix Commands

```bash
# Install CPU runtime instead of GPU (more compatible)
pip uninstall onnxruntime-gpu -y
pip install onnxruntime

# Verify all dependencies
python -c "import numpy, cv2, onnxruntime as ort; print('All core dependencies OK!')"
```

## Running the System Without InsightFace

1. Download Buffalo_L models as instructed
2. Use the standard `main.py` (not `main_simplified.py`)
3. The system will work with direct ONNX inference

## Alternative: Use Docker

Create a `Dockerfile` for a clean environment:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . /app
RUN pip install -r requirements_stable.txt
CMD ["python", "main.py"]
```
