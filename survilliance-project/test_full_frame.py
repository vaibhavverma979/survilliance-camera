"""
Quick diagnostic script to test if the server crashes during frame processing
"""
import cv2
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

from core.face_engine import FaceEngine

print("Initializing engine...")
engine = FaceEngine()

print("Opening camera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open camera")
    sys.exit(1)

print("Reading frame...")
ret, frame = cap.read()
cap.release()

if not ret:
    print("ERROR: Cannot read frame")
    sys.exit(1)

print(f"Frame shape: {frame.shape}")

print("Running detection on full frame...")
try:
    results = engine.get_embeddings(frame)
    print(f"SUCCESS: Detected {len(results)} faces")
    for i, res in enumerate(results):
        bbox = res['bbox']
        conf = res['confidence']
        print(f"  Face {i}: bbox={bbox}, confidence={conf:.3f}")
except Exception as e:
    print(f"ERROR during detection: {e}")
    import traceback
    traceback.print_exc()
