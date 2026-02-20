
import sys
import os
from pathlib import Path
import cv2
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.append(str(PROJECT_ROOT))

from insightface.app import FaceAnalysis

def test_load():
    print("Testing InsightFace loading...")
    
    # Path where 'models/buffalo_l' is located
    # FaceAnalysis expects root parameter to contain a 'models' subdirectory
    # or it will try to download to ~/.insightface/models
    
    # Our structure:
    # survilliance/
    #   models/
    #     buffalo_l/
    #       det_10g.onnx
    #       w600k_r50.onnx
    
    # So we set root to PROJECT_ROOT. FaceAnalysis will look for PROJECT_ROOT/models/buffalo_l
    app = FaceAnalysis(name='buffalo_l', root=str(PROJECT_ROOT), providers=['CPUExecutionProvider'])
    
    try:
        app.prepare(ctx_id=0, det_size=(640, 640))
        print("[SUCCESS] FaceAnalysis loaded successfully!")
        
        # Create a dummy image to test detection
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        cv2.circle(img, (320, 320), 50, (255, 255, 255), -1) # specific face-like features might be needed, but let's just see if it runs
        
        faces = app.get(img)
        print(f"[SUCCESS] Inference ran successfully (Faces found: {len(faces)})")
        
    except Exception as e:
        print(f"[ERROR] Failed to load/run FaceAnalysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_load()
