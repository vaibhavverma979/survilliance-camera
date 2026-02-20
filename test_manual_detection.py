
import cv2
import numpy as np
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.append(str(PROJECT_ROOT))

from core.face_engine import FaceEngine

def test_manual():
    print("Testing Manual SCRFD Implementation...")
    
    try:
        engine = FaceEngine()
        
        # Create a test image with a face (drawing a circle/rect isn't enough for a real model, 
        # but the model might just produce low confidence garbage or nothing. 
        # Ideally we load a real image)
        
        # Create a blank image
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        # Draw a face-like structure (very crude)
        cv2.circle(img, (300, 300), 50, (200, 200, 200), -1) 
        
        # If we have a real image in the system, use it usage
        # img = cv2.imread("test_face.jpg")
        
        print("Running detection on dummy image...")
        faces = engine.detect_faces(img)
        
        print(f"Detections: {len(faces)}")
        for i, face in enumerate(faces):
            print(f"Face {i+1}: Score={face['confidence']:.4f}, BBox={face['bbox']}")
            
        print("\n[SUCCESS] Test script ran without crashing.")
        
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_manual()
