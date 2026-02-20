
import cv2
import numpy as np
from core.face_engine import FaceEngine
import time

def test_side_profile():
    print("Initializing FaceEngine...")
    engine = FaceEngine()
    
    # Temporarily force low threshold for this test
    # (Config is already 0.1/0.2 based on user edit, so we are good)
    
    print("Opening camera. Please turn your head to the side...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera.")
        return

    frames_to_capture = 30
    print(f"Capturing {frames_to_capture} frames...")
    
    detected_count = 0
    aligned_count = 0
    
    for i in range(frames_to_capture):
        ret, frame = cap.read()
        if not ret: break
        
        # 1. Raw Detection
        faces = engine.detect_faces(frame)
        
        if len(faces) > 0:
            print(f"Frame {i}: Detected {len(faces)} faces.")
            detected_count += 1
            
            for face in faces:
                print(f"  - Conf: {face['confidence']:.4f}, Landmarks: {face['landmarks'].shape}")
                
                # 2. Alignment Check
                try:
                    aligned = engine.align_face(frame, face['bbox'], face['landmarks'])
                    if aligned is not None:
                        print("  - Alignment: SUCCESS")
                        aligned_count += 1
                    else:
                        print("  - Alignment: FAILED (Returned None)")
                except Exception as e:
                    print(f"  - Alignment: CRASHED ({e})")
        else:
            print(f"Frame {i}: No faces detected.")
            
        time.sleep(0.1)
        
    cap.release()
    print("-" * 30)
    print(f"Summary: Detected in {detected_count}/{frames_to_capture} frames.")
    print(f"         Aligned in  {aligned_count}/{detected_count if detected_count > 0 else 1} detected faces.")

if __name__ == "__main__":
    test_side_profile()
