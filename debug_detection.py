
import cv2
import numpy as np
from core.face_engine import FaceEngine
import os

def debug_detection():
    print("Initializing FaceEngine...")
    engine = FaceEngine()
    
    # Create a simple test image (white square on black background usually nice, but let's try to capture camera if possible, or just random noise/structured data)
    # Actually, let's use a real photo if we can find one, otherwise create a synthetic face-like blob?
    # Better: just use the camera to grab one frame and save it.
    
    print("Capturing one frame from camera for testing...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera. Using dummy image.")
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        cv2.rectangle(img, (200, 200), (400, 400), (255, 255, 255), -1) # White square
    else:
        ret, img = cap.read()
        cap.release()
        if not ret:
            print("Failed to read frame.")
            return

    cv2.imwrite("debug_input.jpg", img)
    print("Saved debug_input.jpg")

    with open("debug_output.txt", "w") as f:
        f.write(f"Image shape: {img.shape}\n")
        
        # 1. Check Preprocessing
        blob, scale, pad_w, pad_h = engine.preprocess_for_detection(img)
        f.write(f"Blob shape: {blob.shape}, Scale: {scale}, Pad: {pad_w}x{pad_h}\n")

        f.write(f"Blob stats: min={blob.min()}, max={blob.max()}, mean={blob.mean()}\n")
        
        # 2. Check Raw Inference
        print("Running inference...")
        outputs = engine.detector.run(None, {engine.detector_input_name: blob})
        
        f.write(f"Number of outputs: {len(outputs)}\n")
        for i, out in enumerate(outputs):
            f.write(f"Output {i} shape: {out.shape}\n")
            # Print some stats
            f.write(f"  Min: {out.min()}, Max: {out.max()}\n")
            
        # 3. Check Parsing logic (dry run)
        print("Parsing outputs...")
        faces = engine.detect_faces(img)
        f.write(f"Detected {len(faces)} faces.\n")
        for i, face in enumerate(faces):
            f.write(f"Face {i}: Score={face['confidence']}, BBox={face['bbox']}\n")


if __name__ == "__main__":
    debug_detection()
