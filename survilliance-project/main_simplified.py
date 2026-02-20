"""
Alternative Simplified Implementation using InsightFace Library Directly
Use this if the manual ONNX implementation has issues
This provides easier setup with automatic model handling
"""

import cv2
import numpy as np
import time
from typing import List, Dict

# This requires: pip install insightface
from insightface.app import FaceAnalysis

from database.milvus_client import VectorDB
from utils.visualizer import visualize_results
from configs.config import VIDEO_CONFIG, SIMILARITY_THRESHOLD


class SimplifiedSurveillanceSystem:
    """Simplified version using InsightFace library directly"""
    
    def __init__(self):
        print("="*70)
        print(" SIMPLIFIED FACE RECOGNITION SYSTEM (Using InsightFace)")
        print("="*70)
        
        # Initialize InsightFace (handles SCRFD + ArcFace automatically)
        print("[INFO] Initializing InsightFace...")
        self.app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        print("[SUCCESS] InsightFace initialized!")
        
        # Initialize database
        self.db = VectorDB()
        
        self.video_source = VIDEO_CONFIG["video_source"]
        self.frame_skip = VIDEO_CONFIG["frame_skip"]
    
    def process_frame(self, frame: np.ndarray):
        """Process frame using InsightFace"""
        # Detect and recognize faces (all in one step!)
        faces = self.app.get(frame)
        
        detections = []
        matches = []
        
        for face in faces:
            # Extract data
            bbox = face.bbox.astype(int)
            embedding = face.embedding  # 512-D vector (already normalized)
            
            # Search database
            search_results = self.db.search_face(embedding, top_k=1)
            
            detections.append({
                "bbox": bbox,
                "confidence": float(face.det_score),
                "embedding": embedding
            })
            
            if search_results:
                matches.append(search_results[0])
            else:
                matches.append({"is_match": False})
        
        return detections, matches
    
    def run(self):
        """Main loop"""
        cap = cv2.VideoCapture(self.video_source)
        
        if not cap.isOpened():
            print(f"[ERROR] Could not open video: {self.video_source}")
            return
        
        print("\n[INFO] Press 'q' to quit\n")
        
        frame_count = 0
        fps_time = time.time()
        fps = 0.0
        
        last_detections, last_matches = [], []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every nth frame
            if frame_count % self.frame_skip == 0:
                last_detections, last_matches = self.process_frame(frame)
            
            # Visualize
            display = visualize_results(frame, last_detections, last_matches, fps)
            cv2.imshow("Surveillance", display)
            
            # FPS calculation
            frame_count += 1
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_time)
                fps_time = time.time()
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    system = SimplifiedSurveillanceSystem()
    system.run()


if __name__ == "__main__":
    main()
