"""
Main Entry Point for Face Recognition Surveillance System
Processes video stream and performs real-time face matching against criminal database
Supports RTSP streams with multithreaded camera handling
"""

import cv2
import numpy as np
import time
import argparse
from typing import List, Dict
import sys
from pathlib import Path

# Import core modules
from core.face_engine import FaceEngine
from database.milvus_client import VectorDB
from utils.visualizer import visualize_results
from configs.config import VIDEO_CONFIG, SIMILARITY_THRESHOLD
from ThreadedCamera import ThreadedCamera


class SurveillanceSystem:
    """Main surveillance system orchestrator"""
    
    def __init__(self, video_source=None):
        """
        Initialize all components
        
        Args:
            video_source: Override for video source (RTSP URL, camera index, or file)
        """
        print("="*70)
        print(" HIGH-PRECISION FACE RECOGNITION SURVEILLANCE SYSTEM")
        print(" SCRFD Detection + ArcFace Recognition + Milvus Vector DB")
        print(" Multithreaded RTSP Support with Auto-Reconnect")
        print("="*70)
        
        # Initialize face engine
        self.face_engine = FaceEngine()
        
        # Initialize vector database
        self.db = VectorDB()
        
        # Get video config (use override if provided)
        self.video_source = video_source if video_source is not None else VIDEO_CONFIG["video_source"]
        self.frame_skip = VIDEO_CONFIG["frame_skip"]
        self.resize_width = VIDEO_CONFIG["resize_width"]
        self.resize_height = VIDEO_CONFIG["resize_height"]
        
        print(f"\n[INFO] Video source: {self.video_source}")
        print(f"[INFO] Frame skip: {self.frame_skip} (processing every {self.frame_skip}th frame)")
        print(f"[INFO] Similarity threshold: {SIMILARITY_THRESHOLD}")
        print("="*70)
    
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process a single frame: detect faces and match against database
        
        Returns:
            Tuple of (detections, match_results)
        """
        # Get face embeddings
        detections = self.face_engine.get_embeddings(frame)
        
        # Search database for each face
        matches = []
        for detection in detections:
            embedding = detection["embedding"]
            search_results = self.db.search_face(embedding, top_k=1)
            
            if search_results:
                matches.append(search_results[0])
            else:
                matches.append({"is_match": False, "similarity": 0.0})
        
        return detections, matches
    
    def run(self):
        """Main video processing loop with ThreadedCamera"""
        # Initialize ThreadedCamera for efficient RTSP handling
        camera = ThreadedCamera(
            source=self.video_source,
            auto_reconnect=True,
            reconnect_delay=5
        )
        
        if not camera.isOpened():
            print(f"[ERROR] Could not open video source: {self.video_source}")
            print("\nTroubleshooting:")
            print("- For webcam: Make sure camera is connected and not in use")
            print("- For RTSP: Check network connection and credentials")
            print("  Example: rtsp://admin:password@192.168.1.100:554/stream")
            camera.stop()
            return
        
        print("\n[SUCCESS] Video stream opened successfully!")
        print("[INFO] Press 'q' to quit, 's' to take screenshot\n")
        
        # FPS tracking
        frame_count = 0
        fps_start_time = time.time()
        fps = 0.0
        fps_display_interval = 10  # Display FPS every 10 seconds
        last_fps_display = time.time()
        
        # Processing metrics
        total_processed_frames = 0
        processing_start_time = time.time()
        
        # Store last processed results to display on skipped frames
        last_detections = []
        last_matches = []
        
        try:
            while True:
                # Read latest frame from threaded camera
                ret, frame = camera.read()
                
                if not ret or frame is None:
                    # No frame available yet, wait briefly
                    time.sleep(0.01)
                    continue
                
                # Resize frame if configured
                if self.resize_width and self.resize_height:
                    frame = cv2.resize(frame, (self.resize_width, self.resize_height))
                
                # Process only every nth frame (optimization)
                if frame_count % self.frame_skip == 0:
                    last_detections, last_matches = self.process_frame(frame)
                    total_processed_frames += 1
                
                # Visualize results (even on skipped frames, show last results)
                annotated_frame = visualize_results(frame, last_detections, last_matches, fps)
                
                # Calculate and display FPS
                frame_count += 1
                if frame_count % 30 == 0:
                    fps = 30 / (time.time() - fps_start_time)
                    fps_start_time = time.time()
                
                # Display FPS metrics every 10 seconds
                current_time = time.time()
                if current_time - last_fps_display >= fps_display_interval:
                    elapsed = current_time - processing_start_time
                    processing_fps = total_processed_frames / elapsed
                    print(f"\n{'='*60}")
                    print(f"[PERFORMANCE METRICS]")
                    print(f"  Display FPS:     {fps:.2f} frames/sec")
                    print(f"  Processing FPS:  {processing_fps:.2f} frames/sec")
                    print(f"  Total Processed: {total_processed_frames} frames")
                    print(f"  Uptime:          {elapsed:.1f} seconds")
                    print(f"{'='*60}\n")
                    last_fps_display = current_time
                
                # Display frame
                cv2.imshow("Surveillance System", annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n[INFO] Shutting down...")
                    break
                elif key == ord('s'):
                    # Save screenshot
                    filename = f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    print(f"[INFO] Screenshot saved: {filename}")
        
        finally:
            # Proper cleanup
            print("\n[INFO] Releasing resources...")
            camera.stop()  # Stop threaded camera and release resources
            cv2.destroyAllWindows()
            print("[INFO] System shutdown complete")


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Face Recognition Surveillance System with RTSP Support',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use webcam (default)
  python main.py
  
  # Use RTSP stream
  python main.py --stream rtsp://admin:password@192.168.1.100:554/stream1
  
  # Use video file
  python main.py --stream path/to/video.mp4
  
  # Use specific camera index
  python main.py --stream 1
        """
    )
    
    parser.add_argument(
        '--stream', '-s',
        type=str,
        default=None,
        help='Video source: RTSP URL, camera index (0, 1, ...), or video file path. '
             'If not specified, uses config.py default.'
    )
    
    return parser.parse_args()


def main():
    """Entry point with CLI argument support"""
    # Parse command line arguments
    args = parse_arguments()
    
    # Convert camera index if provided as string number
    video_source = args.stream
    if video_source is not None:
        try:
            # Try to convert to integer (for camera index)
            video_source = int(video_source)
        except ValueError:
            # Not an integer, keep as string (RTSP URL or file path)
            pass
    
    try:
        system = SurveillanceSystem(video_source=video_source)
        system.run()
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    except Exception as e:
        print(f"\n[ERROR] System error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
