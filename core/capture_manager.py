"""
Capture Manager for Auto-Saving Detection Snapshots
"""

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import time


class CaptureManager:
    """Handles automatic snapshot capture when criminals are detected"""
    
    def __init__(self, base_dir: str = "database/detections"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.capture_cooldown = {}  # Track last capture time per person
        self.cooldown_seconds = 10  # Don't capture same person for 10s
        
    def should_capture(self, person_id: str) -> bool:
        """Check if enough time has passed to capture this person again"""
        last_capture = self.capture_cooldown.get(person_id, 0)
        return (time.time() - last_capture) > self.cooldown_seconds
    
    def clear_all_detections(self) -> int:
        """
        Delete all detection records and files
        
        Returns:
            Number of records deleted
        """
        count = 0
        import shutil
        
        try:
            # Delete all subdirectories in detections folder
            for item in self.base_dir.iterdir():
                if item.is_dir():
                    shutil.rmtree(item)
                    count += 1
            
            # Reset cooldowns
            self.capture_cooldown = {}
            print(f"[INFO] Cleared {count} detection records")
            return count
        except Exception as e:
            print(f"[ERROR] Failed to clear detections: {e}")
            return 0

    def capture_sequence(self, frames: List[np.ndarray], person_id: str, name: str) -> List[str]:
        """
        Save a sequence of frames for a detected criminal
        
        Args:
            frames: List of 3 frames to save
            person_id: Criminal ID
            name: Criminal name
            
        Returns:
            List of saved file paths
        """
        # Create detection directory
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        detection_dir = self.base_dir / person_id / timestamp
        detection_dir.mkdir(parents=True, exist_ok=True)
        
        saved_paths = []
        
        # Ensure we have frames
        if not frames:
            return []
            
        # Take up to 3 frames
        frames_to_save = frames[-3:] if len(frames) >= 3 else frames
        
        for i, frame in enumerate(frames_to_save):
            filename = f"capture_{i+1}.jpg"
            filepath = detection_dir / filename
            cv2.imwrite(str(filepath), frame)
            saved_paths.append(str(filepath))
        
        # Save metadata
        metadata = {
            'person_id': person_id,
            'name': name,
            'timestamp': timestamp,
            'num_captures': len(saved_paths),
            'captures': saved_paths
        }
        
        import json
        metadata_path = detection_dir / 'detection_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Update cooldown
        self.capture_cooldown[person_id] = time.time()
        
        print(f"[CAPTURE] Saved {len(saved_paths)} snapshots for {name} ({person_id})")
        return saved_paths
    
    def get_recent_detections(self, limit: int = 10) -> List[Dict]:
        """Get most recent detection events"""
        detections = []
        
        for person_dir in self.base_dir.iterdir():
            if not person_dir.is_dir():
                continue
                
            for detection_dir in person_dir.iterdir():
                if not detection_dir.is_dir():
                    continue
                    
                metadata_file = detection_dir / 'detection_metadata.json'
                if metadata_file.exists():
                    import json
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                        detections.append(metadata)
        
        # Sort by timestamp (newest first)
        detections.sort(key=lambda x: x['timestamp'], reverse=True)
        return detections[:limit]
