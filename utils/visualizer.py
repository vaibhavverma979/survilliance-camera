"""
Visualization Utilities
Handles drawing bounding boxes, labels, and threat indicators on video frames
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import VISUALIZATION_CONFIG


def draw_face_box(frame: np.ndarray, bbox: np.ndarray, label: str, is_threat: bool, confidence: float = 0.0, similarity: float = 0.0) -> np.ndarray:
    """Draw bounding box and label on detected face"""
    color = VISUALIZATION_CONFIG["bbox_color_match"] if is_threat else VISUALIZATION_CONFIG["bbox_color_unknown"]
    thickness = VISUALIZATION_CONFIG["bbox_thickness"]
    font_scale = VISUALIZATION_CONFIG["font_scale"]
    
    x1, y1, x2, y2 = bbox.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    label_text = f"THREAT: {label}" if is_threat else "Unknown Person"
    score_text = f"Match: {similarity:.1%}" if is_threat else f"Conf: {confidence:.1%}"
    
    # Draw label
    cv2.putText(frame, label_text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)
    cv2.putText(frame, score_text, (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.7, color, 1)
    
    return frame


def draw_threat_indicator(frame: np.ndarray, threat_count: int, total_faces: int) -> np.ndarray:
    """Draw threat status banner"""
    status = "THREAT DETECTED" if threat_count > 0 else "MONITORING"
    color = (0, 0, 255) if threat_count > 0 else (0, 255, 0)
    
    text = f"{status} | Faces: {total_faces} | Threats: {threat_count}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    return frame


def visualize_results(frame: np.ndarray, detections: List[Dict], matches: List[Dict], fps: float = 0.0) -> np.ndarray:
    """Complete visualization with all annotations"""
    display = frame.copy()
    threat_count = 0
    
    for i, detection in enumerate(detections):
        match = matches[i] if i < len(matches) else None
        is_threat = match and match.get("is_match", False)
        
        if is_threat:
            threat_count += 1
            
        display = draw_face_box(
            display, detection["bbox"], 
            match["name"] if is_threat else "Unknown",
            is_threat,
            detection.get("confidence", 0.0),
            match.get("similarity", 0.0) if is_threat else 0.0
        )
    
    display = draw_threat_indicator(display, threat_count, len(detections))
    
    if fps > 0:
        cv2.putText(display, f"FPS: {fps:.1f}", (frame.shape[1]-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return display
