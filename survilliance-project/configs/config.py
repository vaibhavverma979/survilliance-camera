"""
Configuration file for Face Recognition Surveillance System
Stores all thresholds, paths, and connection settings
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "buffalo_l"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# MODEL CONFIGURATIONS
# ============================================================================
# SCRFD Face Detection Model (Optimized for small faces in CCTV)
FACE_DETECTOR_CONFIG = {
    "model_path": str(MODELS_DIR / "det_10g.onnx"),
    "input_size": (640, 640),  # Higher resolution for better small face detection
    "detection_threshold": 0.2,  # Decreased to 0.2 as requested for side profiles
    "nms_threshold": 0.4,  # Non-maximum suppression threshold
}

# ArcFace Recognition Model (ResNet100 backbone - 512D embeddings)
FACE_RECOGNIZER_CONFIG = {
    "model_path": str(MODELS_DIR / "w600k_r50.onnx"),  # Use r50.onnx or r100.onnx
    "embedding_size": 512,  # Dimensionality of face embeddings
    "input_size": (112, 112),  # Standard ArcFace input size
}

# ============================================================================
# RECOGNITION THRESHOLDS
# ============================================================================
# Cosine similarity thresholds (higher = stricter matching)
SIMILARITY_THRESHOLD = 0.6  # Faces with similarity > 0.6 are considered matches
HIGH_CONFIDENCE_THRESHOLD = 0.75  # Very high confidence match
LOW_CONFIDENCE_THRESHOLD = 0.50  # Low confidence - requires manual review

# Alternative: L2 distance thresholds (if using Euclidean distance)
# L2_DISTANCE_THRESHOLD = 1.0  # Faces with L2 distance < 1.0 are matches

# ============================================================================
# MILVUS VECTOR DATABASE SETTINGS
# ============================================================================
MILVUS_CONFIG = {
    "host": "localhost",
    "port": "19530",
    "collection_name": "criminal_faces",
    "dimension": 512,  # Must match FACE_RECOGNIZER_CONFIG["embedding_size"]
    "index_type": "IVF_FLAT",  # Options: IVF_FLAT, IVF_SQ8, HNSW
    "metric_type": "IP",  # IP = Inner Product (for cosine similarity), L2 for Euclidean
    "nlist": 1024,  # Number of cluster units (for IVF index)
    "nprobe": 16,  # Number of units to query (higher = more accurate but slower)
    "top_k": 1,  # Return top-1 match
}

# ============================================================================
# VIDEO PROCESSING SETTINGS
# ============================================================================
VIDEO_CONFIG = {
    "frame_skip": 3,  # Process every 3rd frame (optimization)
    "display_fps": 30,  # Target display FPS
    "video_source": 0,  # 0 for webcam, or RTSP URL like "rtsp://camera_ip:554/stream"
    "resize_width": 1280,  # Resize frame width for processing (None to disable)
    "resize_height": 720,  # Resize frame height for processing (None to disable)
}

# Example RTSP configurations (uncomment to use)
# VIDEO_CONFIG["video_source"] = "rtsp://admin:password@192.168.1.100:554/stream1"
# VIDEO_CONFIG["video_source"] = "rtsp://username:password@camera_ip:port/h264_stream"

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================
VISUALIZATION_CONFIG = {
    "bbox_color_match": (0, 0, 255),  # Red (BGR) for matched/threat
    "bbox_color_unknown": (0, 255, 0),  # Green (BGR) for unknown
    "bbox_thickness": 2,
    "font_scale": 0.7,
    "font_thickness": 2,
    "label_offset": 10,  # Pixels above bounding box for label
}

# ============================================================================
# INFERENCE SETTINGS (ONNX Runtime)
# ============================================================================
INFERENCE_CONFIG = {
    "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],  # GPU first, fallback to CPU
    "use_gpu": False,  # Set to False to force CPU (Recommended if CUDA is not configured)
    "gpu_device_id": 0,  # GPU device ID (if multiple GPUs)
}

# ============================================================================
# FACE ALIGNMENT SETTINGS
# ============================================================================
ALIGNMENT_CONFIG = {
    "use_alignment": True,  # Enable face alignment for better accuracy
    "output_size": (112, 112),  # Aligned face output size (must match recognizer input)
    "face_template": [  # 5-point template for alignment (from InsightFace)
        [38.2946, 51.6963],  # Left eye
        [73.5318, 51.5014],  # Right eye
        [56.0252, 71.7366],  # Nose tip
        [41.5493, 92.3655],  # Left mouth corner
        [70.7299, 92.2041],  # Right mouth corner
    ],
}

# ============================================================================
# LOGGING SETTINGS
# ============================================================================
LOGGING_CONFIG = {
    "log_file": str(LOGS_DIR / "surveillance.log"),
    "log_level": "INFO",  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    "enable_console_log": True,
}

# ============================================================================
# MODEL DOWNLOAD INSTRUCTIONS
# ============================================================================
"""
CRITICAL SETUP STEP: Download the Buffalo_L Model Pack

The models are NOT included in this repository due to size constraints.
You MUST manually download them before running the system.

Steps:
1. Download the Buffalo_L model pack from InsightFace:
   https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
   
2. Extract the ZIP file to create a 'buffalo_l' folder containing:
   - det_10g.onnx (SCRFD face detector)
   - w600k_r50.onnx (ArcFace recognizer - ResNet50)
   - OR w600k_r100.onnx (ArcFace recognizer - ResNet100, more accurate but slower)
   - genderage.onnx (optional: gender/age classifier)
   - 2d106det.onnx (optional: 106 facial landmarks)

3. Place the 'buffalo_l' folder in the project root:
   surveillance_system/
   ├── models/
   │   └── buffalo_l/
   │       ├── det_10g.onnx
   │       ├── w600k_r50.onnx
   │       └── ...
   ├── configs/
   ├── core/
   └── ...

4. If using ResNet100 instead of ResNet50, update FACE_RECOGNIZER_CONFIG:
   "model_path": str(MODELS_DIR / "w600k_r100.onnx")

Note: The buffalo_l pack is the latest and most accurate model set from InsightFace.
It uses the "ArcFace with Angular Margin Loss" technique for superior face separation.
"""
