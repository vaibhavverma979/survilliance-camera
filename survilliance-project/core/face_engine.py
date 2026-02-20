"""
Face Engine Module
Handles face detection (SCRFD) and recognition (ArcFace) using ONNX Runtime
Implements face alignment for high-precision embeddings
"""

import cv2
import numpy as np
import onnxruntime as ort
from typing import List, Tuple, Optional, Dict
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    FACE_DETECTOR_CONFIG,
    FACE_RECOGNIZER_CONFIG,
    ALIGNMENT_CONFIG,
    INFERENCE_CONFIG,
)


class FaceEngine:
    """
    High-performance face detection and recognition engine
    Uses SCRFD for detection and ArcFace for 512-D embeddings
    """

    def __init__(self):
        """Initialize SCRFD detector and ArcFace recognizer with ONNX Runtime"""
        print("[INFO] Initializing Face Engine...")
        
        # Configure ONNX Runtime providers (GPU/CPU)
        self.providers = self._get_execution_providers()
        
        # Load face detector (SCRFD)
        self.detector = self._load_detector()
        
        # Load face recognizer (ArcFace)
        self.recognizer = self._load_recognizer()
        
        # Store alignment configuration
        self.use_alignment = ALIGNMENT_CONFIG["use_alignment"]
        self.face_template = np.array(ALIGNMENT_CONFIG["face_template"], dtype=np.float32)
        
        print("[SUCCESS] Face Engine initialized successfully!")

    def _get_execution_providers(self) -> List[str]:
        """
        Determine available execution providers for ONNX Runtime
        Prioritizes GPU if available, falls back to CPU
        """
        providers = []
        
        if INFERENCE_CONFIG["use_gpu"]:
            # Check if CUDA is available
            available_providers = ort.get_available_providers()
            if "CUDAExecutionProvider" in available_providers:
                providers.append("CUDAExecutionProvider")
                print("[INFO] GPU (CUDA) detected - Using GPU acceleration")
            else:
                print("[WARNING] GPU requested but CUDA not available - Falling back to CPU")
        else:
            print("[INFO] GPU acceleration disabled in config - Using CPU")
        
        providers.append("CPUExecutionProvider")
        return providers

    def _load_detector(self) -> ort.InferenceSession:
        """Load SCRFD face detection model"""
        model_path = FACE_DETECTOR_CONFIG["model_path"]
        
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Face detector model not found at {model_path}\n"
                "Please download buffalo_l model pack (see configs/config.py)"
            )
        
        print(f"[INFO] Loading face detector from {model_path}")
        session = ort.InferenceSession(model_path, providers=self.providers)
        
        # Get input/output details
        self.detector_input_name = session.get_inputs()[0].name
        self.detector_input_shape = FACE_DETECTOR_CONFIG["input_size"]
        
        return session

    def _load_recognizer(self) -> ort.InferenceSession:
        """Load ArcFace recognition model"""
        model_path = FACE_RECOGNIZER_CONFIG["model_path"]
        
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Face recognizer model not found at {model_path}\n"
                "Please download buffalo_l model pack (see configs/config.py)"
            )
        
        print(f"[INFO] Loading face recognizer from {model_path}")
        session = ort.InferenceSession(model_path, providers=self.providers)
        
        # Get input/output details
        self.recognizer_input_name = session.get_inputs()[0].name
        self.recognizer_input_shape = FACE_RECOGNIZER_CONFIG["input_size"]
        
        return session

    def preprocess_for_detection(self, frame: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        """
        Preprocess frame for SCRFD face detection
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            Tuple of (preprocessed_image, scale_factor, pad_w, pad_h)
        """
        target_size = self.detector_input_shape
        img_h, img_w = frame.shape[:2]
        
        # Calculate scale to fit image into target size while maintaining aspect ratio
        scale = min(target_size[0] / img_h, target_size[1] / img_w)
        
        # Resize image
        new_h, new_w = int(img_h * scale), int(img_w * scale)
        resized = cv2.resize(frame, (new_w, new_h))
        
        # Create padded image (centered)
        padded = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
        pad_h = (target_size[0] - new_h) // 2
        pad_w = (target_size[1] - new_w) // 2
        padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
        
        # Convert to RGB and normalize
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = blob.astype(np.float32)
        blob = (blob - 127.5) / 128.0  # Normalize to [-1, 1]
        
        # Transpose to NCHW format (batch, channels, height, width)
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        
        return blob, scale, pad_w, pad_h

    def detect_faces(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect faces in frame using SCRFD
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            List of detected faces, each containing:
                - bbox: [x1, y1, x2, y2]
                - confidence: detection score
                - landmarks: 5 facial landmarks [[x, y], ...]
        """
        # Preprocess frame
        blob, scale, pad_w, pad_h = self.preprocess_for_detection(frame)
        
        # Run inference
        outputs = self.detector.run(None, {self.detector_input_name: blob})
        
        # Parse outputs (SCRFD outputs multiple feature maps)
        faces = self._parse_scrfd_outputs(outputs, frame.shape[:2], scale, pad_w, pad_h)
        
        return faces

    def _parse_scrfd_outputs(
        self, outputs: List[np.ndarray], original_shape: Tuple[int, int], scale: float, pad_w: int, pad_h: int
    ) -> List[Dict]:
        """
        Parse SCRFD model outputs to extract faces, bboxes, and landmarks
        Manual implementation adapted for buffalo_l (2 anchors per stride).
        """
        from utils.box_utils import hard_nms
        
        # SCRFD buffalo_l outputs:
        # 12800 anchors -> Stride 8 (80x80 x 2)
        # 3200 anchors -> Stride 16 (40x40 x 2)
        # 800 anchors -> Stride 32 (20x20 x 2)
        
        outputs_map = {} # stride -> {'score': , 'bbox': , 'kps': }
        
        for out in outputs:
            shape = out.shape
            # shape is (1, N, C) or (batch, N, C) or (N, C)
            if len(shape) == 2:
                out = out[None, :, :]
                shape = out.shape
            
            n_anchors = shape[1]
            dim = shape[2]
            
            stride = -1
            if n_anchors == 12800: stride = 8
            elif n_anchors == 3200: stride = 16
            elif n_anchors == 800: stride = 32
            
            # Legacy/Standard SCRFD support (1 anchor)
            if stride == -1:
                if n_anchors == 6400: stride = 8
                elif n_anchors == 1600: stride = 16
                elif n_anchors == 400: stride = 32

            if stride > 0:
                if stride not in outputs_map: outputs_map[stride] = {}
                if dim == 1: outputs_map[stride]['score'] = out
                elif dim == 4: outputs_map[stride]['bbox'] = out
                elif dim == 10: outputs_map[stride]['kps'] = out

        # Decode for each stride
        proposals = []
        input_height, input_width = self.detector_input_shape
        conf_thresh = FACE_DETECTOR_CONFIG["detection_threshold"]
        nms_thresh = FACE_DETECTOR_CONFIG["nms_threshold"]
        
        for stride in [8, 16, 32]:
            if stride not in outputs_map: continue
            
            scores = outputs_map[stride]['score'][0] # (N, 1)
            bboxes = outputs_map[stride]['bbox'][0] # (N, 4)
            kps = outputs_map[stride]['kps'][0]     # (N, 10)
            
            # Determine num_anchors usually by N / (H*W)
            h = input_height // stride
            w = input_width // stride
            num_anchors = scores.shape[0] // (h * w)
            
            # Filter by confidence
            mask = scores[:, 0] > conf_thresh
            if not np.any(mask): continue
            
            scores = scores[mask]
            bboxes = bboxes[mask]
            kps = kps[mask]
            
            # Recreate anchor grid
            indices = np.where(mask)[0]
            
            # indices correspond to flattened [h, w, num_anchors]
            # or [h, w] if num_anchors=1
            # "interleaved" usually means (h, w, A) in typical detection heads
            # so index // num_anchors gives spatial index
            
            spatial_indices = indices // num_anchors
            anchor_y = spatial_indices // w
            anchor_x = spatial_indices % w
            
            anchor_centers = np.stack([anchor_x, anchor_y], axis=1) * stride
            
            # Decode bboxes: distance to l, t, r, b from anchor center
            x1 = anchor_centers[:, 0] - bboxes[:, 0] * stride
            y1 = anchor_centers[:, 1] - bboxes[:, 1] * stride
            x2 = anchor_centers[:, 0] + bboxes[:, 2] * stride
            y2 = anchor_centers[:, 1] + bboxes[:, 3] * stride
            
            decoded_bboxes = np.stack([x1, y1, x2, y2], axis=1)
            
            # Decode landmarks
            decoded_kps = np.zeros_like(kps)
            for i in range(5):
                 decoded_kps[:, i*2] = anchor_centers[:, 0] + kps[:, i*2] * stride
                 decoded_kps[:, i*2+1] = anchor_centers[:, 1] + kps[:, i*2+1] * stride
            
            # Combine [x1, y1, x2, y2, score]
            current_proposals = np.concatenate([decoded_bboxes, scores], axis=1)
            
            # Scale back (subtract padding first)
            current_proposals[:, [0, 2]] -= pad_w
            current_proposals[:, [1, 3]] -= pad_h
            current_proposals[:, :4] /= scale
            
            # KPS
            for i in range(5):
                decoded_kps[:, i*2] -= pad_w
                decoded_kps[:, i*2+1] -= pad_h
            decoded_kps /= scale
            
            for i in range(len(current_proposals)):
                kp_list = []
                for k in range(5):
                    kp_list.append([decoded_kps[i, k*2], decoded_kps[i, k*2+1]])
                
                proposals.append({
                    'bbox': current_proposals[i, :4],
                    'score': current_proposals[i, 4],
                    'kps': kp_list
                })

        if not proposals:
            return []
            
        # Prepare for NMS
        proposals_arr = np.array([
            np.concatenate([p['bbox'], [p['score']]]) for p in proposals
        ])
        
        # Apply NMS
        nms_proposals = hard_nms(proposals_arr, nms_thresh, top_k=-1)
        
        faces = []
        for prop in nms_proposals:
            # Find original match to get kps (naive but works)
            for p in proposals:
                if p['score'] == prop[4] and np.allclose(p['bbox'], prop[:4]):
                    faces.append({
                        "bbox": p['bbox'],
                        "confidence": float(p['score']),
                        "landmarks": np.array(p['kps'])
                    })
                    break
                    
        return faces

    def align_face(
        self, frame: np.ndarray, bbox: np.ndarray, landmarks: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Align face using facial landmarks
        
        Args:
            frame: input image
            bbox: face bounding box
            landmarks: 5 facial landmarks
            
        Returns:
            Aligned face image (112x112) or None if alignment fails
        """
        if not self.use_alignment or landmarks is None or len(landmarks) != 5:
            # Fallback: simple crop and resize
            return self._crop_face(frame, bbox)
            
        try:
            # Estimate affine transformation
            M = self._estimate_transform(landmarks, self.face_template)
            
            # Additional check: if M is None or crazy
            if M is None:
                print("[WARNING] alignment transform failed, using fallback crop")
                return self._crop_face(frame, bbox)
            
            # Apply transformation
            aligned = cv2.warpAffine(
                frame, M, self.recognizer_input_shape, borderValue=0.0
            )
            return aligned
            
        except Exception as e:
            print(f"[WARNING] Face alignment failed: {e}. Using fallback crop.")
            # Fallback to simple crop
            return self._crop_face(frame, bbox)

    def _crop_face(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """Helper to crop and resize face without alignment"""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        
        # Add some padding for better recognition context if possible
        pad_w = int((x2 - x1) * 0.1)
        pad_h = int((y2 - y1) * 0.1)
        
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)
        
        face_img = frame[y1:y2, x1:x2]
        
        if face_img.size == 0:
            return None
            
        return cv2.resize(face_img, self.recognizer_input_shape)

    def _estimate_transform(
        self, src_pts: np.ndarray, dst_pts: np.ndarray
    ) -> np.ndarray:
        """
        Estimate similarity transformation matrix using Umeyama algorithm
        
        Args:
            src_pts: Source landmarks (detected in image)
            dst_pts: Destination landmarks (standard template)
            
        Returns:
            2x3 transformation matrix for cv2.warpAffine
        """
        # Use OpenCV's estimateAffinePartial2D for similarity transform
        M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
        return M

    def preprocess_for_recognition(self, aligned_face: np.ndarray) -> np.ndarray:
        """
        Preprocess aligned face for ArcFace recognition
        
        Args:
            aligned_face: Aligned face image (112x112 BGR)
            
        Returns:
            Preprocessed tensor ready for ArcFace
        """
        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1] then standardize
        face_norm = face_rgb.astype(np.float32) / 255.0
        face_norm = (face_norm - 0.5) / 0.5  # Normalize to [-1, 1]
        
        # Transpose to NCHW format
        blob = np.transpose(face_norm, (2, 0, 1))
        blob = np.expand_dims(blob, axis=0)
        
        return blob

    def get_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """
        Generate 512-D embedding vector for a face using ArcFace
        
        Args:
            aligned_face: Aligned face image (112x112 BGR)
            
        Returns:
            512-D normalized embedding vector
        """
        # Preprocess
        blob = self.preprocess_for_recognition(aligned_face)
        
        # Run inference
        embedding = self.recognizer.run(None, {self.recognizer_input_name: blob})[0]
        
        # Normalize embedding (important for cosine similarity)
        embedding = embedding.flatten()
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding

    def get_embeddings(self, frame: np.ndarray) -> List[Dict]:
        """
        Main method: Detect all faces in frame and generate embeddings
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            List of dictionaries, each containing:
                - bbox: [x1, y1, x2, y2]
                - confidence: detection confidence
                - embedding: 512-D normalized vector
                - aligned_face: aligned face image (for debugging)
        """
        results = []
        
        # Step 1: Detect faces
        faces = self.detect_faces(frame)
        
        # Step 2: For each face, align and generate embedding
        for face in faces:
            bbox = face["bbox"]
            landmarks = face.get("landmarks", None)
            
            # Align face
            aligned_face = self.align_face(frame, bbox, landmarks)
            
            if aligned_face is not None and aligned_face.size > 0:
                # Generate embedding
                embedding = self.get_embedding(aligned_face)
                
                results.append({
                    "bbox": bbox,
                    "confidence": face["confidence"],
                    "embedding": embedding,
                    "aligned_face": aligned_face,
                })
        
        return results
    
    def get_embeddings_simple(self, frame: np.ndarray) -> List[Dict]:
        """
        Simplified version using InsightFace library directly
        Use this if ONNX manual implementation has issues
        
        Requires: from insightface.app import FaceAnalysis
        """
        # This method would use insightface library directly
        # Implementation left as alternative approach
        pass


# ============================================================================
# PRODUCTION NOTE
# ============================================================================
"""
IMPORTANT: This implementation provides a framework for SCRFD + ArcFace.

For production deployment, consider using the official InsightFace library
which handles SCRFD output parsing automatically:

    from insightface.app import FaceAnalysis
    
    app = FaceAnalysis(providers=providers)
    app.prepare(ctx_id=0, det_size=(640, 640))
    
    faces = app.get(frame)
    for face in faces:
        embedding = face.embedding  # 512-D vector
        bbox = face.bbox
        landmarks = face.kps  # 5 landmarks

The current implementation demonstrates the underlying concepts for
educational purposes and allows full control over the pipeline.
"""
