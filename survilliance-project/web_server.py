"""
Web API Server for Criminal Photo Upload Portal
Handles photo uploads and adds face embeddings to the Milvus database
"""

from flask import Flask, request, jsonify, send_from_directory, Response, send_file
from flask_cors import CORS
import os
from pathlib import Path
import cv2
import numpy as np
from datetime import datetime
import json

# Import core modules from the surveillance system
from core.face_engine import FaceEngine
from database.milvus_client import VectorDB
from core.capture_manager import CaptureManager
from core.ai_agent import get_ai_agent
from ThreadedCamera import ThreadedCamera
import time
from collections import deque
import threading

# Debug log file
DEBUG_LOG = Path("web_server_debug.log")

def log_debug(msg):
    """Write debug message to both console and file"""
    import sys
    import datetime
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    print(full_msg)
    sys.stdout.flush()
    with open(DEBUG_LOG, 'a') as f:
        f.write(full_msg + "\n")

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend access

# Global state for surveillance
face_engine = None
vector_db = None
capture_manager = None
ai_agent = None
latest_matches = []  # Stores recent matches for the frontend
frame_buffer = {}  # Stores frames for auto-capture: {person_id: deque of frames}
current_face_count = 0  # Global face count for UI

# Video source configuration
# Format: { 'id': ThreadedCamera_Instance }
active_cameras = {}
camera_lock = threading.Lock()  # Lock for thread-safe camera operations
camera_files = {} # Store camera source info: { 'id': source }

# Upload directory
UPLOAD_DIR = Path("database/criminals")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def initialize_services():
    """Initialize face engine and database connection"""
    global face_engine, vector_db, capture_manager, ai_agent, active_cameras
    
    print("=" * 70)
    print(" CRIMINAL UPLOAD API SERVER")
    print("=" * 70)
    
    try:
        print("[INFO] Initializing Face Engine...")
        face_engine = FaceEngine()
        
        print("[INFO] Connecting to Vector Database...")
        vector_db = VectorDB()
        
        print("[INFO] Initializing Capture Manager...")
        capture_manager = CaptureManager()
        
        print("[INFO] Initializing AI Agent...")
        ai_agent = get_ai_agent()

        # Initialize default camera (0)
        print("[INFO] Initializing Default Camera 0...")
        default_cam = ThreadedCamera(source=0, auto_reconnect=True, reconnect_delay=5)
        active_cameras['0'] = default_cam
        camera_files['0'] = 0
        
        print("[SUCCESS] Services initialized successfully!")
        print("=" * 70)
        return True
    except Exception as e:
        print(f"[ERROR] Failed to initialize services: {e}")
        return False


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'face_engine': face_engine is not None,
        'database': vector_db is not None,
        'face_count': current_face_count,
        'active_cameras': len(active_cameras)
    })

# ... (API endpoints for criminal upload remain unchanged) ...

@app.route('/api/upload_criminal', methods=['POST'])
def upload_criminal():
    """
    Upload multiple criminal photos and add to database
    """
    try:
        # Validate files upload
        if 'photo' not in request.files and 'photos' not in request.files:
            return jsonify({
                'success': False,
                'message': 'No photo files provided'
            }), 400
        
        # Support both 'photo' and 'photos' keys
        photo_files = request.files.getlist('photos') if 'photos' in request.files else request.files.getlist('photo')
        
        if not photo_files or all(f.filename == '' for f in photo_files):
            return jsonify({
                'success': False,
                'message': 'No files selected'
            }), 400
        
        # Get form data
        criminal_id = request.form.get('criminal_id', '').strip()
        full_name = request.form.get('full_name', '').strip()
        age = request.form.get('age', '').strip()
        gender = request.form.get('gender', '').strip()
        crimes = request.form.get('crimes', '').strip()
        notes = request.form.get('notes', '').strip()
        
        if not criminal_id or not full_name:
            return jsonify({
                'success': False,
                'message': 'Criminal ID and Full Name are required'
            }), 400
        
        # Create criminal directory
        criminal_dir = UPLOAD_DIR / criminal_id
        criminal_dir.mkdir(parents=True, exist_ok=True)
        
        saved_photos = []
        embeddings = []
        
        allowed_extensions = {'.jpg', '.jpeg', '.png'}
        
        for i, photo_file in enumerate(photo_files):
            if photo_file.filename == '': continue
            
            file_ext = Path(photo_file.filename).suffix.lower()
            if file_ext not in allowed_extensions: continue
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            photo_filename = f"{criminal_id}_{timestamp}_{i}{file_ext}"
            photo_path = criminal_dir / photo_filename
            photo_file.save(str(photo_path))
            
            # Process for embedding
            image = cv2.imread(str(photo_path))
            if image is not None:
                detections = face_engine.get_embeddings(image)
                if detections:
                    embeddings.append(detections[0]['embedding'])
                    saved_photos.append(str(photo_path))
                    print(f"[INFO] Processed photo {i+1}: {photo_path}")
        
        if not embeddings:
            return jsonify({
                'success': False,
                'message': 'No faces detected in any of the uploaded photos.'
            }), 400
        
        # Save metadata
        metadata = {
            'criminal_id': criminal_id,
            'name': full_name,
            'age': age,
            'gender': gender,
            'crimes': crimes,
            'notes': notes,
            'photo_paths': saved_photos,
            'upload_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'num_photos': len(saved_photos)
        }
        
        metadata_path = criminal_dir / f"{criminal_id}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Insert all embeddings into vector database
        print(f"[INFO] Adding {len(embeddings)} embeddings to vector database...")
        success_count = 0
        for emb in embeddings:
            if vector_db.insert_face(person_id=criminal_id, name=full_name, embedding=emb):
                success_count += 1
        
        return jsonify({
            'success': True,
            'message': f'Criminal record added with {success_count} photos',
            'data': {
                'criminal_id': criminal_id,
                'name': full_name,
                'photos_saved': len(saved_photos)
            }
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Upload failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/cameras', methods=['GET'])
def get_cameras():
    """Get list of active cameras"""
    cameras_list = []
    with camera_lock:
        for cam_id, source in camera_files.items():
            cameras_list.append({
                'id': cam_id,
                'source': source,
                'status': 'active' if cam_id in active_cameras and active_cameras[cam_id].isOpened() else 'error'
            })
    return jsonify({'success': True, 'cameras': cameras_list})

@app.route('/api/config/camera', methods=['POST'])
def add_camera_source():
    """Add a new camera source"""
    global active_cameras, camera_files
    
    data = request.json
    source = data.get('source')
    
    if source is None:
        return jsonify({'success': False, 'message': 'Source is required'}), 400
        
    # Determine if source is index (int) or URL (str)
    try:
        new_source = int(source)
    except ValueError:
        new_source = source

    # Generate a simple ID
    cam_id = str(len(active_cameras) + 1)
    # Check if we can reuse an ID? simpler to just increment for now or use timestamp
    cam_id = str(int(time.time())) 
        
    print(f"[INFO] Adding new camera source: {new_source} with ID: {cam_id}")
    
    with camera_lock:
        try:
            new_cam = ThreadedCamera(source=new_source, auto_reconnect=True, reconnect_delay=5)
            # Give it a moment? ThreadedCamera starts immediately.
            active_cameras[cam_id] = new_cam
            camera_files[cam_id] = new_source
            
            return jsonify({
                'success': True, 
                'message': f'Camera added successfully', 
                'camera': {'id': cam_id, 'source': new_source}
            }), 200
        except Exception as e:
            return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/cameras/remove', methods=['POST'])
def remove_camera():
    """Remove a camera by ID"""
    data = request.json
    cam_id = data.get('id')
    
    if not cam_id:
        return jsonify({'success': False, 'message': 'Camera ID required'}), 400
        
    with camera_lock:
        if cam_id in active_cameras:
            cam = active_cameras.pop(cam_id)
            cam.stop()
            if cam_id in camera_files:
                del camera_files[cam_id]
            return jsonify({'success': True, 'message': 'Camera removed'}), 200
        else:
            return jsonify({'success': False, 'message': 'Camera not found'}), 404


def generate_frames(camera_id='0'):
    """Video streaming generator function using ThreadedCamera."""
    global latest_matches, frame_buffer, active_cameras
    
    # log_debug(f"[VIDEO] generate_frames(id={camera_id}) starting")
    
    while True:
        frame = None
        with camera_lock:
             cam = active_cameras.get(camera_id)
             if cam and cam.isOpened():
                 success, frame = cam.read()
                 if not success: frame = None
        
        if frame is None:
            # If camera is missing or failed, send a placeholder or wait
            time.sleep(0.1)
            # Optional: send a blank frame or "Connecting..." frame
            continue
            
        h, w = frame.shape[:2]
        
        try:
             # Process for matches only if this is the "main" camera? 
             # OR process all? For performance, maybe only process camera '0' or active one?
             # For now, let's process ALL frames but be mindful of CPU.
             # If we have many cameras, we might want to skip frames or only detect on one.
             
             # Optimization: Only run face detection on Camera 0 for now to save resources
             # OR run on all but skip frames.
             
            if camera_id == '0' or True: # Enable for all for now
                # Process full frame for better detection
                results = face_engine.get_embeddings(frame)
                face_count = len(results)
                
                # Only update global count from main camera to avoid jitter?
                global current_face_count
                if camera_id == '0':
                    current_face_count = face_count
                
                # log_debug(f"[STREAM {camera_id}] Detected {face_count} faces")

                current_matches = []
                
                for res in results:
                    bbox = res['bbox']
                    embedding = res['embedding']
                    
                    # Bbox is already in original frame coordinates
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    
                    matches = vector_db.search_face(embedding)
                    name = "Unknown"
                    color = (0, 255, 0) # Green for unknown
                    similarity_pct = 0
                    
                    if matches and matches[0]['is_match']:
                        match_data = matches[0]
                        p_id = match_data['person_id']
                        name = match_data['name']
                        similarity_pct = int(match_data['similarity'] * 100)
                        color = (0, 0, 255) # Red for matched criminal
                        
                        # Add to frame buffer (global buffer, keyed by person ID)
                        if p_id not in frame_buffer:
                            frame_buffer[p_id] = deque(maxlen=10)
                        frame_buffer[p_id].append(frame.copy())
                        
                        # Fetch extra details
                        crimes = "N/A"
                        metadata_path = UPLOAD_DIR / p_id / f"{p_id}_metadata.json"
                        if metadata_path.exists():
                            try:
                                with open(metadata_path, 'r') as f:
                                    meta = json.load(f)
                                    crimes = meta.get('crimes', 'N/A')
                            except: pass

                        match_event = {
                            'id': p_id,
                            'name': name,
                            'similarity': similarity_pct,
                            'crimes': crimes,
                            'timestamp': datetime.now().strftime('%H:%M:%S'),
                            'bbox': [x1, y1, x2, y2],
                            'ai_score': None,
                            'camera_id': camera_id
                        }
                        current_matches.append(match_event)
                        log_debug(f"[MATCH] Cam {camera_id} match: {name} ({similarity_pct}%)")
                        
                        # Update global latest matches
                        existing = next((m for m in latest_matches if m['id'] == p_id), None)
                        if existing:
                            existing.update(match_event)
                        else:
                            latest_matches.insert(0, match_event)
                        
                        if len(latest_matches) > 10:
                            latest_matches.pop()

                        # Trigger Auto-Capture (Global Manager)
                        if capture_manager and capture_manager.should_capture(p_id):
                            evidence_frames = list(frame_buffer.get(p_id, []))
                            if not evidence_frames: evidence_frames = [frame.copy()]
                            while len(evidence_frames) < 3: evidence_frames.append(frame.copy())
                                
                            def run_ai_verification(frames_list, pid, nm, evt):
                                try:
                                    log_debug(f"[EVENT] Starting background auto-capture/AI for {nm}")
                                    caps = capture_manager.capture_sequence(frames_list, pid, nm)
                                    
                                    if ai_agent and ai_agent.enabled and caps:
                                        ref = None
                                        m_path = UPLOAD_DIR / pid / f"{pid}_metadata.json"
                                        if m_path.exists():
                                            with open(m_path, 'r') as mf:
                                                m_data = json.load(mf)
                                                if m_data.get('photo_paths'):
                                                    ref = m_data['photo_paths'][0]
                                        
                                        if ref and os.path.exists(ref):
                                            res = ai_agent.verify_match(ref, caps[0])
                                            evt['ai_score'] = int(res.get('consensus_score', 0) * 100)
                                            print(f"[AI AGENT] Verification complete for {nm}: {evt['ai_score']}%")
                                except Exception as e:
                                    print(f"[ERROR] Background AI task failed: {e}")

                            threading.Thread(target=run_ai_verification, args=(evidence_frames, p_id, name, match_event), daemon=True).start()

                        # Visualizations
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{name} ({similarity_pct}%)"
                        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        
                        if match_event.get('ai_score'):
                            ai_label = f"AI VERIFIED: {match_event['ai_score']}%"
                            cv2.putText(frame, ai_label, (x1, y2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                        if similarity_pct > 70:
                            overlay = frame.copy()
                            cv2.rectangle(overlay, (x2 + 10, y1), (x2 + 200, y1 + 80), (0, 0, 0), -1)
                            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
                            cv2.putText(frame, f"ID: {p_id}", (x2 + 15, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                            cv2.putText(frame, "STATUS: WANTED", (x2 + 15, y1 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # Draw Camera ID
            cv2.putText(frame, f"CAM {camera_id}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
        except Exception as e:
            # print(f"[ERROR] Inference error in stream {camera_id}: {e}")
            pass

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/api/video_feed')
def video_feed():
    """Video streaming route. Supports ?cam_id=X"""
    camera_id = request.args.get('cam_id', '0')
    return Response(generate_frames(camera_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/latest_matches', methods=['GET'])
def get_latest_matches():
    """Returns the latest detected criminal matches"""
    return jsonify({
        'success': True,
        'matches': latest_matches
    })


@app.route('/api/detections', methods=['GET'])
def get_detections():
    """Returns recent auto-capture detections"""
    return jsonify({
        'success': True,
        'detections': capture_manager.get_recent_detections()
    })


@app.route('/api/detections/<path:path>', methods=['GET'])
def serve_detection_file(path):
    """Serve a detection image file"""
    return send_from_directory('database/detections', path)


@app.route('/api/detections/clear', methods=['POST'])
def clear_detections():
    """Clear all detections"""
    try:
        count = capture_manager.clear_all_detections()
        return jsonify({'success': True, 'message': f'Cleared {count} records'})
    except Exception as e:
        print(f"[ERROR] Failed to clear detections: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/criminal_photo/<criminal_id>', methods=['GET'])
def get_criminal_photo(criminal_id):
    """Serve the reference photo for a criminal"""
    try:
        criminal_dir = UPLOAD_DIR / criminal_id
        if not criminal_dir.exists():
            # Try to see if it's an absolute path that was passed
            if os.path.isabs(criminal_id) and os.path.exists(criminal_id):
                return send_file(criminal_id, mimetype='image/jpeg')
            return jsonify({'success': False, 'message': 'Criminal not found'}), 404
            
        metadata_file = criminal_dir / f"{criminal_id}_metadata.json"
        if not metadata_file.exists():
            return jsonify({'success': False, 'message': 'Metadata not found'}), 404
            
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
            
        # Support both old and new metadata formats
        photo_path_str = None
        if metadata.get('photo_paths') and len(metadata['photo_paths']) > 0:
            photo_path_str = metadata['photo_paths'][0]
        elif metadata.get('photo_path'):
            photo_path_str = metadata['photo_path']
            
        if not photo_path_str:
            return jsonify({'success': False, 'message': 'No photo available'}), 404
            
        photo_path = Path(photo_path_str)
        if not photo_path.exists():
            # Try relative to criminal dir
            photo_path = criminal_dir / photo_path.name
            if not photo_path.exists():
                return jsonify({'success': False, 'message': f'Photo file missing: {photo_path_str}'}), 404
            
        return send_file(str(photo_path), mimetype='image/jpeg')
        
    except Exception as e:
        print(f"[ERROR] Failed to serve criminal photo: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/verify_evidence', methods=['POST'])
def verify_evidence():
    """
    Manually verify evidence image against criminal reference using AI Agent
    """
    try:
        data = request.get_json()
        criminal_id = data.get('criminal_id')
        evidence_path = data.get('evidence_path')
        
        if not criminal_id or not evidence_path:
            return jsonify({
                'success': False,
                'message': 'Missing criminal_id or evidence_path'
            }), 400
        
        # Check if AI agent is enabled
        if not ai_agent or not ai_agent.enabled:
            return jsonify({
                'success': False,
                'message': 'AI Agent not enabled. Please configure API keys in .env file'
            }), 503
        
        # Get reference photo from metadata
        metadata_path = UPLOAD_DIR / criminal_id / f"{criminal_id}_metadata.json"
        if not metadata_path.exists():
            return jsonify({
                'success': False,
                'message': f'Criminal record not found: {criminal_id}'
            }), 404
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        if metadata.get('photo_paths') and len(metadata['photo_paths']) > 0:
            reference_photo = metadata['photo_paths'][0]
        elif metadata.get('photo_path'):
            reference_photo = metadata['photo_path']
        else:
            return jsonify({
                'success': False,
                'message': 'No reference photos available for this criminal'
            }), 404
        
        # Verify paths exist
        if not os.path.exists(reference_photo):
            return jsonify({
                'success': False,
                'message': 'Reference photo file not found'
            }), 404
        
        if not os.path.exists(evidence_path):
            # Try resolving relative to detections dir
            potential_path = Path("database/detections") / evidence_path
            if potential_path.exists():
                evidence_path = str(potential_path)
            else:
                return jsonify({
                    'success': False,
                    'message': 'Evidence photo file not found'
                }), 404
        
        # Run AI verification
        print(f"[INFO] Running AI verification: {criminal_id}")
        print(f"[INFO] Reference: {reference_photo}")
        print(f"[INFO] Evidence: {evidence_path}")
        
        result = ai_agent.verify_match(reference_photo, evidence_path)
        
        if result.get('success'):
            return jsonify({
                'success': True,
                'criminal_name': metadata.get('name', 'Unknown'),
                'is_match': result.get('is_match', False),
                'consensus_score': result.get('consensus_score', 0.0),
                'match_votes': result.get('match_votes', 0),
                'total_agents': result.get('total_agents', 0),
                'average_confidence': result.get('average_confidence', 0.0),
                'individual_results': result.get('individual_results', []),
                'reference_photo': reference_photo,
                'evidence_photo': evidence_path
            })
        else:
            return jsonify({
                'success': False,
                'message': result.get('message', 'AI verification failed')
            }), 500
            
    except Exception as e:
        print(f"[ERROR] AI verification failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500


@app.route('/api/criminals', methods=['GET'])
def list_criminals():
    """List all criminals in the database"""
    try:
        criminals = []
        
        for criminal_dir in UPLOAD_DIR.iterdir():
            if criminal_dir.is_dir():
                metadata_file = criminal_dir / f"{criminal_dir.name}_metadata.json"
                
                if metadata_file.exists():
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                        criminals.append(metadata)
        
        return jsonify({
            'success': True,
            'count': len(criminals),
            'criminals': criminals
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Failed to list criminals: {e}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500


@app.route('/api/criminals/<criminal_id>', methods=['GET'])
def get_criminal_details(criminal_id):
    """Get full details for a specific criminal"""
    try:
        criminal_dir = UPLOAD_DIR / criminal_id
        if not criminal_dir.exists():
            return jsonify({'success': False, 'message': 'Criminal not found'}), 404
            
        metadata_file = criminal_dir / f"{criminal_id}_metadata.json"
        if not metadata_file.exists():
            return jsonify({'success': False, 'message': 'Metadata file missing'}), 404
            
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
            
        return jsonify({
            'success': True,
            'metadata': metadata
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Failed to get criminal details: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/verify_image', methods=['POST'])
def verify_image():
    """
    Verify an uploaded image against a criminal's reference photo
    """
    try:
        # Check if AI agent is enabled
        if not ai_agent or not ai_agent.enabled:
            return jsonify({
                'success': False,
                'message': 'AI Agent not enabled. Please configure API keys in .env file'
            }), 503

        # Get form data
        criminal_id = request.form.get('criminal_id')
        if not criminal_id:
            return jsonify({
                'success': False,
                'message': 'Criminal ID is required'
            }), 400

        # Get file
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'message': 'No image file provided'
            }), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({
                'success': False,
                'message': 'No image file selected'
            }), 400

        # Save temporary file
        temp_dir = Path("database/temp_uploads")
        temp_dir.mkdir(exist_ok=True, parents=True) # Ensure database/ exists
        temp_path = temp_dir / f"verify_{datetime.now().strftime('%Y%m%d%H%M%S')}_{file.filename}"
        file.save(str(temp_path))

        try:
            # Get reference photo from metadata
            metadata_path = UPLOAD_DIR / criminal_id / f"{criminal_id}_metadata.json"
            if not metadata_path.exists():
                return jsonify({
                    'success': False,
                    'message': f'Criminal record not found: {criminal_id}'
                }), 404
            
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            if metadata.get('photo_paths') and len(metadata['photo_paths']) > 0:
                reference_photo = metadata['photo_paths'][0]
            elif metadata.get('photo_path'):
                reference_photo = metadata['photo_path']
            else:
                return jsonify({
                    'success': False,
                    'message': 'No reference photos available for this criminal'
                }), 404
            
            if not os.path.exists(reference_photo):
                return jsonify({
                    'success': False,
                    'message': 'Reference photo file not found'
                }), 404

            # Run AI verification
            print(f"[INFO] Running AI Match Lab verification: {criminal_id}")
            result = ai_agent.verify_match(reference_photo, str(temp_path))
            
            if result.get('success'):
                return jsonify({
                    'success': True,
                    'criminal_name': metadata.get('name', 'Unknown'),
                    'is_match': result.get('is_match', False),
                    'consensus_score': result.get('consensus_score', 0.0),
                    'match_votes': result.get('match_votes', 0),
                    'total_agents': result.get('total_agents', 0),
                    'average_confidence': result.get('average_confidence', 0.0),
                    'individual_results': result.get('individual_results', [])
                })
            else:
                return jsonify({
                    'success': False,
                    'message': result.get('message', 'AI verification failed')
                }), 500

        finally:
            # Cleanup temp file
            if temp_path.exists():
                os.remove(temp_path)

    except Exception as e:
        print(f"[ERROR] AI image verification failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500




@app.route('/api/stream_config', methods=['GET'])
def get_stream_config():
    """Get current video stream configuration"""
    return jsonify({
        'success': True,
        'source_type': video_source_type,
        'source': current_video_source,
        'is_connected': active_camera.isOpened() if active_camera else False
    })


@app.route('/api/set_stream', methods=['POST'])
def set_stream():
    """Change video stream source"""
    global current_video_source, video_source_type, active_camera
    
    try:
        data = request.get_json()
        new_source_type = data.get('source_type', 'webcam')
        new_source = data.get('source')
        
        if new_source is None:
            return jsonify({
                'success': False,
                'message': 'Source parameter is required'
            }), 400
        
        # Convert to integer if it's a camera index
        if new_source_type == 'webcam':
            try:
                new_source = int(new_source)
            except ValueError:
                return jsonify({
                    'success': False,
                    'message': 'Webcam source must be a valid integer (0, 1, 2, ...)'
                }), 400
        
        # Stop existing camera
        with camera_lock:
            if active_camera is not None:
                print(f"[INFO] Stopping current camera stream...")
                active_camera.stop()
                active_camera = None
                time.sleep(0.5)  # Allow cleanup
            
            # Initialize new camera
            print(f"[INFO] Switching to new source: {new_source} ({new_source_type})")
            active_camera = ThreadedCamera(source=new_source, auto_reconnect=True, reconnect_delay=5)
            time.sleep(1.0)  # Give camera time to initialize
            
            if not active_camera.isOpened():
                active_camera.stop()
                active_camera = None
                return jsonify({
                    'success': False,
                    'message': f'Failed to connect to {new_source_type} source: {new_source}'
                }), 500
            
            # Update global config
            current_video_source = new_source
            video_source_type = new_source_type
        
        return jsonify({
            'success': True,
            'message': f'Stream source updated successfully',
            'current_source': str(new_source),
            'source_type': new_source_type
        })
        
    except Exception as e:
        print(f"[ERROR] Failed to change stream: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500


@app.route('/', methods=['GET'])
def serve_dashboard():
    """Serve the management dashboard"""
    return send_from_directory('web', 'index.html')


@app.route('/<path:path>', methods=['GET'])
def serve_static(path):
    """Serve static files from the web directory"""
    return send_from_directory('web', path)


def main():
    """Start the web server"""
    if not initialize_services():
        print("[ERROR] Failed to initialize services. Exiting.")
        return
    
    print("\n[INFO] Starting web server on http://localhost:5000")
    print("[INFO] Access the upload portal at: http://localhost:5000/\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)


if __name__ == '__main__':
    main()
