import cv2
import sys
import os
from pathlib import Path

# Add project root to path properly
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

from core.face_engine import FaceEngine
from database.milvus_client import VectorDB

def test():
    print("Direct Diagnostic Test...")
    try:
        engine = FaceEngine()
        db = VectorDB()
    except Exception as e:
        print(f"FAILED TO INITIALIZE: {e}")
        return
    
    # Try to find a photo to test with
    upload_dir = ROOT / "database" / "criminals"
    print(f"Searching in: {upload_dir}")
    photos = list(upload_dir.glob("**/*.jpg")) + list(upload_dir.glob("**/*.png"))
    
    if not photos:
        print(f"No photos found in {upload_dir} to test with!")
        return
        
    test_photo = str(photos[0])
    print(f"Testing with: {test_photo}")
    
    frame = cv2.imread(test_photo)
    if frame is None:
        print("Failed to read test photo.")
        return
        
    results = engine.get_embeddings(frame)
    print(f"Detected {len(results)} faces.")
    
    for res in results:
        matches = db.search_face(res['embedding'])
        if matches and matches[0]['is_match']:
            print(f"MATCH FOUND: {matches[0]['name']} (Score: {matches[0]['similarity']}%)")
        else:
            print(f"No match found in database for this face. Top score: {matches[0]['similarity'] if matches else 'None'}")

if __name__ == "__main__":
    test()
