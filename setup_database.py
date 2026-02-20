"""
Setup Script for Populating Criminal Database
Use this script to add known criminals to the Milvus database
"""

import cv2
import numpy as np
from pathlib import Path
import sys

from core.face_engine import FaceEngine
from database.milvus_client import VectorDB


def add_criminal_from_image(db: VectorDB, engine: FaceEngine, image_path: str, person_id: str, name: str):
    """Add a criminal's face from an image file"""
    # Verify file existence first
    if not Path(image_path).exists():
        print(f"[ERROR] File does not exist: {image_path}")
        return False

    # Use imdecode to handle Windows paths with special characters/spaces
    try:
        # Read file as binary
        with open(image_path, "rb") as f:
            file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"[ERROR] Exception reading file: {e}")
        img = None

    if img is None:
        print(f"[ERROR] Could not load image (corrupt or format not supported): {image_path}")
        return False
    
    # Get face embedding
    detections = engine.get_embeddings(img)
    
    if not detections:
        print(f"[ERROR] No face detected in {image_path}")
        return False
    
    if len(detections) > 1:
        print(f"[WARNING] Multiple faces detected, using first one")
    
    embedding = detections[0]["embedding"]
    
    # Insert into database
    success = db.insert_face(person_id, name, embedding)
    return success


def main():
    """Interactive database setup"""
    print("="*70)
    print(" CRIMINAL DATABASE SETUP")
    print("="*70)
    
    # Initialize components
    engine = FaceEngine()
    db = VectorDB()
    
    print("\nAdd criminals to the database")
    print("Enter 'done' when finished\n")
    
    while True:
        person_id = input("Criminal ID (e.g., CRM001): ").strip()
        if person_id.lower() == 'done':
            break
        
        name = input("Name: ").strip()
        print("Enter image path (or press Enter to open file dialog):")
        image_path_input = input("Image path: ").strip()
        
        if not image_path_input:
            try:
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk()
                root.withdraw()
                root.attributes('-topmost', True)
                image_path = filedialog.askopenfilename(
                    title="Select Criminal Image",
                    filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
                )
                root.destroy()
                if not image_path:
                    print("No file selected.")
                    continue
                print(f"Selected: {image_path}")
            except Exception as e:
                print(f"File dialog error: {e}")
                continue
        else:
            image_path = image_path_input.strip('"').strip("'")
        
        if add_criminal_from_image(db, engine, image_path, person_id, name):
            print(f"[SUCCESS] Added {name} to database\n")
        else:
            print(f"[FAILED] Could not add {name}\n")
    
    # Show stats
    stats = db.get_stats()
    print(f"\nDatabase now contains {stats['total_entities']} records")


if __name__ == "__main__":
    main()
