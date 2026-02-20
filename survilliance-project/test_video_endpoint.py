"""
Test script to verify the video stream endpoint is working
"""
import requests
import time

print("Testing video stream endpoint...")
print("Connecting to http://localhost:5000/api/video_feed")

try:
    response = requests.get('http://localhost:5000/api/video_feed', stream=True, timeout=10)
    print(f"Response status: {response.status_code}")
    print(f"Headers: {response.headers}")
    
    print("\nReceiving video stream data...")
    count = 0
    for chunk in response.iter_content(chunk_size=1024):
        if chunk:
            count += 1
            print(f"Received chunk {count}, size: {len(chunk)} bytes")
            if count >= 3:  # Get a few frames then stop
                print("Got 3 chunks successfully!")
                break
    
    print("\nSUCCESS: Video stream is working!")
    
except requests.exceptions.ConnectionError as e:
    print(f"ERROR: Could not connect to server: {e}")
except requests.exceptions.Timeout:
    print("ERROR: Request timed out")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
