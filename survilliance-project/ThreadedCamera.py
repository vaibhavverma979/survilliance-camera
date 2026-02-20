"""
ThreadedCamera.py - Multithreaded RTSP Camera Handler
Handles live RTSP network streams with automatic reconnection and minimal buffer lag
"""

import cv2
import threading
import time


class ThreadedCamera:
    """
    A threaded camera class that reads frames in the background
    to prevent buffer buildup and lag issues with RTSP streams
    """
    
    def __init__(self, source, auto_reconnect=True, reconnect_delay=5):
        """
        Initialize the threaded camera
        
        Args:
            source: Video source (RTSP URL, camera index, or video file)
            auto_reconnect: Whether to automatically reconnect on stream failure
            reconnect_delay: Seconds to wait before reconnection attempt
        """
        self.source = source
        self.auto_reconnect = auto_reconnect
        self.reconnect_delay = reconnect_delay
        
        # Thread control
        self.stopped = False
        self.thread = None
        
        # Latest frame storage (only most recent frame is kept)
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        
        # Connection status
        self.is_connected = False
        self.cap = None
        
        # Initialize capture
        self._initialize_capture()
        
        # Start the background thread
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        
        print(f"[ThreadedCamera] Started background thread for source: {source}")
    
    def _initialize_capture(self):
        """Initialize or reinitialize the video capture"""
        try:
            # Release existing capture if any
            if self.cap is not None:
                self.cap.release()
            
            # Open new capture
            print(f"[ThreadedCamera] Connecting to: {self.source}")
            self.cap = cv2.VideoCapture(self.source)
            
            # Set buffer size to minimum (if supported)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            if self.cap.isOpened():
                self.is_connected = True
                print("[ThreadedCamera] ✓ Connection successful")
                return True
            else:
                self.is_connected = False
                print("[ThreadedCamera] ✗ Failed to open video source")
                return False
                
        except Exception as e:
            self.is_connected = False
            print(f"[ThreadedCamera] ✗ Connection error: {e}")
            return False
    
    def _update(self):
        """
        Background thread function that continuously reads frames
        This runs in a separate thread to prevent blocking
        """
        consecutive_failures = 0
        max_consecutive_failures = 30  # Allow 30 failures before reconnecting
        
        while not self.stopped:
            # Check if we need to reconnect
            if not self.is_connected:
                if self.auto_reconnect:
                    print(f"[ThreadedCamera] Waiting {self.reconnect_delay}s before reconnect...")
                    time.sleep(self.reconnect_delay)
                    self._initialize_capture()
                    consecutive_failures = 0
                else:
                    break
            
            # Try to read a frame
            if self.cap is not None and self.is_connected:
                ret, frame = self.cap.read()
                
                if ret:
                    # Successfully read frame - update latest_frame
                    with self.frame_lock:
                        self.latest_frame = frame
                    consecutive_failures = 0
                else:
                    # Failed to read frame
                    consecutive_failures += 1
                    
                    if consecutive_failures >= max_consecutive_failures:
                        print(f"[ThreadedCamera] ✗ Stream lost ({consecutive_failures} failures)")
                        self.is_connected = False
                        consecutive_failures = 0
                    
                    time.sleep(0.01)  # Brief pause on failure
            else:
                time.sleep(0.1)  # Wait before retry
        
        # Cleanup on exit
        if self.cap is not None:
            self.cap.release()
        print("[ThreadedCamera] Background thread stopped")
    
    def read(self):
        """
        Get the latest frame
        
        Returns:
            tuple: (bool, frame) - (success, latest_frame)
                   Returns (False, None) if no frame available
        """
        with self.frame_lock:
            if self.latest_frame is not None:
                return True, self.latest_frame.copy()
            else:
                return False, None
    
    def isOpened(self):
        """Check if the camera is connected"""
        return self.is_connected
    
    def stop(self):
        """Stop the background thread and release resources"""
        print("[ThreadedCamera] Stopping camera thread...")
        self.stopped = True
        
        # Wait for thread to finish
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        
        # Release capture
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        print("[ThreadedCamera] Camera stopped and resources released")
    
    def __del__(self):
        """Destructor - ensure cleanup on garbage collection"""
        self.stop()
