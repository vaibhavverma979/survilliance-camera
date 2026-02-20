"""
API Key Verification Test Script
Tests each API key to verify it's working correctly
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

def test_gemini_key(key_name):
    """Test a specific Gemini API key"""
    api_key = os.getenv(key_name)
    
    if not api_key or api_key.strip() == '':
        print(f"[SKIP] {key_name} not configured")
        return False
    
    try:
        genai.configure(api_key=api_key)
        
        # Simple test
        model = genai.GenerativeModel('gemini-flash-latest')
        response = model.generate_content("Say 'API key is working' if you can read this.")
        
        print(f"[SUCCESS] {key_name} is valid!")
        print(f"  Response: {response.text[:50]}...")
        return True
    except Exception as e:
        print(f"[FAILED] {key_name} test failed: {e}")
        return False


def main():
    print("=" * 70)
    print(" API KEY VERIFICATION TEST (MULTI-KEY SETUP)")
    print("=" * 70)
    print()
    
    results = []
    
    keys_to_test = ['GEMINI_API_KEY_1', 'GEMINI_API_KEY_2', 'GEMINI_API_KEY_3']
    
    for key in keys_to_test:
        print(f"Testing {key}...")
        results.append((key, test_gemini_key(key)))
        print()
    
    print("=" * 70)
    print(" SUMMARY")
    print("=" * 70)
    
    for name, success in results:
        status = "✓ WORKING" if success else "✗ NOT CONFIGURED/FAILED"
        print(f"{name:20} : {status}")
    
    print()
    working_count = sum(1 for _, success in results if success)
    print(f"Working Keys: {working_count}/3")
    
    if working_count >= 1:
        print("\n[INFO] At least one API key is working - AI Agent can proceed!")
    if working_count == 3:
        print("[INFO] All 3 keys working - Full consensus mode enabled!")
    else:
        print("\n[WARNING] Some keys are missing or invalid. Agent will run with reduced capacity.")

if __name__ == "__main__":
    main()
