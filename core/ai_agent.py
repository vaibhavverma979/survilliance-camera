"""
AI Agent Verification System
Uses multiple Gemini models for consensus-based face matching
"""

import os
import base64
from pathlib import Path
from typing import List, Dict, Optional
import google.generativeai as genai
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()


class AIAgent:
    """Multi-model AI verification for face matching"""
    
    def __init__(self):
        """Initialize the AI Agent with three Gemini instances"""
        self.api_keys = [
            os.getenv('GEMINI_API_KEY_1'),
            os.getenv('GEMINI_API_KEY_2'),
            os.getenv('GEMINI_API_KEY_3')
        ]
        
        self.models = []
        for i, key in enumerate(self.api_keys):
            if key and key.strip():
                # Configure for this specific key
                genai.configure(api_key=key)
                # Use same model for consistency, or vary if desired (e.g. flash/pro)
                # Using latest stable flash model
                model_name = 'gemini-flash-latest' 
                self.models.append({
                    'name': f'Agent-{i+1}',
                    'model': genai.GenerativeModel(model_name),
                    'key_index': i
                })
        
        self.enabled = len(self.models) >= 1
        print(f"[INFO] AI Agent initialized with {len(self.models)} verification models")
    
    def encode_image(self, image_path: str) -> str:
        """Encode image to base64"""
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    
    def verify_match(self, reference_image_path: str, captured_image_path: str) -> Dict:
        """
        Verify if two face images match using AI consensus
        
        Args:
            reference_image_path: Path to the criminal's reference photo
            captured_image_path: Path to the newly captured photo
            
        Returns:
            Dict with verification results
        """
        if not self.enabled:
            return {
                'success': False,
                'message': 'AI Agent not enabled',
                'consensus_score': 0.0
            }
        
        # Prepare prompt
        prompt = """You are a face verification expert. Compare these two face images and determine if they show the same person.

Analyze:
1. Facial structure (bone structure, face shape)
2. Key features (eyes, nose, mouth, ears)
3. Unique markers (scars, moles, facial hair)
4. Age consistency

Respond ONLY with a JSON object:
{
    "is_match": true/false,
    "confidence": 0.0-1.0,
    "reasoning": "brief explanation"
}"""
        
        results = []
        
        # Get verification from each model
        for agent in self.models:
            try:
                # Configure for this specific key
                genai.configure(api_key=self.api_keys[agent['key_index']])
                
                # Generate content with images
                response = agent['model'].generate_content([
                    prompt,
                    {
                        'mime_type': 'image/jpeg',
                        'data': Path(reference_image_path).read_bytes()
                    },
                    {
                        'mime_type': 'image/jpeg',
                        'data': Path(captured_image_path).read_bytes()
                    }
                ])
                
                # Parse JSON response
                text = response.text.strip()
                # Extract JSON from markdown code blocks if present
                if '```json' in text:
                    text = text.split('```json')[1].split('```')[0].strip()
                elif '```' in text:
                    text = text.split('```')[1].split('```')[0].strip()
                
                result = json.loads(text)
                result['agent'] = agent['name']
                results.append(result)
                
                print(f"[INFO] {agent['name']}: {result['is_match']} ({result['confidence']:.2%})")
                
            except Exception as e:
                print(f"[WARNING] {agent['name']} verification failed: {e}")
                continue
        
        if not results:
            return {
                'success': False,
                'message': 'All verifications failed',
                'consensus_score': 0.0
            }
        
        # Calculate consensus
        match_votes = sum(1 for r in results if r['is_match'])
        avg_confidence = sum(r['confidence'] for r in results) / len(results)
        consensus_score = (match_votes / len(results)) * avg_confidence
        
        return {
            'success': True,
            'is_match': match_votes > len(results) / 2,  # Majority vote
            'consensus_score': consensus_score,
            'match_votes': match_votes,
            'total_agents': len(results),
            'average_confidence': avg_confidence,
            'individual_results': results
        }


# Singleton instance
_agent_instance = None

def get_ai_agent() -> AIAgent:
    """Get or create the AI Agent singleton"""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = AIAgent()
    return _agent_instance
