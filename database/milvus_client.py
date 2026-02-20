"""
Milvus Vector Database Client
Handles high-speed vector similarity search for face matching
Capable of sub-millisecond search across millions of criminal records
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import sys
from pathlib import Path

# Import Milvus SDK
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
)

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from configs.config import MILVUS_CONFIG


class VectorDB:
    """
    High-performance vector database client for face embeddings
    Uses Milvus for sub-millisecond similarity search
    """

    def __init__(self):
        """Initialize connection to Milvus server"""
        print("[INFO] Connecting to Milvus Vector Database...")
        
        self.config = MILVUS_CONFIG
        self.collection_name = self.config["collection_name"]
        self.dimension = self.config["dimension"]
        
        # Connect to Milvus
        self._connect()
        
        # Create or load collection
        self.collection = self._get_or_create_collection()
        
        # Load collection into memory for fast search
        self.collection.load()
        
        print(f"[SUCCESS] Connected to Milvus! Collection '{self.collection_name}' ready.")
        print(f"[INFO] Current records in database: {self.collection.num_entities}")

    def _connect(self):
        """Establish connection to Milvus server"""
        try:
            connections.connect(
                alias="default",
                host=self.config["host"],
                port=self.config["port"],
            )
            print(f"[SUCCESS] Connected to Milvus at {self.config['host']}:{self.config['port']}")
        except Exception as e:
            print(f"[ERROR] Failed to connect to Milvus: {e}")
            print("\nMake sure Milvus is running! To start Milvus with Docker:")
            print("  docker-compose up -d")
            print("\nOr download docker-compose file:")
            print("  wget https://github.com/milvus-io/milvus/releases/download/v2.3.0/milvus-standalone-docker-compose.yml -O docker-compose.yml")
            raise

    def _get_or_create_collection(self) -> Collection:
        """
        Create collection if it doesn't exist, or load existing one
        
        Schema:
            - id: Primary key (int64, auto-generated)
            - person_id: Criminal/Person ID (string)
            - name: Person name (string)
            - embedding: 512-D face vector (float vector)
        """
        # Check if collection exists
        if utility.has_collection(self.collection_name):
            print(f"[INFO] Collection '{self.collection_name}' already exists, loading...")
            return Collection(self.collection_name)
        
        # Create new collection
        print(f"[INFO] Creating new collection '{self.collection_name}'...")
        
        # Define schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="person_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="name", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="Criminal faces database for surveillance system"
        )
        
        # Create collection
        collection = Collection(
            name=self.collection_name,
            schema=schema,
        )
        
        # Create index for fast vector search
        self._create_index(collection)
        
        return collection

    def _create_index(self, collection: Collection):
        """
        Create IVF_FLAT index for fast similarity search
        
        Index types explained:
        - IVF_FLAT: Inverted File with exact search (good accuracy, fast)
        - IVF_SQ8: Scalar Quantization (smaller memory, slightly less accurate)
        - HNSW: Hierarchical Navigable Small World (fastest, high memory)
        """
        print("[INFO] Creating vector index...")
        
        index_params = {
            "index_type": self.config["index_type"],
            "metric_type": self.config["metric_type"],
            "params": {"nlist": self.config["nlist"]},
        }
        
        collection.create_index(
            field_name="embedding",
            index_params=index_params,
        )
        
        print(f"[SUCCESS] Created {self.config['index_type']} index with {self.config['metric_type']} metric")

    def insert_face(
        self, person_id: str, name: str, embedding: np.ndarray
    ) -> bool:
        """
        Insert a single face embedding into the database
        
        Args:
            person_id: Unique identifier for the person (e.g., "CRM001234")
            name: Person's name
            embedding: 512-D normalized face embedding
            
        Returns:
            True if insertion successful
        """
        try:
            data = [
                [person_id],
                [name],
                [embedding.tolist()],
            ]
            
            self.collection.insert(data)
            
            # Flush to persist data
            self.collection.flush()
            
            print(f"[SUCCESS] Inserted face for {name} (ID: {person_id})")
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to insert face: {e}")
            return False

    def insert_faces_batch(
        self, person_ids: List[str], names: List[str], embeddings: List[np.ndarray]
    ) -> bool:
        """
        Insert multiple face embeddings in a single batch (faster)
        
        Args:
            person_ids: List of person IDs
            names: List of names
            embeddings: List of 512-D embeddings
            
        Returns:
            True if insertion successful
        """
        try:
            # Convert embeddings to list format
            embeddings_list = [emb.tolist() for emb in embeddings]
            
            data = [
                person_ids,
                names,
                embeddings_list,
            ]
            
            self.collection.insert(data)
            self.collection.flush()
            
            print(f"[SUCCESS] Inserted {len(person_ids)} faces in batch")
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to insert batch: {e}")
            return False

    def search_face(
        self, embedding: np.ndarray, top_k: int = 1
    ) -> List[Dict]:
        """
        Search for matching faces in the database (THIS IS THE CORE FUNCTION)
        
        Uses cosine similarity (Inner Product on normalized vectors)
        Returns matches with similarity > threshold from config
        
        Args:
            embedding: 512-D query embedding (must be normalized)
            top_k: Number of top matches to return
            
        Returns:
            List of matches, each containing:
                - person_id: Criminal ID
                - name: Person name
                - distance: Similarity score (higher = better match)
                - is_match: Boolean indicating if similarity > threshold
        """
        try:
            # Normalize embedding (critical for cosine similarity)
            embedding = embedding / np.linalg.norm(embedding)
            
            # Define search parameters
            search_params = {
                "metric_type": self.config["metric_type"],
                "params": {"nprobe": self.config["nprobe"]},
            }
            
            # Perform search
            results = self.collection.search(
                data=[embedding.tolist()],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                output_fields=["person_id", "name"],
            )
            
            # Parse results
            matches = []
            for hits in results:
                for hit in hits:
                    # For Inner Product (IP), higher is better
                    # Convert IP to cosine similarity (they're equivalent for normalized vectors)
                    similarity = hit.distance
                    
                    matches.append({
                        "person_id": hit.entity.get("person_id"),
                        "name": hit.entity.get("name"),
                        "similarity": float(similarity),
                        "is_match": similarity > MILVUS_CONFIG.get("similarity_threshold", 0.6),
                    })
            
            return matches
            
        except Exception as e:
            print(f"[ERROR] Search failed: {e}")
            return []

    def delete_face(self, person_id: str) -> bool:
        """
        Delete a person's face from the database
        
        Args:
            person_id: Person ID to delete
            
        Returns:
            True if deletion successful
        """
        try:
            expr = f'person_id == "{person_id}"'
            self.collection.delete(expr)
            self.collection.flush()
            
            print(f"[SUCCESS] Deleted face with ID: {person_id}")
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to delete: {e}")
            return False

    def clear_collection(self) -> bool:
        """
        Delete all records from the collection (USE WITH CAUTION!)
        
        Returns:
            True if successful
        """
        try:
            # Drop and recreate collection
            self.collection.drop()
            self.collection = self._get_or_create_collection()
            self.collection.load()
            
            print("[WARNING] All records deleted from collection!")
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to clear collection: {e}")
            return False

    def get_stats(self) -> Dict:
        """
        Get database statistics
        
        Returns:
            Dictionary with collection stats
        """
        try:
            stats = {
                "collection_name": self.collection_name,
                "total_entities": self.collection.num_entities,
                "dimension": self.dimension,
                "index_type": self.config["index_type"],
                "metric_type": self.config["metric_type"],
            }
            return stats
        except Exception as e:
            print(f"[ERROR] Failed to get stats: {e}")
            return {}

    def __del__(self):
        """Cleanup: Disconnect from Milvus"""
        try:
            connections.disconnect("default")
            print("[INFO] Disconnected from Milvus")
        except:
            pass


# ============================================================================
# USAGE EXAMPLE
# ============================================================================
"""
Example usage:

# Initialize database
db = VectorDB()

# Insert a criminal's face
embedding = face_engine.get_embedding(face_image)  # 512-D vector
db.insert_face(person_id="CRM001234", name="John Doe", embedding=embedding)

# Search for a match in live video
query_embedding = face_engine.get_embedding(detected_face)
matches = db.search_face(query_embedding, top_k=1)

if matches and matches[0]["is_match"]:
    print(f"THREAT DETECTED: {matches[0]['name']} (Similarity: {matches[0]['similarity']:.2f})")
else:
    print("Unknown person")

# Batch insert for efficiency
db.insert_faces_batch(
    person_ids=["CRM001", "CRM002", "CRM003"],
    names=["Alice", "Bob", "Charlie"],
    embeddings=[emb1, emb2, emb3]
)
"""
