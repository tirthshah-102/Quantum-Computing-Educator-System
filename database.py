"""
MongoDB Database Manager for Quantum Computing Educator
Handles storage of concepts, research papers, and user learning history
"""

from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from datetime import datetime
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuantumDatabase:
    """MongoDB database manager for quantum computing education system"""
    
    def __init__(self, connection_string: str = "mongodb://localhost:27017/", db_name: str = "quantum_educator"):
        """
        Initialize MongoDB connection
        
        Args:
            connection_string: MongoDB connection URI
            db_name: Database name
        """
        try:
            self.client = MongoClient(connection_string, serverSelectionTimeoutMS=5000)
            # Test connection
            self.client.admin.command('ping')
            self.db = self.client[db_name]
            
            # Collections
            self.concepts = self.db["concepts"]
            self.papers = self.db["research_papers"]
            self.learning_history = self.db["learning_history"]
            self.learning_paths = self.db["learning_paths"]
            
            self._initialize_collections()
            logger.info("✅ Successfully connected to MongoDB")
            
        except ConnectionFailure as e:
            logger.warning(f"⚠️ MongoDB connection failed: {e}")
            logger.info("Using in-memory fallback storage")
            self.client = None
            self.db = None
            self._init_fallback_storage()
    
    def _init_fallback_storage(self):
        """Initialize in-memory fallback storage when MongoDB is unavailable"""
        self.concepts_fallback = []
        self.papers_fallback = []
        self.learning_history_fallback = []
        self.learning_paths_fallback = []
    
    def _initialize_collections(self):
        """Initialize collections with default quantum concepts"""
        if self.concepts.count_documents({}) == 0:
            default_concepts = [
                {
                    "name": "Superposition",
                    "description": "A quantum state where a qubit exists in multiple states simultaneously until measured",
                    "level": "beginner",
                    "category": "fundamental",
                    "created_at": datetime.now()
                },
                {
                    "name": "Entanglement",
                    "description": "A quantum phenomenon where qubits become correlated and the state of one affects the other instantly",
                    "level": "beginner",
                    "category": "fundamental",
                    "created_at": datetime.now()
                },
                {
                    "name": "Quantum Gates",
                    "description": "Operations that manipulate qubits, analogous to classical logic gates but with quantum properties",
                    "level": "intermediate",
                    "category": "circuits",
                    "created_at": datetime.now()
                },
                {
                    "name": "Quantum Algorithms",
                    "description": "Step-by-step procedures designed to solve problems on quantum computers",
                    "level": "advanced",
                    "category": "algorithms",
                    "created_at": datetime.now()
                },
                {
                    "name": "Quantum Error Correction",
                    "description": "Techniques to protect quantum information from decoherence and errors",
                    "level": "advanced",
                    "category": "error_correction",
                    "created_at": datetime.now()
                }
            ]
            self.concepts.insert_many(default_concepts)
            logger.info(f"✅ Initialized {len(default_concepts)} default quantum concepts")
    
    # === CONCEPTS MANAGEMENT ===
    
    def add_concept(self, concept_data: Dict) -> Optional[str]:
        """Add a new quantum concept to database"""
        try:
            concept_data["created_at"] = datetime.now()
            if self.concepts is not None:
                result = self.concepts.insert_one(concept_data)
                return str(result.inserted_id)
            else:
                self.concepts_fallback.append(concept_data)
                return f"fallback_{len(self.concepts_fallback)}"
        except Exception as e:
            logger.error(f"Error adding concept: {e}")
            return None
    
    def get_concept(self, name: str) -> Optional[Dict]:
        """Retrieve a concept by name"""
        try:
            if self.concepts is not None:
                return self.concepts.find_one({"name": name})
            else:
                for concept in self.concepts_fallback:
                    if concept.get("name") == name:
                        return concept
                return None
        except Exception as e:
            logger.error(f"Error retrieving concept: {e}")
            return None
    
    def get_all_concepts(self, level: Optional[str] = None) -> List[Dict]:
        """Retrieve all concepts, optionally filtered by level"""
        try:
            if self.concepts is not None:
                query = {"level": level} if level else {}
                return list(self.concepts.find(query))
            else:
                if level:
                    return [c for c in self.concepts_fallback if c.get("level") == level]
                return self.concepts_fallback
        except Exception as e:
            logger.error(f"Error retrieving concepts: {e}")
            return []
    
    # === RESEARCH PAPERS MANAGEMENT ===
    
    def add_paper(self, paper_data: Dict) -> Optional[str]:
        """Add a research paper summary"""
        try:
            paper_data["created_at"] = datetime.now()
            if self.papers is not None:
                result = self.papers.insert_one(paper_data)
                return str(result.inserted_id)
            else:
                self.papers_fallback.append(paper_data)
                return f"fallback_{len(self.papers_fallback)}"
        except Exception as e:
            logger.error(f"Error adding paper: {e}")
            return None
    
    def get_papers(self, limit: int = 10) -> List[Dict]:
        """Retrieve recent research papers"""
        try:
            if self.papers is not None:
                return list(self.papers.find().sort("created_at", -1).limit(limit))
            else:
                return self.papers_fallback[-limit:]
        except Exception as e:
            logger.error(f"Error retrieving papers: {e}")
            return []
    
    # === LEARNING HISTORY MANAGEMENT ===
    
    def add_learning_entry(self, user_id: str, question: str, answer: str, topic: str = "") -> Optional[str]:
        """Log a user's learning interaction"""
        try:
            entry = {
                "user_id": user_id,
                "question": question,
                "answer": answer,
                "topic": topic,
                "timestamp": datetime.now()
            }
            if self.learning_history is not None:
                result = self.learning_history.insert_one(entry)
                return str(result.inserted_id)
            else:
                self.learning_history_fallback.append(entry)
                return f"fallback_{len(self.learning_history_fallback)}"
        except Exception as e:
            logger.error(f"Error adding learning entry: {e}")
            return None
    
    def get_user_history(self, user_id: str, limit: int = 20) -> List[Dict]:
        """Retrieve user's learning history"""
        try:
            if self.learning_history is not None:
                return list(self.learning_history.find({"user_id": user_id})
                           .sort("timestamp", -1).limit(limit))
            else:
                user_entries = [e for e in self.learning_history_fallback 
                               if e.get("user_id") == user_id]
                return user_entries[-limit:]
        except Exception as e:
            logger.error(f"Error retrieving user history: {e}")
            return []
    
    # === LEARNING PATHS MANAGEMENT ===
    
    def save_learning_path(self, user_id: str, path_data: Dict) -> Optional[str]:
        """Save a generated learning path"""
        try:
            path_entry = {
                "user_id": user_id,
                "path": path_data,
                "created_at": datetime.now()
            }
            if self.learning_paths is not None:
                result = self.learning_paths.insert_one(path_entry)
                return str(result.inserted_id)
            else:
                self.learning_paths_fallback.append(path_entry)
                return f"fallback_{len(self.learning_paths_fallback)}"
        except Exception as e:
            logger.error(f"Error saving learning path: {e}")
            return None
    
    def get_learning_path(self, user_id: str) -> Optional[Dict]:
        """Retrieve user's learning path"""
        try:
            if self.learning_paths is not None:
                return self.learning_paths.find_one({"user_id": user_id}, 
                                                     sort=[("created_at", -1)])
            else:
                user_paths = [p for p in self.learning_paths_fallback 
                             if p.get("user_id") == user_id]
                return user_paths[-1] if user_paths else None
        except Exception as e:
            logger.error(f"Error retrieving learning path: {e}")
            return None
    
    def close(self):
        """Close database connection"""
        if self.client:
            self.client.close()
            logger.info("✅ MongoDB connection closed")


# Singleton instance
_db_instance = None

def get_db() -> QuantumDatabase:
    """Get or create database instance"""
    global _db_instance
    if _db_instance is None:
        _db_instance = QuantumDatabase()
    return _db_instance
