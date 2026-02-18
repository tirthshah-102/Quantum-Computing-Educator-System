"""
FAISS Vector Search Engine for Quantum Computing Educator
Uses sentence-transformers for semantic search of quantum concepts
"""

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple
import pickle
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuantumSemanticSearch:
    """Semantic search engine for quantum computing concepts using FAISS"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize semantic search engine
        
        Args:
            model_name: Sentence transformer model name
        """
        logger.info(f"🔄 Loading sentence transformer model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        # Initialize FAISS index
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = []
        self.metadata = []
        
        # Initialize with quantum computing knowledge base
        self._initialize_knowledge_base()
        logger.info("✅ FAISS semantic search engine initialized")
    
    def _initialize_knowledge_base(self):
        """Initialize with default quantum computing knowledge"""
        quantum_knowledge = [
            {
                "text": "Superposition is a fundamental principle in quantum mechanics where a quantum system can exist in multiple states simultaneously until measured. For example, a qubit can be in state |0⟩, |1⟩, or a superposition of both.",
                "topic": "Superposition",
                "level": "beginner"
            },
            {
                "text": "Quantum entanglement is a phenomenon where two or more qubits become correlated in such a way that the quantum state of each qubit cannot be described independently. Measuring one entangled qubit instantly affects the other, regardless of distance.",
                "topic": "Entanglement",
                "level": "beginner"
            },
            {
                "text": "A qubit (quantum bit) is the basic unit of quantum information. Unlike classical bits that are either 0 or 1, qubits can exist in a superposition of both states, enabling quantum computers to process vast amounts of information.",
                "topic": "Qubit",
                "level": "beginner"
            },
            {
                "text": "Quantum gates are the building blocks of quantum circuits. They manipulate qubits through unitary operations. Common gates include Pauli-X (quantum NOT), Hadamard (creates superposition), and CNOT (entangles qubits).",
                "topic": "Quantum Gates",
                "level": "intermediate"
            },
            {
                "text": "The Hadamard gate creates an equal superposition of |0⟩ and |1⟩. When applied to |0⟩, it produces (|0⟩ + |1⟩)/√2. This gate is essential for many quantum algorithms.",
                "topic": "Hadamard Gate",
                "level": "intermediate"
            },
            {
                "text": "Quantum measurement causes wave function collapse. When you measure a qubit in superposition, it collapses to either |0⟩ or |1⟩ with probabilities determined by the quantum state's amplitude.",
                "topic": "Measurement",
                "level": "beginner"
            },
            {
                "text": "Shor's algorithm is a quantum algorithm for integer factorization. It can factor large numbers exponentially faster than classical algorithms, threatening RSA encryption.",
                "topic": "Shor's Algorithm",
                "level": "advanced"
            },
            {
                "text": "Grover's algorithm provides quadratic speedup for unsorted database search. While classical algorithms require O(N) time, Grover's algorithm achieves O(√N) time complexity.",
                "topic": "Grover's Algorithm",
                "level": "advanced"
            },
            {
                "text": "Quantum decoherence is the loss of quantum properties due to interaction with the environment. It's a major challenge in building practical quantum computers as qubits lose their quantum state quickly.",
                "topic": "Decoherence",
                "level": "intermediate"
            },
            {
                "text": "Quantum error correction protects quantum information from errors due to decoherence and noise. Unlike classical error correction, quantum error correction must work without measuring qubits directly.",
                "topic": "Error Correction",
                "level": "advanced"
            },
            {
                "text": "The Bloch sphere is a geometric representation of a qubit's state. The north pole represents |0⟩, south pole represents |1⟩, and points on the surface represent superposition states.",
                "topic": "Bloch Sphere",
                "level": "intermediate"
            },
            {
                "text": "Quantum supremacy (or quantum advantage) is achieved when a quantum computer solves a problem that classical computers cannot solve in a reasonable time. Google claimed quantum supremacy in 2019.",
                "topic": "Quantum Supremacy",
                "level": "advanced"
            },
            {
                "text": "A quantum circuit is a computational routine consisting of quantum gates and measurements. Circuits are typically read left to right, with time flowing from left to right.",
                "topic": "Quantum Circuits",
                "level": "intermediate"
            },
            {
                "text": "The no-cloning theorem states that it's impossible to create an identical copy of an arbitrary unknown quantum state. This is a fundamental difference from classical information.",
                "topic": "No-Cloning Theorem",
                "level": "advanced"
            },
            {
                "text": "Quantum teleportation transfers quantum information from one location to another using entanglement and classical communication, without physically transmitting the quantum state itself.",
                "topic": "Quantum Teleportation",
                "level": "advanced"
            }
        ]
        
        for item in quantum_knowledge:
            self.add_document(item["text"], item)
        
        logger.info(f"✅ Initialized knowledge base with {len(quantum_knowledge)} quantum concepts")
    
    def add_document(self, text: str, metadata: Dict = None):
        """
        Add a document to the search index
        
        Args:
            text: Document text
            metadata: Additional metadata
        """
        # Generate embedding
        embedding = self.model.encode([text], convert_to_numpy=True)
        
        # Add to FAISS index
        self.index.add(embedding)
        self.documents.append(text)
        self.metadata.append(metadata or {})
    
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Search for most relevant documents
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of results with text, score, and metadata
        """
        if self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        
        # Prepare results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):
                results.append({
                    "text": self.documents[idx],
                    "score": float(distances[0][i]),
                    "metadata": self.metadata[idx]
                })
        
        return results
    
    def get_relevant_context(self, query: str, max_results: int = 3) -> str:
        """
        Get relevant context as formatted string
        
        Args:
            query: Search query
            max_results: Maximum number of results
            
        Returns:
            Formatted context string
        """
        results = self.search(query, top_k=max_results)
        
        if not results:
            return "No relevant context found."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            topic = result['metadata'].get('topic', 'Unknown')
            level = result['metadata'].get('level', 'general')
            context_parts.append(f"[{topic} - {level}]: {result['text']}")
        
        return "\n\n".join(context_parts)
    
    def save_index(self, filepath: str = "faiss_index.bin"):
        """Save FAISS index and documents to disk"""
        try:
            # Save FAISS index
            faiss.write_index(self.index, filepath)
            
            # Save documents and metadata
            with open(filepath + ".pkl", "wb") as f:
                pickle.dump({
                    "documents": self.documents,
                    "metadata": self.metadata
                }, f)
            
            logger.info(f"✅ FAISS index saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving FAISS index: {e}")
    
    def load_index(self, filepath: str = "faiss_index.bin"):
        """Load FAISS index and documents from disk"""
        try:
            if os.path.exists(filepath) and os.path.exists(filepath + ".pkl"):
                # Load FAISS index
                self.index = faiss.read_index(filepath)
                
                # Load documents and metadata
                with open(filepath + ".pkl", "rb") as f:
                    data = pickle.load(f)
                    self.documents = data["documents"]
                    self.metadata = data["metadata"]
                
                logger.info(f"✅ FAISS index loaded from {filepath}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error loading FAISS index: {e}")
            return False


# Singleton instance
_search_engine = None

def get_search_engine() -> QuantumSemanticSearch:
    """Get or create semantic search engine instance"""
    global _search_engine
    if _search_engine is None:
        _search_engine = QuantumSemanticSearch()
    return _search_engine
