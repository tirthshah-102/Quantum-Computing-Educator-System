"""
Quantum Computing Educator Engine
Core logic integrating all components
"""

from database import get_db
from faiss_index import get_search_engine
from explanation_generator import get_explainer
from circuit_simulator import get_simulator
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuantumEducatorEngine:
    """
    Main engine for Quantum Computing Educator System
    Integrates database, semantic search, AI explanations, and circuit simulation
    """
    
    def __init__(self):
        """Initialize the quantum educator engine"""
        logger.info("🚀 Initializing Quantum Computing Educator Engine...")
        
        # Initialize all components
        self.db = get_db()
        self.search_engine = get_search_engine()
        self.explainer = get_explainer()
        self.simulator = get_simulator()
        
        # Conversation history for each user
        self.conversation_history = {}  # {user_id: [{"role": "user"/"assistant", "content": "...", "topic": "..."}]}
        
        logger.info("✅ Quantum Computing Educator Engine ready!")
    
    def ask_quantum(self, question: str, user_id: str = "default", level: str = "beginner", 
                   conversation_history: List[Dict] = None) -> Dict:
        """
        Main method to answer quantum computing questions with conversation context
        
        Args:
            question: User's question
            user_id: User identifier
            level: Knowledge level (beginner/intermediate/advanced)
            conversation_history: Previous conversation messages (optional, for maintaining context)
            
        Returns:
            Dictionary with answer and metadata
        """
        logger.info(f"📝 Question from {user_id}: {question}")
        
        # Initialize conversation history for new users
        if user_id not in self.conversation_history:
            self.conversation_history[user_id] = []
        
        # Use provided history or stored history
        if conversation_history is not None:
            history = conversation_history
        else:
            history = self.conversation_history[user_id]
        
        # Search for relevant context from knowledge base
        context = self.search_engine.get_relevant_context(question, max_results=3)
        
        # Determine topic for categorization (considering conversation context)
        topic = self._extract_topic(question, history)
        
        # Generate explanation with conversation context
        answer = self.explainer.generate_explanation(
            question, 
            context, 
            level,
            conversation_history=history,
            current_topic=topic
        )
        
        # Add to conversation history
        self.conversation_history[user_id].append({
            "role": "user",
            "content": question,
            "topic": topic
        })
        self.conversation_history[user_id].append({
            "role": "assistant", 
            "content": answer,
            "topic": topic
        })
        
        # Keep only last 10 exchanges (20 messages) to avoid memory issues
        if len(self.conversation_history[user_id]) > 20:
            self.conversation_history[user_id] = self.conversation_history[user_id][-20:]
        
        # Save to learning history
        self.db.add_learning_entry(user_id, question, answer, topic)
        
        return {
            "question": question,
            "answer": answer,
            "level": level,
            "topic": topic,
            "context_used": context,
            "conversation_history": self.conversation_history[user_id]
        }
    
    def _extract_topic(self, question: str, conversation_history: List[Dict] = None) -> str:
        """Extract main topic from question, considering conversation history"""
        question_lower = question.lower()
        
        topics_map = {
            'superposition': ['superposition', 'multiple states'],
            'entanglement': ['entanglement', 'entangled', 'correlation'],
            'qubit': ['qubit', 'quantum bit'],
            'gates': ['gate', 'hadamard', 'cnot', 'pauli'],
            'measurement': ['measurement', 'measure', 'collapse'],
            'algorithms': ['algorithm', 'shor', 'grover'],
            'circuits': ['circuit', 'quantum circuit'],
            'decoherence': ['decoherence', 'noise', 'error'],
            'bloch_sphere': ['bloch sphere', 'bloch']
        }
        
        # Check if question explicitly mentions a topic
        for topic, keywords in topics_map.items():
            if any(keyword in question_lower for keyword in keywords):
                return topic
        
        # Check for follow-up indicators - if yes, use previous topic
        follow_up_indicators = [
            "give me", "show me", "tell me more", "what about", "how about",
            "example", "elaborate", "explain more", "can you", "why", "how does"
        ]
        
        if conversation_history and len(conversation_history) > 0:
            # Check if this looks like a follow-up question
            is_follow_up = any(indicator in question_lower for indicator in follow_up_indicators)
            
            # Or if the question is very short (likely referential)
            is_short = len(question.split()) <= 5
            
            if is_follow_up or is_short:
                # Get the most recent topic from conversation
                for msg in reversed(conversation_history):
                    if msg.get("topic") and msg.get("topic") != "general":
                        return msg.get("topic")
        
        return 'general'
    
    def clear_conversation(self, user_id: str = "default"):
        """Clear conversation history for a user"""
        if user_id in self.conversation_history:
            self.conversation_history[user_id] = []
            logger.info(f"🗑️ Cleared conversation history for {user_id}")
    
    def get_conversation_history(self, user_id: str = "default") -> List[Dict]:
        """Get conversation history for a user"""
        return self.conversation_history.get(user_id, [])
    
    def generate_learning_path(self, user_id: str = "default", 
                              current_level: str = "beginner", 
                              goal: str = "general") -> Dict:
        """
        Generate personalized learning path
        
        Args:
            user_id: User identifier
            current_level: Current knowledge level
            goal: Learning goal
            
        Returns:
            Structured learning path
        """
        logger.info(f"📚 Generating learning path for {user_id} (level: {current_level}, goal: {goal})")
        
        # Generate path using AI explainer
        path = self.explainer.generate_learning_path(current_level, goal)
        
        # Save to database
        self.db.save_learning_path(user_id, path)
        
        return path
    
    def get_user_history(self, user_id: str = "default", limit: int = 10) -> List[Dict]:
        """
        Get user's learning history
        
        Args:
            user_id: User identifier
            limit: Maximum number of entries
            
        Returns:
            List of learning entries
        """
        return self.db.get_user_history(user_id, limit)
    
    def simulate_circuit(self, circuit_name: str = None, 
                        custom_gates: List[Dict] = None,
                        shots: int = 1024) -> Dict:
        """
        Simulate quantum circuit
        
        Args:
            circuit_name: Name of predefined circuit (e.g., 'Bell State')
            custom_gates: Custom gate definitions
            shots: Number of measurements
            
        Returns:
            Simulation results with visualizations
        """
        logger.info(f"⚛️ Simulating circuit: {circuit_name or 'custom'}")
        
        if circuit_name:
            # Run predefined example
            result = self.simulator.run_circuit_example(circuit_name, shots)
        elif custom_gates:
            # Create and run custom circuit
            circuit = self.simulator.create_custom_circuit(custom_gates)
            info = self.simulator.get_circuit_info(circuit)
            sim_results = self.simulator.simulate_circuit(circuit, shots)
            circuit_viz = self.simulator.visualize_circuit(circuit)
            results_viz = self.simulator.visualize_results(sim_results['counts']) if 'counts' in sim_results else None
            
            result = {
                'circuit_name': 'Custom Circuit',
                'circuit_info': info,
                'simulation_results': sim_results,
                'circuit_diagram': circuit_viz,
                'results_histogram': results_viz
            }
        else:
            return {'error': 'Either circuit_name or custom_gates must be provided'}
        
        return result
    
    def get_available_circuits(self) -> List[str]:
        """Get list of available example circuits"""
        return list(self.simulator.get_example_circuits().keys())
    
    def summarize_paper(self, paper_text: str, title: str = "Research Paper") -> Dict:
        """
        Summarize research paper into simple language
        
        Args:
            paper_text: Full text or abstract
            title: Paper title
            
        Returns:
            Simplified summary
        """
        logger.info(f"📄 Summarizing paper: {title}")
        
        # Generate summary
        summary = self.explainer.summarize_paper(paper_text, max_length=200)
        
        # Save to database
        paper_data = {
            "title": title,
            "original_text": paper_text[:500],  # Save first 500 chars
            "summary": summary
        }
        self.db.add_paper(paper_data)
        
        return {
            "title": title,
            "summary": summary,
            "original_length": len(paper_text),
            "summary_length": len(summary)
        }
    
    def search_knowledge(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search quantum computing knowledge base
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of relevant results
        """
        logger.info(f"🔍 Searching knowledge base: {query}")
        return self.search_engine.search(query, top_k)
    
    def get_concept_details(self, concept_name: str) -> Optional[Dict]:
        """
        Get detailed information about quantum concept
        
        Args:
            concept_name: Name of concept
            
        Returns:
            Concept details from database
        """
        return self.db.get_concept(concept_name)
    
    def add_concept(self, name: str, description: str, 
                   level: str = "beginner", category: str = "general") -> str:
        """
        Add new quantum concept to database
        
        Args:
            name: Concept name
            description: Concept description
            level: Difficulty level
            category: Concept category
            
        Returns:
            Concept ID
        """
        concept_data = {
            "name": name,
            "description": description,
            "level": level,
            "category": category
        }
        
        # Add to database
        concept_id = self.db.add_concept(concept_data)
        
        # Add to search index
        self.search_engine.add_document(
            f"{name}: {description}",
            {"topic": name, "level": level, "category": category}
        )
        
        logger.info(f"✅ Added concept: {name}")
        return concept_id
    
    def get_statistics(self) -> Dict:
        """
        Get system statistics
        
        Returns:
            Dictionary with system statistics
        """
        return {
            "total_concepts": len(self.db.get_all_concepts()),
            "knowledge_base_size": self.search_engine.index.ntotal,
            "available_circuits": len(self.get_available_circuits()),
            "status": "operational"
        }
    
    def interactive_mode(self):
        """
        Start interactive CLI mode for testing
        """
        print("=" * 60)
        print("🎓 QUANTUM COMPUTING EDUCATOR - Interactive Mode")
        print("=" * 60)
        print("\nCommands:")
        print("  ask <question>    - Ask a quantum computing question")
        print("  circuit <name>    - Simulate a circuit")
        print("  path              - Generate learning path")
        print("  circuits          - List available circuits")
        print("  search <query>    - Search knowledge base")
        print("  stats             - Show statistics")
        print("  quit              - Exit")
        print("=" * 60)
        
        while True:
            try:
                user_input = input("\n>>> ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() == 'quit':
                    print("👋 Goodbye!")
                    break
                
                if user_input.lower() == 'stats':
                    stats = self.get_statistics()
                    print("\n📊 System Statistics:")
                    for key, value in stats.items():
                        print(f"  {key}: {value}")
                
                elif user_input.lower() == 'circuits':
                    circuits = self.get_available_circuits()
                    print("\n⚛️ Available Circuits:")
                    for i, circuit in enumerate(circuits, 1):
                        print(f"  {i}. {circuit}")
                
                elif user_input.lower() == 'path':
                    path = self.generate_learning_path()
                    print("\n📚 Learning Path:")
                    print(f"Level: {path['level']}")
                    print(f"Duration: {path['duration_weeks']} weeks\n")
                    for week in path['path']:
                        print(f"Week {week['week']}: {week['topic']}")
                        print(f"  Concepts: {', '.join(week['concepts'])}")
                
                elif user_input.lower().startswith('ask '):
                    question = user_input[4:]
                    result = self.ask_quantum(question)
                    print(f"\n💡 Answer:\n{result['answer']}")
                
                elif user_input.lower().startswith('circuit '):
                    circuit_name = user_input[8:]
                    result = self.simulate_circuit(circuit_name)
                    if 'error' in result:
                        print(f"\n❌ Error: {result['error']}")
                    else:
                        print(f"\n⚛️ Simulated: {result['circuit_name']}")
                        print(f"  Qubits: {result['circuit_info']['num_qubits']}")
                        print(f"  Depth: {result['circuit_info']['depth']}")
                        print(f"  Results: {result['simulation_results']['counts']}")
                
                elif user_input.lower().startswith('search '):
                    query = user_input[7:]
                    results = self.search_knowledge(query, top_k=3)
                    print(f"\n🔍 Search Results:")
                    for i, result in enumerate(results, 1):
                        print(f"\n{i}. {result['metadata'].get('topic', 'Unknown')}")
                        print(f"   {result['text'][:150]}...")
                
                else:
                    print("❌ Unknown command. Type 'quit' to exit.")
            
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")


# Singleton instance
_engine = None

def get_engine() -> QuantumEducatorEngine:
    """Get or create engine instance"""
    global _engine
    if _engine is None:
        _engine = QuantumEducatorEngine()
    return _engine


if __name__ == "__main__":
    # Run interactive mode if executed directly
    engine = get_engine()
    engine.interactive_mode()
