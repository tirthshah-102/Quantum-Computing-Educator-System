"""
AI Explanation Generator for Quantum Computing Concepts
Uses transformers for human-like explanations and summarization
"""

from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch
import logging
from typing import Dict, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuantumExplainer:
    """AI-powered explanation generator for quantum computing concepts"""
    
    def __init__(self, use_gpu: bool = False):
        """
        Initialize the explanation generator
        
        Args:
            use_gpu: Whether to use GPU acceleration
        """
        self.device = 0 if use_gpu and torch.cuda.is_available() else -1
        
        logger.info("🔄 Loading AI models for explanation generation...")
        
        # Initialize summarization pipeline (for research papers)
        try:
            self.summarizer = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                device=self.device
            )
            logger.info("✅ Summarization model loaded")
        except Exception as e:
            logger.warning(f"⚠️ Could not load summarization model: {e}")
            self.summarizer = None
        
        # For question answering, we'll use a simpler approach with templates
        # In production, you could use GPT-2, FLAN-T5, or other LLMs
        logger.info("✅ Explanation generator initialized")
    
    def generate_explanation(self, question: str, context: str = "", level: str = "beginner",
                            conversation_history: List[Dict] = None, current_topic: str = "general") -> str:
        """
        Generate human-like explanation for quantum computing question with conversation context
        
        Args:
            question: User's question
            context: Relevant context from knowledge base
            level: Difficulty level (beginner/intermediate/advanced)
            conversation_history: Previous conversation messages for context
            current_topic: Current topic being discussed
            
        Returns:
            Generated explanation
        """
        # Check if this is a follow-up question based on conversation history
        if conversation_history and len(conversation_history) > 0:
            # Extract previous topic from last exchange
            previous_topic = None
            previous_question = None
            
            for msg in reversed(conversation_history):
                if msg.get("role") == "user":
                    previous_question = msg.get("content", "")
                    previous_topic = msg.get("topic", "general")
                    break
            
            # Check if this is a follow-up question
            if self._is_follow_up_question(question, previous_question, current_topic, previous_topic):
                # Generate contextual response
                return self._generate_contextual_answer(
                    question, context, level, conversation_history, 
                    current_topic, previous_topic
                )
        
        # Template-based generation with context integration
        question_lower = question.lower()
        
        # Extract key concepts from question
        if "superposition" in question_lower:
            return self._explain_superposition(level, context)
        elif "entanglement" in question_lower:
            return self._explain_entanglement(level, context)
        elif "qubit" in question_lower:
            return self._explain_qubit(level, context)
        elif "gate" in question_lower or "hadamard" in question_lower:
            return self._explain_gates(level, context)
        elif "measurement" in question_lower or "measure" in question_lower:
            return self._explain_measurement(level, context)
        elif "algorithm" in question_lower:
            return self._explain_algorithms(level, context)
        elif "decoherence" in question_lower or "noise" in question_lower:
            return self._explain_decoherence(level, context)
        elif "circuit" in question_lower:
            return self._explain_circuits(level, context)
        elif "bloch sphere" in question_lower:
            return self._explain_bloch_sphere(level, context)
        else:
            return self._general_explanation(question, context, level)
    
    def _is_follow_up_question(self, current_question: str, previous_question: str,
                               current_topic: str, previous_topic: str) -> bool:
        """Detect if current question is a follow-up to previous question"""
        if not previous_question:
            return False
        
        current_lower = current_question.lower()
        
        # Check for follow-up indicators
        follow_up_indicators = [
            "what about", "how about", "and", "also", "what else",
            "can you explain more", "tell me more", "elaborate",
            "give me example", "show me", "why", "how does that",
            "what does that mean", "in that case", "so", "then"
        ]
        
        # Check if question starts with follow-up indicators
        for indicator in follow_up_indicators:
            if current_lower.startswith(indicator):
                return True
        
        # Check if topics are related
        if current_topic == previous_topic and current_topic != "general":
            return True
        
        # Check for pronouns that reference previous content
        pronouns = ["it", "that", "this", "them", "those", "they"]
        words = current_lower.split()
        if len(words) > 0 and words[0] in pronouns:
            return True
        
        return False
    
    def _generate_contextual_answer(self, question: str, context: str, level: str,
                                   conversation_history: List[Dict], current_topic: str,
                                   previous_topic: str) -> str:
        """Generate answer that references previous conversation"""
        question_lower = question.lower()
        
        # Get previous answer for context
        previous_answer = ""
        for msg in reversed(conversation_history):
            if msg.get("role") == "assistant":
                previous_answer = msg.get("content", "")
                break
        
        # Build contextual response based on question type
        response = f"**Building on what we just discussed about {previous_topic}:**\n\n"
        
        # Handle different types of follow-up questions
        if any(word in question_lower for word in ["example", "show me", "demonstrate"]):
            response += self._provide_example(current_topic, previous_topic, level)
        elif any(word in question_lower for word in ["why", "how does", "how do"]):
            response += self._explain_mechanism(current_topic, previous_topic, level, context)
        elif any(word in question_lower for word in ["what else", "more", "other"]):
            response += self._provide_additional_info(current_topic, previous_topic, level)
        elif any(word in question_lower for word in ["difference", "compare", "vs", "versus"]):
            response += self._compare_concepts(question, level)
        else:
            # General contextual answer
            response += self._expand_on_topic(question, current_topic, previous_topic, level, context)
        
        return response
    
    def _provide_example(self, current_topic: str, previous_topic: str, level: str) -> str:
        """Provide practical examples for the discussed topic"""
        examples = {
            "superposition": {
                "beginner": "**Example:** Create a superposition using the Hadamard gate:\n- Start with qubit in state |0⟩\n- Apply H gate: H|0⟩ = (|0⟩ + |1⟩)/√2\n- Now the qubit is 50% |0⟩ and 50% |1⟩\n- When measured, you'll see 0 or 1 with equal probability",
                "intermediate": "**Example in Qiskit:**\n```python\nqc = QuantumCircuit(1)\nqc.h(0)  # Hadamard gate\nqc.measure_all()\n```\nThis creates a superposition. Running 1000 shots will give ~500 zeros and ~500 ones.",
                "advanced": "**Advanced Example:** Arbitrary superposition\n```python\nθ = π/3  # 60 degrees\nqc.ry(θ, 0)  # Rotation around Y-axis\n```\nThis creates |ψ⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩ with controllable probabilities."
            },
            "entanglement": {
                "beginner": "**Bell State Example:**\n1. Start with two qubits: |00⟩\n2. Apply Hadamard to first qubit: (|0⟩ + |1⟩)|0⟩/√2\n3. Apply CNOT: (|00⟩ + |11⟩)/√2\n4. Now they're entangled! Measuring one tells you about the other.",
                "intermediate": "**Creating Bell pairs:**\n```python\nqc = QuantumCircuit(2)\nqc.h(0)  # Superposition\nqc.cx(0, 1)  # Entangle\n```\nResult: maximally entangled state. Measuring qubit 0 determines qubit 1 instantly.",
                "advanced": "**4-qubit GHZ state:**\n```python\nqc.h(0)\nfor i in range(3):\n    qc.cx(i, i+1)\n```\nCreates |ψ⟩ = (|0000⟩ + |1111⟩)/√2, demonstrating multi-particle entanglement."
            },
            "gates": {
                "beginner": "**Common Gates:**\n- X gate: Flips |0⟩ ↔ |1⟩ (like classical NOT)\n- H gate: Creates superposition\n- CNOT: Entangles two qubits",
                "intermediate": "**Gate Example:**\n```python\nqc.x(0)  # Flip to |1⟩\nqc.h(0)  # Superpose\nqc.cx(0,1)  # Entangle with qubit 1\n```",
                "advanced": "**Controlled-rotation:**\n```python\nqc.cry(θ, control, target)\n```\nImplements conditional Y-rotation based on control qubit state."
            }
        }
        
        topic_key = previous_topic if previous_topic in examples else current_topic
        if topic_key in examples:
            return examples[topic_key].get(level, examples[topic_key]["beginner"])
        return f"Let me give you a practical example of {current_topic} in quantum computing..."
    
    def _explain_mechanism(self, current_topic: str, previous_topic: str, level: str, context: str) -> str:
        """Explain how/why something works"""
        mechanisms = {
            "superposition": {
                "beginner": "**How it works:**\nQuantum particles are governed by wave functions, not definite states. Until you measure, the qubit exists in a 'cloud' of probabilities. The Hadamard gate creates this by rotating the qubit state to be equally likely 0 or 1.",
                "intermediate": "**Mathematical mechanism:**\nThe Hadamard gate transforms: H = [1 1; 1 -1]/√2\nApplying to |0⟩: H|0⟩ = (|0⟩ + |1⟩)/√2\nThe wave function has equal amplitudes for both states, giving 50/50 probability.",
                "advanced": "**Physical mechanism:**\nQuantum coherence allows wave function components to interfere. Superposition exists as long as quantum phase relationships are maintained. Decoherence destroys this by coupling to the environment."
            },
            "entanglement": {
                "beginner": "**How entanglement happens:**\nWhen qubits interact through a CNOT gate, their quantum states become linked. They're no longer independent - measuring one instantly affects the other's state through correlation, not by sending signals.",
                "intermediate": "**Mechanism:**\nCNOT gate creates correlation: |00⟩ stays |00⟩, but |10⟩ becomes |11⟩. When applied to superposition, this creates non-separable states where qubits can't be described independently.",
                "advanced": "**Quantum correlation:**\nEntanglement creates non-local correlations violating Bell inequalities. The joint state ρ_AB cannot be written as ρ_A ⊗ ρ_B. Measurement on A projects B to correlated subspace instantly."
            }
        }
        
        topic_key = previous_topic if previous_topic in mechanisms else current_topic
        if topic_key in mechanisms:
            return mechanisms[topic_key].get(level, mechanisms[topic_key]["beginner"])
        
        return f"**How {current_topic} works:**\n{context[:200] if context else 'This is a fundamental quantum computing concept...'}"
    
    def _provide_additional_info(self, current_topic: str, previous_topic: str, level: str) -> str:
        """Provide additional related information"""
        additional = {
            "superposition": "**More about superposition:**\n- It's the basis for quantum parallelism\n- Allows quantum computers to evaluate multiple inputs at once\n- Related concepts: quantum interference, measurement collapse\n- Used in: all quantum algorithms, quantum random number generators",
            "entanglement": "**More about entanglement:**\n- Einstein called it 'spooky action at a distance'\n- Essential for: quantum teleportation, quantum cryptography, quantum error correction\n- Can be measured using concurrence or entanglement entropy\n- Multi-particle entanglement enables quantum networks",
            "gates": "**More about quantum gates:**\n- All quantum gates are reversible (unitary)\n- Single-qubit gates: Pauli (X, Y, Z), Hadamard, rotation gates\n- Two-qubit gates: CNOT, CZ, SWAP\n- Any quantum algorithm can be built from a universal gate set",
            "measurement": "**More about measurement:**\n- Measurement is irreversible and collapses superposition\n- Different measurement bases give different information\n- Weak measurements allow partial observation\n- Used for quantum error detection and quantum communication"
        }
        
        topic_key = previous_topic if previous_topic in additional else current_topic
        return additional.get(topic_key, f"**Additional information:**\n{current_topic.title()} is a fundamental concept in quantum computing with many applications...")
    
    def _compare_concepts(self, question: str, level: str) -> str:
        """Compare two quantum concepts"""
        question_lower = question.lower()
        
        if "superposition" in question_lower and "entanglement" in question_lower:
            if level == "beginner":
                return """**Superposition vs Entanglement:**

**Superposition:**
- Single qubit property
- Qubit is in multiple states at once
- Example: |0⟩ and |1⟩ simultaneously
- Creates parallelism

**Entanglement:**
- Multi-qubit property
- Qubits are correlated
- Measuring one affects the other
- Creates quantum connections

**Key Difference:** Superposition is about one particle being in multiple states. Entanglement is about multiple particles being connected."""
            else:
                return """**Superposition vs Entanglement:**

**Superposition:**
- Pure state: |ψ⟩ = α|0⟩ + β|1⟩
- Single-particle phenomenon
- Enables quantum parallelism
- Local property

**Entanglement:**
- Non-separable state: |Φ⁺⟩ = (|00⟩ + |11⟩)/√2
- Multi-particle correlation
- Enables quantum protocols (teleportation, QKD)
- Non-local property

**Both Required:** Most quantum algorithms use both - superposition for parallelism, entanglement for correlation."""
        
        return "**Comparison:**\nBoth concepts are fundamental to quantum computing but serve different purposes..."
    
    def _expand_on_topic(self, question: str, current_topic: str, previous_topic: str, 
                        level: str, context: str) -> str:
        """Expand on the current topic with additional detail"""
        # Use the standard explanation methods based on topic
        if current_topic == "superposition":
            return self._explain_superposition(level, context)
        elif current_topic == "entanglement":
            return self._explain_entanglement(level, context)
        elif current_topic == "gates":
            return self._explain_gates(level, context)
        elif current_topic == "measurement":
            return self._explain_measurement(level, context)
        else:
            return self._general_explanation(question, context, level)
    
    def _explain_superposition(self, level: str, context: str) -> str:
        """Explain quantum superposition"""
        if level == "beginner":
            return """🎯 **Superposition** - The Magic of Being Everywhere at Once

Imagine you could be in multiple places at the same time - that's essentially what superposition is in quantum mechanics!

**Simple Analogy:**
Think of a coin spinning in the air. While it's spinning, it's neither heads nor tails - it's both at the same time. That's superposition! A qubit (quantum bit) works similarly - it can be 0, 1, or both simultaneously.

**Why It Matters:**
This allows quantum computers to explore many possibilities at once, making them incredibly powerful for certain types of problems.

**Real Example:**
A regular computer bit can only be 0 OR 1. But a qubit can be in a state like: 70% chance of being 0 and 30% chance of being 1, until you measure it!

Once you measure (observe) the qubit, it "chooses" one state and the superposition collapses. It's like the coin landing - now it's definitely heads or tails."""

        elif level == "intermediate":
            return """🎯 **Superposition** - Quantum State Combinations

**Mathematical Description:**
A qubit in superposition is represented as: |ψ⟩ = α|0⟩ + β|1⟩

Where α and β are complex probability amplitudes satisfying |α|² + |β|² = 1

**Key Properties:**
• Linear combination of basis states |0⟩ and |1⟩
• Probabilities determined by squared amplitudes
• Coherent until measurement occurs
• Enables quantum parallelism

**Creating Superposition:**
Apply a Hadamard gate to |0⟩:
H|0⟩ = (|0⟩ + |1⟩)/√2

This creates an equal superposition - 50% probability for each outcome.

**Practical Implications:**
Superposition allows quantum algorithms to evaluate multiple inputs simultaneously, providing exponential speedup for certain computational problems."""

        else:  # advanced
            return """🎯 **Superposition** - Advanced Quantum Mechanics

**Formal Framework:**
State space: Complex Hilbert space ℂ²
General qubit state: |ψ⟩ = cos(θ/2)|0⟩ + e^(iφ)sin(θ/2)|1⟩

**Decoherence and Superposition:**
Superposition is fragile and subject to environmental decoherence. The density matrix formalism:
ρ = |ψ⟩⟨ψ| (pure state)
ρ = Σᵢ pᵢ|ψᵢ⟩⟨ψᵢ| (mixed state)

**Quantum Register Superposition:**
For n qubits: |ψ⟩ = Σₓ αₓ|x⟩ where x ∈ {0,1}ⁿ
This represents 2ⁿ classical states simultaneously.

**Applications:**
• Quantum Fourier Transform
• Amplitude amplification (Grover's algorithm)
• Phase estimation algorithms
• Variational quantum algorithms (VQE, QAOA)

**Measurement Theory:**
Born rule: P(outcome k) = |⟨k|ψ⟩|²
Post-measurement state: |ψ_k⟩ = (Π_k|ψ⟩)/√⟨ψ|Π_k|ψ⟩"""

    def _explain_entanglement(self, level: str, context: str) -> str:
        """Explain quantum entanglement"""
        if level == "beginner":
            return """🔗 **Quantum Entanglement** - Spooky Action at a Distance

Einstein called it "spooky action at a distance" - and it's one of the weirdest phenomena in physics!

**Simple Analogy:**
Imagine you have two magic dice. When you roll one and get a 6, the other automatically shows 1, no matter how far apart they are - instantly! They're "connected" in a mysterious quantum way.

**What Happens:**
When qubits become entangled:
• They form a special connection
• Measuring one instantly affects the other
• This happens regardless of distance
• No information travels between them (no faster-than-light communication)

**Real-World Impact:**
Entanglement enables:
• Quantum teleportation
• Quantum cryptography (ultra-secure communication)
• Quantum computing speedups

**Fun Fact:**
Scientists have demonstrated entanglement between particles separated by over 1,200 kilometers!"""

        elif level == "intermediate":
            return """🔗 **Quantum Entanglement** - Correlated Quantum States

**Mathematical Representation:**
Bell state (maximally entangled): |Φ⁺⟩ = (|00⟩ + |11⟩)/√2

This state cannot be written as a product of individual qubit states, indicating entanglement.

**Creating Entanglement:**
```
Apply CNOT gate to superposition:
H|0⟩ ⊗ |0⟩ = (|0⟩ + |1⟩)/√2 ⊗ |0⟩
CNOT → (|00⟩ + |11⟩)/√2
```

**Key Properties:**
• Non-local correlations
• Violates Bell inequalities (proves quantum mechanics)
• Cannot clone entangled states
• Measurement affects entangled partner

**Applications:**
• Quantum key distribution (QKD)
• Superdense coding
• Quantum error correction codes
• Quantum networks"""

        else:  # advanced
            return """🔗 **Quantum Entanglement** - Non-Separable States

**Entanglement Theory:**
For composite system AB, state |ψ⟩_AB is entangled if it cannot be written as:
|ψ⟩_AB ≠ |φ⟩_A ⊗ |χ⟩_B for any |φ⟩, |χ⟩

**Quantifying Entanglement:**
• von Neumann entropy: S(ρ_A) = -Tr(ρ_A log ρ_A)
• Concurrence: C(ρ) for mixed states
• Entanglement of formation

**Bell States (EPR Pairs):**
|Φ⁺⟩ = (|00⟩ + |11⟩)/√2
|Φ⁻⟩ = (|00⟩ - |11⟩)/√2
|Ψ⁺⟩ = (|01⟩ + |10⟩)/√2
|Ψ⁻⟩ = (|01⟩ - |10⟩)/√2

**CHSH Inequality:**
Classical bound: |S| ≤ 2
Quantum violation: |S| ≤ 2√2 (Tsirelson's bound)

**Advanced Applications:**
• Quantum repeaters for long-distance communication
• Measurement-based quantum computing
• Topological quantum error correction
• Quantum entanglement swapping"""

    def _explain_qubit(self, level: str, context: str) -> str:
        """Explain qubits"""
        return """⚛️ **Qubit (Quantum Bit)** - The Building Block of Quantum Computing

Think of a qubit as a quantum version of a regular computer bit, but with superpowers!

**Classical vs Quantum:**
• Classical bit: Either 0 OR 1
• Qubit: Can be 0, 1, or BOTH at the same time (superposition)

**Physical Implementations:**
Qubits can be made from:
• Superconducting circuits (Google, IBM)
• Trapped ions (IonQ)
• Photons (light particles)
• Quantum dots
• Topological qubits (Microsoft)

**Three Key Properties:**
1. **Superposition**: Can exist in multiple states
2. **Entanglement**: Can be correlated with other qubits
3. **Interference**: Probability amplitudes can add or cancel

**The Challenge:**
Qubits are extremely fragile! They lose their quantum properties quickly due to noise and environmental interference (decoherence). That's why quantum computers need near absolute-zero temperatures.

**Power of Qubits:**
• 1 qubit: 2 states
• 2 qubits: 4 states
• 3 qubits: 8 states
• n qubits: 2ⁿ states simultaneously!"""

    def _explain_gates(self, level: str, context: str) -> str:
        """Explain quantum gates"""
        return """🚪 **Quantum Gates** - Operations on Qubits

Just like classical computers use logic gates (AND, OR, NOT), quantum computers use quantum gates!

**Key Differences:**
• Quantum gates are reversible (you can undo them)
• They preserve quantum information
• They work with superposition and entanglement

**Common Quantum Gates:**

**1. Pauli-X (NOT gate)**
• Flips |0⟩ ↔ |1⟩
• Quantum version of classical NOT

**2. Hadamard (H)**
• Creates superposition
• H|0⟩ = (|0⟩ + |1⟩)/√2
• Most important for quantum algorithms

**3. CNOT (Controlled-NOT)**
• Two-qubit gate
• Creates entanglement
• Flips target if control is |1⟩

**4. Phase Gates (S, T, Z)**
• Add phase to quantum states
• Critical for quantum interference

**5. Rotation Gates (Rx, Ry, Rz)**
• Rotate qubit on Bloch sphere
• Fine-grained control of quantum state

**Building Circuits:**
Quantum algorithms are built by combining these gates in sequences called quantum circuits. Think of it like writing a program with quantum instructions!

**Universal Gates:**
Some gate sets (like {H, T, CNOT}) are "universal" - they can build any quantum algorithm."""

    def _explain_measurement(self, level: str, context: str) -> str:
        """Explain quantum measurement"""
        return """📊 **Quantum Measurement** - Observing the Quantum World

Measurement in quantum mechanics is fundamentally different from classical observation!

**The Collapse:**
When you measure a qubit:
1. It's in superposition (multiple states at once)
2. Measurement forces it to "choose" one state
3. The superposition collapses to either |0⟩ or |1⟩
4. The quantum state is destroyed

**Probability Rules:**
If |ψ⟩ = α|0⟩ + β|1⟩:
• Probability of measuring 0: |α|²
• Probability of measuring 1: |β|²
• These must sum to 1: |α|² + |β|² = 1

**The Observer Effect:**
Unlike classical physics, measurement CHANGES the quantum state. You can't observe without disturbing!

**Measurement Bases:**
You can measure in different bases:
• Computational basis: {|0⟩, |1⟩}
• Hadamard basis: {|+⟩, |−⟩}
• Other arbitrary bases

**Repeated Measurements:**
• If you measure the same qubit again immediately, you get the same result
• The quantum information is lost after first measurement

**In Quantum Algorithms:**
Measurements are typically done at the end to read out the final answer. During computation, qubits remain in superposition to leverage quantum parallelism."""

    def _explain_algorithms(self, level: str, context: str) -> str:
        """Explain quantum algorithms"""
        return """🧮 **Quantum Algorithms** - Harnessing Quantum Power

Quantum algorithms leverage superposition, entanglement, and interference to solve problems faster than classical computers.

**Famous Quantum Algorithms:**

**1. Shor's Algorithm (1994)**
• Factors large numbers exponentially faster
• Threatens RSA encryption
• N-digit number: Classical O(e^N) vs Quantum O(N³)

**2. Grover's Algorithm (1996)**
• Searches unsorted database
• Classical: O(N) vs Quantum: O(√N)
• Quadratic speedup for search problems

**3. Quantum Simulation**
• Simulate quantum systems naturally
• Drug discovery, materials science
• Exponential advantage for quantum chemistry

**4. VQE (Variational Quantum Eigensolver)**
• Find ground state energy of molecules
• Hybrid quantum-classical approach
• Works on NISQ (Noisy Intermediate-Scale Quantum) devices

**5. QAOA (Quantum Approximate Optimization)**
• Solve optimization problems
• Useful for logistics, scheduling
• Near-term practical applications

**How They Work:**
1. **Initialization**: Prepare qubits in |0⟩
2. **Superposition**: Apply Hadamard gates
3. **Oracle/Transformation**: Problem-specific operations
4. **Interference**: Amplify correct answers
5. **Measurement**: Read out solution

**The Quantum Advantage:**
Not all problems benefit from quantum computing! Quantum advantage appears in:
• Factoring and cryptography
• Optimization problems
• Quantum simulation
• Machine learning (some cases)"""

    def _explain_decoherence(self, level: str, context: str) -> str:
        """Explain decoherence"""
        return """⚠️ **Quantum Decoherence** - The Enemy of Quantum Computing

Decoherence is the loss of quantum properties due to interaction with the environment.

**What Happens:**
• Qubits interact with surroundings (heat, electromagnetic fields, vibrations)
• Quantum information leaks out
• Superposition and entanglement are destroyed
• System transitions from quantum to classical behavior

**Causes of Decoherence:**
1. **Thermal noise**: Random molecular motion
2. **Electromagnetic interference**: Stray fields
3. **Cosmic rays**: High-energy particles
4. **Vibrations**: Mechanical disturbances

**Time Scales:**
• Superconducting qubits: ~100 microseconds
• Ion traps: ~seconds
• Must complete computation before decoherence!

**Fighting Decoherence:**
1. **Isolation**: Ultra-cold temperatures (near absolute zero)
2. **Shielding**: Electromagnetic isolation
3. **Error Correction**: Quantum error correction codes
4. **Faster Operations**: Complete algorithms quickly

**The Challenge:**
Decoherence is why quantum computers are so difficult to build. We need:
• Better qubit designs
• Improved error correction
• Fault-tolerant quantum computing

**Current State:**
Modern quantum computers can perform thousands of operations before decoherence destroys quantum information. The race is to extend this further!"""

    def _explain_circuits(self, level: str, context: str) -> str:
        """Explain quantum circuits"""
        return """⚡ **Quantum Circuits** - The Language of Quantum Programs

Quantum circuits are visual representations of quantum algorithms, similar to classical circuit diagrams.

**Circuit Components:**

**1. Qubits (Horizontal Lines)**
• Each line represents one qubit
• Time flows left to right
• Start in |0⟩ state (usually)

**2. Gates (Boxes/Symbols)**
• Operations applied to qubits
• Single-qubit gates: H, X, Y, Z, Rx, Ry, Rz
• Multi-qubit gates: CNOT, Toffoli, SWAP

**3. Measurements (Meter Symbol)**
• Typically at the end of circuit
• Collapses superposition
• Outputs classical bits

**Simple Circuit Example:**
```
|0⟩ ─H─●─M
      │
|0⟩ ──X─M
```
This creates a Bell state (entangled pair)!

**Reading Circuits:**
1. Initialize qubits (leftmost)
2. Apply gates in sequence (left to right)
3. Measure results (rightmost)

**Circuit Depth:**
• Number of time steps (layers of gates)
• Deeper circuits = more decoherence
• Goal: Shallow circuits for NISQ devices

**Designing Circuits:**
Tools like Qiskit let you:
• Build circuits visually or programmatically
• Simulate on classical computers
• Run on real quantum hardware

**Optimization:**
Good quantum programmers minimize:
• Circuit depth (reduce decoherence)
• Gate count (reduce errors)
• Use of noisy gates"""

    def _explain_bloch_sphere(self, level: str, context: str) -> str:
        """Explain Bloch sphere"""
        return """🌐 **Bloch Sphere** - Visualizing Quantum States

The Bloch sphere is a beautiful geometric representation of a single qubit's quantum state.

**The Sphere:**
• Surface of a unit sphere
• Every point represents a unique qubit state
• Provides intuitive visualization

**Key Locations:**

**North Pole (top)**: |0⟩ state
**South Pole (bottom)**: |1⟩ state
**Equator**: Equal superposition states
• **Front**: |+⟩ = (|0⟩ + |1⟩)/√2
• **Back**: |−⟩ = (|0⟩ − |1⟩)/√2
• **Right**: |+i⟩ = (|0⟩ + i|1⟩)/√2
• **Left**: |−i⟩ = (|0⟩ − i|1⟩)/√2

**Coordinates:**
Any qubit state can be written as:
|ψ⟩ = cos(θ/2)|0⟩ + e^(iφ)sin(θ/2)|1⟩

Where:
• θ (theta): Polar angle (0 to π)
• φ (phi): Azimuthal angle (0 to 2π)

**Quantum Gates as Rotations:**
• **Pauli-X**: 180° rotation around X-axis
• **Pauli-Y**: 180° rotation around Y-axis
• **Pauli-Z**: 180° rotation around Z-axis
• **Hadamard**: More complex rotation

**Why It's Useful:**
1. Visualize quantum operations
2. Understand gate effects geometrically
3. Design quantum circuits intuitively
4. Explain quantum concepts visually

**Limitation:**
Only works for single qubits! For multiple qubits, the state space becomes multi-dimensional (can't visualize easily)."""

    def _general_explanation(self, question: str, context: str, level: str) -> str:
        """Generate comprehensive dynamic explanation using context"""
        if context:
            # Extract key information from context
            question_lower = question.lower()
            
            # Provide a comprehensive response using the context
            response = f"""🎓 **Quantum Computing Insight**

**Your Question:** {question}

**📚 Knowledge Base Information:**
{context}

**💡 Key Understanding ({level} level):**
"""
            
            if level == "beginner":
                response += """Quantum computing uses the weird and wonderful properties of quantum mechanics to process information in fundamentally different ways than classical computers.

Think of it like this: While a regular computer uses bits (like light switches that are either ON or OFF), quantum computers use qubits that can be ON, OFF, or BOTH at the same time! This is called superposition.

"""
            elif level == "intermediate":
                response += """Quantum computing leverages quantum mechanical phenomena such as superposition, entanglement, and interference to perform computations. These properties allow quantum algorithms to explore solution spaces more efficiently than classical algorithms for certain problem types.

"""
            else:  # advanced
                response += """Quantum computing exploits quantum mechanical effects including state superposition, quantum entanglement, and quantum interference within Hilbert space to achieve computational advantages. The quantum circuit model utilizes unitary transformations on qubit register states to implement quantum algorithms.

"""
            
            # Add practical insights
            response += """**🔬 Practical Applications:**
"""
            if "algorithm" in question_lower:
                response += """• Shor's Algorithm: Factoring large numbers exponentially faster
• Grover's Algorithm: Searching databases with quadratic speedup
• Quantum Machine Learning: Pattern recognition and optimization

"""
            elif "hardware" in question_lower or "computer" in question_lower:
                response += """• IBM Quantum: Superconducting transmon qubits (up to 127 qubits)
• Google Sycamore: 54-qubit processor achieving quantum supremacy
• IonQ: Trapped ion systems with high gate fidelities

"""
            else:
                response += """• Cryptography: Breaking RSA, creating quantum-safe encryption
• Drug Discovery: Simulating molecular interactions
• Optimization: Supply chain, logistics, financial modeling
• AI/ML: Quantum neural networks and quantum kernels

"""
            
            response += """**📖 Want to Learn More?**
• Ask specific questions about quantum concepts
• Try the Circuit Simulator to visualize quantum operations
• Generate a personalized Learning Path
• Search the Knowledge Base for related topics

**💭 Follow-up Questions You Might Ask:**
"""
            
            if "superposition" in context.lower():
                response += """• "Show me a superposition example with the Hadamard gate"
• "How is superposition different from classical probability?"
"""
            if "entanglement" in context.lower():
                response += """• "Create a Bell state circuit to demonstrate entanglement"
• "Why is entanglement important for quantum computing?"
"""
            if "gate" in context.lower():
                response += """• "What are the basic quantum gates?"
• "How do quantum gates differ from classical logic gates?"
"""
            
            return response
            
        else:
            return """🤖 **Welcome to Quantum Computing Education!**

I'm here to help you understand quantum computing concepts with real, comprehensive answers!

**💡 What I Can Explain:**

**Fundamentals:**
• Qubits vs Classical Bits - The foundation of quantum computing
• Superposition - Being in multiple states simultaneously
• Entanglement - "Spooky action at a distance"
• Quantum Measurement - How observation affects quantum states

**Quantum Gates & Circuits:**
• Single-qubit gates (X, Y, Z, H, T)
• Multi-qubit gates (CNOT, Toffoli)
• Building quantum circuits
• Quantum circuit visualization

**Quantum Algorithms:**
• Shor's Algorithm - Factoring large numbers
• Grover's Algorithm - Database searching
• Quantum Fourier Transform
• Variational Quantum Eigensolver (VQE)

**Advanced Topics:**
• Quantum Error Correction
• Decoherence and Noise
• Quantum Hardware Platforms
• Quantum Machine Learning

**🎯 Try These Questions:**

**Beginner:**
• "What is a qubit in simple terms?"
• "Explain superposition with an example"
• "How does quantum entanglement work?"

**Intermediate:**
• "How do quantum gates manipulate qubits?"
• "Explain the CNOT gate with a circuit"
• "What makes Grover's algorithm fast?"

**Advanced:**
• "Explain quantum error correction codes"
• "How does the quantum Fourier transform work?"
• "What are variational quantum algorithms?"

**🔧 Other Features:**
• 📚 Generate personalized learning paths
• ⚛️ Simulate real quantum circuits
• 🔍 Search 15+ quantum concepts
• 📄 Summarize research papers

Ask me anything about quantum computing, and I'll provide detailed, informative answers!"""

    def summarize_paper(self, paper_text: str, max_length: int = 200) -> str:
        """
        Summarize a research paper into simple language
        
        Args:
            paper_text: Full text or abstract of paper
            max_length: Maximum summary length
            
        Returns:
            Simplified summary
        """
        if not self.summarizer:
            # Fallback: Simple extraction
            sentences = paper_text.split('.')
            return '. '.join(sentences[:3]) + '.' if len(sentences) >= 3 else paper_text
        
        try:
            # Use transformers summarization
            summary = self.summarizer(
                paper_text,
                max_length=max_length,
                min_length=50,
                do_sample=False
            )
            return summary[0]['summary_text']
        except Exception as e:
            logger.error(f"Error in summarization: {e}")
            # Fallback
            sentences = paper_text.split('.')
            return '. '.join(sentences[:3]) + '.'

    def generate_learning_path(self, current_level: str = "beginner", goal: str = "general") -> Dict:
        """
        Generate personalized learning path
        
        Args:
            current_level: User's current knowledge level
            goal: Learning goal (general/algorithms/hardware/theory)
            
        Returns:
            Structured learning path
        """
        paths = {
            "beginner": {
                "general": [
                    {"week": 1, "topic": "What is Quantum Computing?", "concepts": ["Qubits vs Bits", "Why Quantum?", "Applications"]},
                    {"week": 2, "topic": "Superposition", "concepts": ["Wave functions", "Probability amplitudes", "Measurement"]},
                    {"week": 3, "topic": "Quantum Gates", "concepts": ["Pauli gates", "Hadamard gate", "Basic circuits"]},
                    {"week": 4, "topic": "Entanglement", "concepts": ["Bell states", "EPR pairs", "Non-locality"]},
                    {"week": 5, "topic": "Simple Quantum Circuits", "concepts": ["Circuit notation", "Building circuits", "Simulation"]},
                    {"week": 6, "topic": "Introduction to Algorithms", "concepts": ["Quantum parallelism", "Interference", "Simple algorithms"]}
                ]
            },
            "intermediate": {
                "general": [
                    {"week": 1, "topic": "Advanced Gates", "concepts": ["Rotation gates", "Controlled gates", "Multi-qubit gates"]},
                    {"week": 2, "topic": "Quantum Algorithms", "concepts": ["Deutsch-Jozsa", "Bernstein-Vazirani", "Simon's algorithm"]},
                    {"week": 3, "topic": "Grover's Algorithm", "concepts": ["Amplitude amplification", "Oracle design", "Implementation"]},
                    {"week": 4, "topic": "Quantum Fourier Transform", "concepts": ["QFT circuit", "Applications", "Implementation"]},
                    {"week": 5, "topic": "Variational Algorithms", "concepts": ["VQE", "QAOA", "Hybrid computing"]},
                    {"week": 6, "topic": "Error Analysis", "concepts": ["Noise in quantum systems", "Decoherence", "Mitigation"]}
                ]
            },
            "advanced": {
                "general": [
                    {"week": 1, "topic": "Shor's Algorithm", "concepts": ["Period finding", "Modular arithmetic", "Implementation"]},
                    {"week": 2, "topic": "Quantum Error Correction", "concepts": ["Stabilizer codes", "Surface codes", "Fault tolerance"]},
                    {"week": 3, "topic": "Quantum Complexity Theory", "concepts": ["BQP", "QMA", "Complexity classes"]},
                    {"week": 4, "topic": "Advanced Quantum Algorithms", "concepts": ["HHL algorithm", "Quantum walks", "Amplitude estimation"]},
                    {"week": 5, "topic": "Quantum Hardware", "concepts": ["Superconducting qubits", "Ion traps", "Topological qubits"]},
                    {"week": 6, "topic": "Quantum Machine Learning", "concepts": ["Quantum neural networks", "Quantum kernels", "Applications"]}
                ]
            }
        }
        
        path = paths.get(current_level, {}).get(goal, paths["beginner"]["general"])
        
        return {
            "level": current_level,
            "goal": goal,
            "duration_weeks": len(path),
            "path": path,
            "resources": [
                "Qiskit Textbook: https://qiskit.org/textbook",
                "IBM Quantum Experience",
                "Nielsen & Chuang: Quantum Computation and Quantum Information"
            ]
        }


# Singleton instance
_explainer = None

def get_explainer() -> QuantumExplainer:
    """Get or create explanation generator instance"""
    global _explainer
    if _explainer is None:
        _explainer = QuantumExplainer()
    return _explainer
