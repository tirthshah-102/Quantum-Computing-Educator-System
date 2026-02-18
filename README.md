# 🎓 Quantum Computing Educator System

An **AI-powered quantum computing education system** with human-like mentor behavior, built entirely with Python and Python libraries.

## 🌟 Features

- **🤖 AI-Powered Explanations**: Human-like explanations of quantum concepts using transformers
- **📚 Personalized Learning Paths**: Step-by-step roadmaps from beginner to advanced
- **⚛️ Quantum Circuit Simulator**: Simulate and visualize quantum circuits with Qiskit
- **🔍 Semantic Search**: Find relevant quantum concepts using sentence-transformers and FAISS
- **📄 Research Paper Summarizer**: Simplify complex papers into easy-to-understand summaries
- **💾 Learning History**: Track user progress with MongoDB (with fallback storage)
- **🌐 Web Interface**: Beautiful Gradio frontend with multiple tabs
- **🔌 REST API**: FastAPI backend with comprehensive endpoints

## 🏗️ Architecture

```
quantum_computing_educator/
│
├── main.py                      # FastAPI backend server
├── quantum_engine.py            # Core integration engine
├── explanation_generator.py     # AI explanations using transformers
├── circuit_simulator.py         # Qiskit quantum circuit simulator
├── database.py                  # MongoDB integration (with fallback)
├── faiss_index.py              # Semantic search engine
├── gradio_app.py               # Gradio web interface
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 📦 Technologies Used

- **FastAPI** - High-performance REST API backend
- **Gradio** - Interactive web interface
- **Qiskit** - Quantum circuit simulation and visualization
- **Transformers** - AI explanation generation (BART for summarization)
- **Sentence-Transformers** - Semantic embeddings for search
- **FAISS** - Fast vector similarity search
- **MongoDB + PyMongo** - Database (with in-memory fallback)
- **Pandas & NumPy** - Data processing
- **Matplotlib** - Visualization

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) MongoDB installed locally

### Step 1: Clone or Download

Download all the project files to a directory.

### Step 2: Install Dependencies

```bash
cd "d:\Hackthon\Quantum Computing Educator"
pip install -r requirements.txt
```

**Note**: Installing all dependencies may take 5-10 minutes as it downloads AI models and quantum libraries.

### Step 3: (Optional) Install MongoDB

MongoDB is optional. The system includes an in-memory fallback if MongoDB is not available.

**Windows:**
- Download from: https://www.mongodb.com/try/download/community
- Install and run MongoDB service

**Or use Docker:**
```bash
docker run -d -p 27017:27017 --name mongodb mongo:latest
```

## 🎮 Usage

### Gradio Web Interface (⭐ Recommended)

**Quick Start:**

```bash
python gradio_app.py
```

The application will **automatically open in your browser** at: **http://localhost:7860**

**Features:**
- 💬 **Ask Questions** - Get AI explanations
- 📚 **Learning Path** - Generate personalized roadmap
- ⚛️ **Circuit Simulator** - Visualize quantum circuits
- 🔍 **Search** - Explore knowledge base
- 📄 **Paper Summarizer** - Simplify research papers
- 📖 **Learning History** - Track progress

## 🎯 Example Questions

**Beginner:**
- "What is a qubit?"
- "Explain superposition"
- "How does quantum entanglement work?"

**Intermediate:**
- "How do quantum gates work?"
- "Explain the Hadamard gate"
- "What is the CNOT gate?"

**Advanced:**
- "Explain Shor's algorithm"
- "How does quantum error correction work?"
- "What is the quantum Fourier transform?"

## 📚 Available Quantum Circuits

The system includes several pre-built quantum circuits:

1. **Bell State** - Maximally entangled two-qubit state
2. **GHZ State (3 qubits)** - Multi-qubit entanglement
3. **Superposition (2 qubits)** - Equal superposition of all states
4. **Grover 2-qubit** - Quantum search algorithm demo
5. **Quantum Teleportation** - Teleport quantum state
6. **QFT (3 qubits)** - Quantum Fourier Transform

## 🎓 Learning Concepts Covered

### Beginner Level
- What is a qubit?
- Superposition
- Quantum measurement
- Basic quantum gates (X, H)
- Entanglement
- Simple circuits

### Intermediate Level
- Advanced gates (Rotation, Phase gates)
- Quantum algorithms (Deutsch-Jozsa, Grover's)
- Quantum Fourier Transform
- Variational algorithms (VQE, QAOA)
- Decoherence and noise

### Advanced Level
- Shor's algorithm
- Quantum error correction
- Quantum complexity theory
- Advanced quantum algorithms
- Quantum hardware implementations
- Quantum machine learning

## 🔧 Configuration

### MongoDB Configuration

Edit `database.py` to change MongoDB connection:

```python
db = QuantumDatabase(
    connection_string="mongodb://localhost:27017/",
    db_name="quantum_educator"
)
```

### AI Model Configuration

Edit `explanation_generator.py` to use different models:

```python
self.summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn",  # Change to other model
    device=self.device
)
```

### Search Model Configuration

Edit `faiss_index.py` to change embedding model:

```python
self.model = SentenceTransformer("all-MiniLM-L6-v2")  # Change model
```

## 🐛 Troubleshooting

### Issue: MongoDB Connection Failed

**Solution**: The system automatically falls back to in-memory storage. If you want to use MongoDB:
1. Ensure MongoDB is installed and running
2. Check connection string in `database.py`
3. Verify port 27017 is open

### Issue: CUDA/GPU Errors

**Solution**: The system uses CPU by default. To enable GPU:
1. Install CUDA-enabled PyTorch
2. Change `use_gpu=True` in `explanation_generator.py`

### Issue: Models Downloading Slowly

**Solution**: First run downloads AI models (1-2 GB). Be patient or use faster internet.

### Issue: Import Errors

**Solution**: Ensure all dependencies are installed:
```bash
pip install -r requirements.txt --upgrade
```

### Issue: Port Already in Use

**Solution**: Change port in the Python file:
- Gradio: `server_port=7860` in `gradio_app.py`

## 📊 System Requirements

**Minimum:**
- Python 3.8+
- 4 GB RAM
- 5 GB disk space
- CPU with AVX support

**Recommended:**
- Python 3.9+
- 8 GB RAM
- 10 GB disk space
- GPU (optional, for faster AI inference)

## 🔐 Security Notes

This is an educational system. For production use:
- Add authentication to API endpoints
- Use environment variables for sensitive config
- Enable HTTPS
- Implement rate limiting
- Secure MongoDB with authentication

## 📝 Adding Custom Content

### Add Quantum Concept

```python
from quantum_engine import get_engine

engine = get_engine()
engine.add_concept(
    name="Quantum Tunneling",
    description="A quantum phenomenon where particles pass through barriers",
    level="advanced",
    category="quantum_mechanics"
)
```

### Add Custom Circuit

Edit `circuit_simulator.py` and add your circuit method, then add it to `get_example_circuits()`.

## 🤝 Contributing

This is an educational project. Feel free to:
- Add more quantum concepts to the knowledge base
- Improve AI explanations
- Add more circuit examples
- Enhance the UI
- Fix bugs

## 📖 Further Learning

**Recommended Resources:**
- Qiskit Textbook: https://qiskit.org/textbook
- IBM Quantum Experience: https://quantum-computing.ibm.com/
- Nielsen & Chuang: Quantum Computation and Quantum Information
- Microsoft Quantum Documentation

## 🎉 Features Showcase

### AI Explanations
The system provides context-aware, level-appropriate explanations:
- Beginner: Simple analogies and intuitive descriptions
- Intermediate: Mathematical formulations and practical examples
- Advanced: Formal theory and research-level detail

### Quantum Circuit Simulation
- Real quantum simulation using Qiskit
- Visual circuit diagrams
- Measurement histograms
- Statevector visualization

### Semantic Search
- Natural language queries
- Finds relevant concepts even with different wording
- Ranked results by relevance

### Learning Paths
- 6-week structured programs
- Progressive difficulty
- Topic-focused specializations

## 📞 Support

For questions or issues:
1. Check this README
2. Review error messages carefully
3. Ensure all dependencies are installed
4. Check Python version compatibility

## 📜 License

This project is for educational purposes. Feel free to use and modify for learning quantum computing.

## 🎯 Quick Start Summary

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run web interface (easiest)
python gradio_app.py

# 3. Open browser to http://localhost:7860

# 4. Start asking quantum questions!
```

---

**Built with ❤️ for quantum computing education**

**Happy Quantum Learning! 🚀⚛️**
