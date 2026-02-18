"""
Quantum Circuit Simulator using Qiskit
Creates, simulates, and visualizes quantum circuits
"""

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import Aer
from qiskit.visualization import plot_histogram, plot_bloch_multivector
import matplotlib.pyplot as plt
import io
import base64
from typing import Dict, List, Tuple, Optional
import logging
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuantumCircuitSimulator:
    """Qiskit-based quantum circuit simulator"""
    
    def __init__(self):
        """Initialize quantum circuit simulator"""
        self.simulator = Aer.get_backend('qasm_simulator')
        self.statevector_sim = Aer.get_backend('statevector_simulator')
        logger.info("✅ Quantum circuit simulator initialized")
    
    def create_bell_state(self) -> QuantumCircuit:
        """
        Create a Bell state (maximally entangled pair)
        Circuit: |Φ⁺⟩ = (|00⟩ + |11⟩)/√2
        """
        qc = QuantumCircuit(2, 2)
        qc.h(0)  # Hadamard on qubit 0
        qc.cx(0, 1)  # CNOT with control=0, target=1
        qc.measure([0, 1], [0, 1])
        return qc
    
    def create_ghz_state(self, num_qubits: int = 3) -> QuantumCircuit:
        """
        Create a GHZ state (multi-qubit entanglement)
        |GHZ⟩ = (|000...⟩ + |111...⟩)/√2
        """
        qc = QuantumCircuit(num_qubits, num_qubits)
        qc.h(0)
        for i in range(num_qubits - 1):
            qc.cx(i, i + 1)
        qc.measure(range(num_qubits), range(num_qubits))
        return qc
    
    def create_superposition(self, num_qubits: int = 1) -> QuantumCircuit:
        """
        Create equal superposition of all basis states
        |ψ⟩ = (1/√2ⁿ) Σ|x⟩
        """
        qc = QuantumCircuit(num_qubits, num_qubits)
        for i in range(num_qubits):
            qc.h(i)
        qc.measure(range(num_qubits), range(num_qubits))
        return qc
    
    def create_quantum_teleportation(self) -> QuantumCircuit:
        """
        Create quantum teleportation circuit
        Teleports quantum state from qubit 0 to qubit 2
        """
        qc = QuantumCircuit(3, 3)
        
        # Prepare state to teleport (example: random state)
        qc.ry(np.pi/4, 0)
        qc.barrier()
        
        # Create Bell pair between qubits 1 and 2
        qc.h(1)
        qc.cx(1, 2)
        qc.barrier()
        
        # Bell measurement on qubits 0 and 1
        qc.cx(0, 1)
        qc.h(0)
        qc.barrier()
        
        # Measure qubits 0 and 1
        qc.measure([0, 1], [0, 1])
        qc.barrier()
        
        # Apply corrections on qubit 2 based on measurements
        qc.cx(1, 2)
        qc.cz(0, 2)
        
        qc.measure(2, 2)
        return qc
    
    def create_grover_2qubit(self) -> QuantumCircuit:
        """
        Create Grover's algorithm for 2 qubits (search for |11⟩)
        """
        qc = QuantumCircuit(2, 2)
        
        # Initialize: equal superposition
        qc.h([0, 1])
        qc.barrier()
        
        # Oracle: mark |11⟩
        qc.cz(0, 1)
        qc.barrier()
        
        # Diffusion operator
        qc.h([0, 1])
        qc.x([0, 1])
        qc.cz(0, 1)
        qc.x([0, 1])
        qc.h([0, 1])
        qc.barrier()
        
        qc.measure([0, 1], [0, 1])
        return qc
    
    def create_qft_circuit(self, num_qubits: int = 3) -> QuantumCircuit:
        """
        Create Quantum Fourier Transform circuit
        """
        qc = QuantumCircuit(num_qubits, num_qubits)
        
        def qft_rotations(circuit, n):
            if n == 0:
                return circuit
            n -= 1
            circuit.h(n)
            for qubit in range(n):
                circuit.cp(np.pi/2**(n-qubit), qubit, n)
            qft_rotations(circuit, n)
        
        def swap_registers(circuit, n):
            for qubit in range(n//2):
                circuit.swap(qubit, n-qubit-1)
            return circuit
        
        qft_rotations(qc, num_qubits)
        swap_registers(qc, num_qubits)
        qc.measure(range(num_qubits), range(num_qubits))
        
        return qc
    
    def create_custom_circuit(self, gates: List[Dict]) -> QuantumCircuit:
        """
        Create custom circuit from gate specifications
        
        Args:
            gates: List of gate dictionaries with 'type', 'target', 'control' (optional)
        
        Example:
            gates = [
                {'type': 'h', 'target': 0},
                {'type': 'cx', 'control': 0, 'target': 1},
                {'type': 'measure', 'target': [0, 1]}
            ]
        """
        # Determine number of qubits needed
        max_qubit = 0
        for gate in gates:
            if 'target' in gate:
                target = gate['target']
                if isinstance(target, list):
                    max_qubit = max(max_qubit, max(target))
                else:
                    max_qubit = max(max_qubit, target)
            if 'control' in gate:
                max_qubit = max(max_qubit, gate['control'])
        
        num_qubits = max_qubit + 1
        qc = QuantumCircuit(num_qubits, num_qubits)
        
        # Apply gates
        for gate in gates:
            gate_type = gate['type'].lower()
            target = gate.get('target', 0)
            
            if gate_type == 'h':
                qc.h(target)
            elif gate_type == 'x':
                qc.x(target)
            elif gate_type == 'y':
                qc.y(target)
            elif gate_type == 'z':
                qc.z(target)
            elif gate_type == 'cx' or gate_type == 'cnot':
                qc.cx(gate['control'], target)
            elif gate_type == 's':
                qc.s(target)
            elif gate_type == 't':
                qc.t(target)
            elif gate_type == 'rx':
                qc.rx(gate.get('angle', np.pi/2), target)
            elif gate_type == 'ry':
                qc.ry(gate.get('angle', np.pi/2), target)
            elif gate_type == 'rz':
                qc.rz(gate.get('angle', np.pi/2), target)
            elif gate_type == 'measure':
                if isinstance(target, list):
                    qc.measure(target, target)
                else:
                    qc.measure(target, target)
            elif gate_type == 'barrier':
                qc.barrier()
        
        return qc
    
    def simulate_circuit(self, circuit: QuantumCircuit, shots: int = 1024) -> Dict:
        """
        Simulate quantum circuit and return results
        
        Args:
            circuit: Quantum circuit to simulate
            shots: Number of measurement shots
            
        Returns:
            Dictionary with counts and probabilities
        """
        try:
            # Transpile for simulator
            transpiled = transpile(circuit, self.simulator)
            
            # Run simulation
            job = self.simulator.run(transpiled, shots=shots)
            result = job.result()
            counts = result.get_counts()
            
            # Calculate probabilities
            probabilities = {state: count/shots for state, count in counts.items()}
            
            return {
                'counts': counts,
                'probabilities': probabilities,
                'shots': shots
            }
        except Exception as e:
            logger.error(f"Error simulating circuit: {e}")
            return {'error': str(e)}
    
    def get_statevector(self, circuit: QuantumCircuit) -> np.ndarray:
        """
        Get statevector of circuit (before measurement)
        
        Args:
            circuit: Quantum circuit (without measurements)
            
        Returns:
            Statevector as numpy array
        """
        try:
            # Remove measurements for statevector
            qc_no_measure = circuit.copy()
            qc_no_measure.remove_final_measurements()
            
            # Run statevector simulation
            job = self.statevector_sim.run(qc_no_measure)
            result = job.result()
            statevector = result.get_statevector()
            
            return statevector
        except Exception as e:
            logger.error(f"Error getting statevector: {e}")
            return None
    
    def visualize_circuit(self, circuit: QuantumCircuit) -> str:
        """
        Create circuit diagram and return as base64 image
        
        Args:
            circuit: Quantum circuit to visualize
            
        Returns:
            Base64 encoded PNG image
        """
        try:
            fig = circuit.draw('mpl', style='iqp')
            
            # Convert to base64
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode()
            plt.close(fig)
            
            return img_base64
        except Exception as e:
            logger.error(f"Error visualizing circuit: {e}")
            return None
    
    def visualize_results(self, counts: Dict) -> str:
        """
        Create histogram of measurement results
        
        Args:
            counts: Measurement counts dictionary
            
        Returns:
            Base64 encoded PNG image
        """
        try:
            fig = plot_histogram(counts, figsize=(10, 6))
            
            # Convert to base64
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode()
            plt.close(fig)
            
            return img_base64
        except Exception as e:
            logger.error(f"Error visualizing results: {e}")
            return None
    
    def visualize_bloch_sphere(self, statevector: np.ndarray) -> str:
        """
        Visualize quantum state on Bloch sphere(s)
        
        Args:
            statevector: Quantum statevector
            
        Returns:
            Base64 encoded PNG image
        """
        try:
            fig = plot_bloch_multivector(statevector)
            
            # Convert to base64
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode()
            plt.close(fig)
            
            return img_base64
        except Exception as e:
            logger.error(f"Error visualizing Bloch sphere: {e}")
            return None
    
    def get_circuit_info(self, circuit: QuantumCircuit) -> Dict:
        """
        Get information about circuit
        
        Args:
            circuit: Quantum circuit
            
        Returns:
            Dictionary with circuit information
        """
        return {
            'num_qubits': circuit.num_qubits,
            'num_classical_bits': circuit.num_clbits,
            'depth': circuit.depth(),
            'size': circuit.size(),
            'operations': dict(circuit.count_ops()),
            'circuit_str': str(circuit)
        }
    
    def get_example_circuits(self) -> Dict[str, QuantumCircuit]:
        """
        Get dictionary of example circuits
        
        Returns:
            Dictionary mapping names to circuits
        """
        return {
            'Bell State': self.create_bell_state(),
            'GHZ State (3 qubits)': self.create_ghz_state(3),
            'Superposition (2 qubits)': self.create_superposition(2),
            'Grover 2-qubit': self.create_grover_2qubit(),
            'Quantum Teleportation': self.create_quantum_teleportation(),
            'QFT (3 qubits)': self.create_qft_circuit(3)
        }
    
    def run_circuit_example(self, example_name: str, shots: int = 1024) -> Dict:
        """
        Run a predefined example circuit
        
        Args:
            example_name: Name of example circuit
            shots: Number of measurements
            
        Returns:
            Dictionary with circuit, results, and visualizations
        """
        examples = self.get_example_circuits()
        
        if example_name not in examples:
            return {'error': f'Example "{example_name}" not found. Available: {list(examples.keys())}'}
        
        circuit = examples[example_name]
        
        # Get circuit info
        info = self.get_circuit_info(circuit)
        
        # Simulate
        results = self.simulate_circuit(circuit, shots)
        
        # Visualizations
        circuit_viz = self.visualize_circuit(circuit)
        results_viz = self.visualize_results(results['counts']) if 'counts' in results else None
        
        # Get statevector (before measurement)
        circuit_no_measure = circuit.copy()
        circuit_no_measure.remove_final_measurements()
        statevector = self.get_statevector(circuit_no_measure)
        bloch_viz = self.visualize_bloch_sphere(statevector) if statevector is not None and circuit.num_qubits <= 2 else None
        
        return {
            'circuit_name': example_name,
            'circuit_info': info,
            'simulation_results': results,
            'circuit_diagram': circuit_viz,
            'results_histogram': results_viz,
            'bloch_sphere': bloch_viz
        }


# Singleton instance
_simulator = None

def get_simulator() -> QuantumCircuitSimulator:
    """Get or create circuit simulator instance"""
    global _simulator
    if _simulator is None:
        _simulator = QuantumCircuitSimulator()
    return _simulator
