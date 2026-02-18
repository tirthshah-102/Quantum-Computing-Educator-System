"""
Gradio Frontend for Quantum Computing Educator
Human-like mentor chatbot interface
"""

import gradio as gr
from quantum_engine import get_engine
from PIL import Image
import io
import base64
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize engine
engine = get_engine()


def ask_question(question, level, user_id, history):
    """
    Process user question and return answer with conversation history
    """
    if not question.strip():
        return history, history, ""
    
    try:
        # Pass existing conversation history to maintain context
        result = engine.ask_quantum(question, user_id, level)
        answer = result['answer']
        topic = result.get('topic', 'general')
        
        # Format answer with topic
        formatted_answer = f"**Topic:** {topic.title()}\n\n{answer}"
        
        # Update chat history
        history = history + [[question, formatted_answer]]
        
        return history, history, ""
    except Exception as e:
        logger.error(f"Error in ask_question: {e}")
        error_msg = f"❌ Error: {str(e)}"
        history = history + [[question, error_msg]]
        return history, history, ""


def clear_conversation(user_id):
    """Clear conversation history for user"""
    try:
        engine.clear_conversation(user_id)
        return [], []
    except Exception as e:
        logger.error(f"Error clearing conversation: {e}")
        return [], []


def generate_path(level, goal, user_id):
    """
    Generate personalized learning path
    """
    try:
        path = engine.generate_learning_path(user_id, level, goal)
        
        # Format as markdown table
        path_text = f"# 📚 Your Learning Path\n\n"
        path_text += f"**Level:** {path['level'].title()}\n"
        path_text += f"**Goal:** {path['goal'].title()}\n"
        path_text += f"**Duration:** {path['duration_weeks']} weeks\n\n"
        
        path_text += "## Weekly Schedule\n\n"
        
        for week_data in path['path']:
            week_num = week_data['week']
            topic = week_data['topic']
            concepts = week_data['concepts']
            
            path_text += f"### Week {week_num}: {topic}\n"
            path_text += "**Concepts to learn:**\n"
            for concept in concepts:
                path_text += f"- {concept}\n"
            path_text += "\n"
        
        path_text += "## 📖 Recommended Resources\n\n"
        for resource in path.get('resources', []):
            path_text += f"- {resource}\n"
        
        return path_text
    except Exception as e:
        logger.error(f"Error in generate_path: {e}")
        return f"❌ Error: {str(e)}"


def simulate_quantum_circuit(circuit_name, shots):
    """
    Simulate quantum circuit and display results
    """
    try:
        if not circuit_name:
            return "⚠️ Please select a circuit!", None, None
        
        result = engine.simulate_circuit(circuit_name=circuit_name, shots=shots)
        
        if 'error' in result:
            return f"❌ Error: {result['error']}", None, None
        
        # Format circuit info
        info = result['circuit_info']
        info_text = f"# ⚛️ {result['circuit_name']}\n\n"
        info_text += f"**Number of Qubits:** {info['num_qubits']}\n"
        info_text += f"**Circuit Depth:** {info['depth']}\n"
        info_text += f"**Total Gates:** {info['size']}\n"
        info_text += f"**Operations:** {info['operations']}\n\n"
        
        # Add results
        sim_results = result['simulation_results']
        info_text += f"## Measurement Results ({shots} shots)\n\n"
        if 'counts' in sim_results:
            counts = sim_results['counts']
            info_text += "| State | Count | Probability |\n"
            info_text += "|-------|-------|-------------|\n"
            for state, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
                prob = count / shots * 100
                info_text += f"| {state} | {count} | {prob:.2f}% |\n"
        
        # Convert circuit diagram from base64
        circuit_img = None
        if result.get('circuit_diagram'):
            circuit_img = base64_to_image(result['circuit_diagram'])
        
        # Convert results histogram from base64
        results_img = None
        if result.get('results_histogram'):
            results_img = base64_to_image(result['results_histogram'])
        
        return info_text, circuit_img, results_img
    except Exception as e:
        logger.error(f"Error in simulate_quantum_circuit: {e}")
        return f"❌ Error: {str(e)}", None, None


def base64_to_image(base64_str):
    """Convert base64 string to PIL Image"""
    try:
        img_data = base64.b64decode(base64_str)
        img = Image.open(io.BytesIO(img_data))
        return img
    except Exception as e:
        logger.error(f"Error converting base64 to image: {e}")
        return None


def search_knowledge_base(query, top_k):
    """
    Search quantum computing knowledge base
    """
    try:
        if not query.strip():
            return "⚠️ Please enter a search query!"
        
        results = engine.search_knowledge(query, top_k)
        
        if not results:
            return "No results found."
        
        # Format results
        output = f"# 🔍 Search Results for: '{query}'\n\n"
        output += f"Found {len(results)} relevant results:\n\n"
        
        for i, result in enumerate(results, 1):
            metadata = result['metadata']
            topic = metadata.get('topic', 'Unknown')
            level = metadata.get('level', 'general')
            score = result['score']
            text = result['text']
            
            output += f"## {i}. {topic} ({level})\n"
            output += f"**Relevance Score:** {score:.4f}\n\n"
            output += f"{text}\n\n"
            output += "---\n\n"
        
        return output
    except Exception as e:
        logger.error(f"Error in search_knowledge_base: {e}")
        return f"❌ Error: {str(e)}"


def get_user_history_display(user_id, limit):
    """
    Display user's learning history
    """
    try:
        history = engine.get_user_history(user_id, limit)
        
        if not history:
            return "No learning history found for this user."
        
        # Format history
        output = f"# 📖 Learning History for User: {user_id}\n\n"
        output += f"Showing last {len(history)} interactions:\n\n"
        
        for i, entry in enumerate(reversed(history), 1):
            question = entry.get('question', 'N/A')
            topic = entry.get('topic', 'general')
            timestamp = entry.get('timestamp', 'N/A')
            
            output += f"## {i}. {topic.title()}\n"
            output += f"**Question:** {question}\n"
            output += f"**Time:** {timestamp}\n\n"
            output += "---\n\n"
        
        return output
    except Exception as e:
        logger.error(f"Error in get_user_history_display: {e}")
        return f"❌ Error: {str(e)}"


def summarize_research_paper(title, abstract):
    """
    Summarize research paper
    """
    try:
        if not abstract.strip():
            return "⚠️ Please enter paper text or abstract!"
        
        result = engine.summarize_paper(abstract, title)
        
        output = f"# 📄 Paper Summary\n\n"
        output += f"**Title:** {result['title']}\n\n"
        output += f"## Summary\n\n"
        output += f"{result['summary']}\n\n"
        output += f"---\n\n"
        output += f"**Original Length:** {result['original_length']} characters\n"
        output += f"**Summary Length:** {result['summary_length']} characters\n"
        output += f"**Compression Ratio:** {result['original_length'] / result['summary_length']:.2f}x\n"
        
        return output
    except Exception as e:
        logger.error(f"Error in summarize_research_paper: {e}")
        return f"❌ Error: {str(e)}"


# Create Gradio Interface
def create_interface():
    """Create Gradio web interface with enhanced styling"""
    
    # Comprehensive CSS for vibrant colorful light mode
    custom_css = """
    /* ========== IMPORTS ========== */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

    /* ========== Global Styles ========== */
    :root {
        /* Vibrant palette */
        --primary: #7c3aed;         /* violet */
        --primary-light: #a78bfa;
        --secondary: #f97316;       /* orange */
        --pink: #ec4899;
        --cyan: #06b6d4;
        --amber: #f59e0b;
        --lime: #84cc16;
        --success: #10b981;
        --info: #06b6d4;
        --surface: #ffffff;
        /* Colorful animated background */
        --bg: linear-gradient(135deg, #fdf2f8 0%, #f3e8ff 30%, #e0f2fe 60%, #fff7ed 100%);
        --text: #0f172a;
        --text-secondary: #475569;
        --border: #e2e8f0;
        --radius: 18px;
    }

    @keyframes bgPan {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .gradio-container {
        max-width: 1440px !important;
        margin: 0 auto !important;
        background: var(--bg) !important;
        background-size: 200% 200% !important;
        animation: bgPan 25s ease-in-out infinite !important;
        font-family: 'Poppins', 'Inter', sans-serif !important;
        padding: 0 20px !important;
    }

    /* ========== Hero Header ========== */
    .hero-header {
        background: linear-gradient(90deg, #7c3aed, #a855f7, #ec4899, #f97316);
        background-size: 300% 300%;
        animation: gradientShift 18s linear infinite;
        padding: 48px 40px;
        border-radius: 24px;
        text-align: center;
        margin-bottom: 32px;
        position: relative;
        overflow: hidden;
        box-shadow: 0 20px 60px rgba(99, 102, 241, 0.3);
    }

    .hero-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 60%);
        animation: shimmer 8s ease-in-out infinite;
    }

    @keyframes shimmer {
        0%, 100% { transform: translate(0, 0) rotate(0deg); }
        50% { transform: translate(10%, 10%) rotate(5deg); }
    }

    .hero-header h1, .hero-header p, .hero-header span, .hero-header * {
        color: #ffffff !important;
        position: relative;
        z-index: 1;
    }

    .hero-title {
        font-size: 2.8em;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0 0 8px 0;
        text-shadow: 0 2px 10px rgba(0,0,0,0.15);
    }

    .hero-subtitle {
        font-size: 1.15em;
        opacity: 0.95;
        font-weight: 400;
        margin: 0;
    }

    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,0.2);
        backdrop-filter: blur(10px);
        padding: 6px 18px;
        border-radius: 50px;
        font-size: 0.85em;
        margin-top: 16px;
        border: 1px solid rgba(255,255,255,0.3);
    }

    /* ========== Status Pulse ========== */
    .status-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #34d399;
        margin-right: 8px;
        box-shadow: 0 0 8px #34d399;
        animation: pulse-dot 2s ease-in-out infinite;
    }

    @keyframes pulse-dot {
        0%, 100% { box-shadow: 0 0 4px #34d399; }
        50% { box-shadow: 0 0 16px #34d399, 0 0 30px rgba(52,211,153,0.3); }
    }

    /* ========== Feature Cards Row ========== */
    .feature-cards {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 16px;
        margin-bottom: 28px;
    }

    .feature-card {
        background: var(--surface);
        border-radius: 18px;
        padding: 24px 20px;
        text-align: center;
        box-shadow: 0 8px 28px rgba(124, 58, 237, 0.08);
        border: 1px solid var(--border);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }

    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 16px 40px rgba(124, 58, 237, 0.18);
        border-color: var(--primary-light);
    }

    .feature-icon {
        font-size: 2em;
        margin-bottom: 8px;
        display: block;
    }

    .feature-card h4 {
        margin: 4px 0;
        font-size: 0.95em;
        font-weight: 700;
        color: var(--text) !important;
    }

    .feature-card p {
        margin: 0;
        font-size: 0.8em;
        color: var(--text-secondary) !important;
        line-height: 1.4;
    }

    /* Colorful gradient backgrounds per card */
    .feature-card.fc-purple { background: linear-gradient(135deg, #ede9fe 0%, #ddd6fe 100%); }
    .feature-card.fc-pink   { background: linear-gradient(135deg, #fde2e8 0%, #fbcfe8 100%); }
    .feature-card.fc-cyan   { background: linear-gradient(135deg, #cffafe 0%, #e0f2fe 100%); }
    .feature-card.fc-amber  { background: linear-gradient(135deg, #fff7ed 0%, #fde68a 100%); }
    .feature-card.fc-green  { background: linear-gradient(135deg, #dcfce7 0%, #d1fae5 100%); }
    .feature-card.fc-rose   { background: linear-gradient(135deg, #ffe4e6 0%, #fecdd3 100%); }
    .feature-card.fc-purple *,
    .feature-card.fc-pink *,
    .feature-card.fc-cyan *,
    .feature-card.fc-amber *,
    .feature-card.fc-green *,
    .feature-card.fc-rose * { color: var(--text) !important; }

    /* ========== Info Card ========== */
    .info-card {
        background: linear-gradient(135deg, #ede9fe 0%, #e0f2fe 50%, #fce7f3 100%);
        border: none;
        border-left: 5px solid var(--primary);
        padding: 18px 22px;
        border-radius: var(--radius);
        margin: 12px 0 18px 0;
        font-size: 0.92em;
        color: var(--text) !important;
        font-weight: 500;
        box-shadow: 0 2px 12px rgba(99, 102, 241, 0.08);
    }

    .info-card * {
        color: var(--text) !important;
    }

    .info-card-green {
        background: linear-gradient(135deg, #d1fae5 0%, #e0f2fe 100%);
        border-left-color: #10b981;
    }

    .info-card-amber {
        background: linear-gradient(135deg, #fef3c7 0%, #fff7ed 100%);
        border-left-color: #f59e0b;
    }

    .info-card-rose {
        background: linear-gradient(135deg, #ffe4e6 0%, #fce7f3 100%);
        border-left-color: #f43f5e;
    }

    /* ========== Buttons ========== */
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .primary-btn, button.primary {
        background: linear-gradient(90deg, #7c3aed, #a855f7, #ec4899, #f97316) !important;
        background-size: 300% 300% !important;
        animation: gradientShift 8s ease infinite !important;
        border: none !important;
        color: white !important;
        font-weight: 700 !important;
        font-size: 1em !important;
        padding: 14px 32px !important;
        border-radius: 16px !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 10px 24px rgba(124, 58, 237, 0.28) !important;
        cursor: pointer !important;
        text-transform: none !important;
        letter-spacing: 0.3px !important;
    }

    .primary-btn:hover, button.primary:hover {
        transform: translateY(-3px) scale(1.02) !important;
        box-shadow: 0 10px 30px rgba(99, 102, 241, 0.5) !important;
    }

    .primary-btn *, button.primary * {
        color: white !important;
    }

    button.secondary {
        background: var(--surface) !important;
        border: 2px solid var(--border) !important;
        color: var(--text) !important;
        font-weight: 600 !important;
        border-radius: 14px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05) !important;
    }

    button.secondary:hover {
        border-color: var(--primary-light) !important;
        background: #f5f3ff !important;
        transform: translateY(-1px) !important;
    }

    /* ========== Tabs ========== */
    .tabs {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        box-shadow: none !important;
    }

    .tab-nav {
        background: var(--surface) !important;
        border-radius: 18px !important;
        padding: 6px !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.06) !important;
        display: flex !important;
        gap: 4px !important;
        flex-wrap: wrap !important;
        border: 1px solid var(--border) !important;
        margin-bottom: 20px !important;
    }

    .tab-nav button {
        background: transparent !important;
        font-weight: 600 !important;
        color: var(--text-secondary) !important;
        font-size: 0.9em !important;
        border: none !important;
        padding: 12px 20px !important;
        border-radius: 14px !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: none !important;
    }

    .tab-nav button:hover {
        background: #f5f3ff !important;
        color: var(--primary) !important;
        transform: none !important;
        box-shadow: none !important;
    }

    .tab-nav button.selected {
        background: linear-gradient(90deg, #7c3aed, #a855f7, #ec4899) !important;
        background-size: 200% 200% !important;
        animation: gradientShift 10s linear infinite !important;
        color: white !important;
        box-shadow: 0 8px 24px rgba(124, 58, 237, 0.3) !important;
        transform: none !important;
    }

    .tab-nav button.selected * {
        color: white !important;
    }

    /* ========== Form / Block Containers ========== */
    .block, .form {
        background: var(--surface) !important;
        border-radius: var(--radius) !important;
        padding: 24px !important;
        box-shadow: 0 6px 24px rgba(124, 58, 237, 0.06) !important;
        margin: 8px 0 !important;
        border: 1px solid transparent !important;
        background-image: linear-gradient(var(--surface), var(--surface)),
            linear-gradient(135deg, #a78bfa, #ec4899, #f97316);
        background-origin: border-box;
        background-clip: padding-box, border-box;
    }

    /* ========== Input Fields ========== */
    textarea, input[type="text"], input[type="number"] {
        background: #fafbff !important;
        border: 2px solid var(--border) !important;
        color: var(--text) !important;
        border-radius: 12px !important;
        padding: 14px 16px !important;
        font-family: 'Poppins', sans-serif !important;
        font-size: 0.95em !important;
        transition: all 0.25s ease !important;
    }

    textarea:focus, input[type="text"]:focus, input[type="number"]:focus {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.12) !important;
        outline: none !important;
        background: #ffffff !important;
    }

    textarea::placeholder, input::placeholder {
        color: #94a3b8 !important;
        font-style: italic;
    }

    /* ========== Labels ========== */
    label, .label {
        color: var(--text) !important;
        font-weight: 600 !important;
        font-size: 0.92em !important;
        margin-bottom: 4px !important;
    }

    span.text-gray-500, .info {
        color: var(--text-secondary) !important;
    }

    /* ========== Dropdowns ========== */
    select, .dropdown {
        background: #fafbff !important;
        border: 2px solid var(--border) !important;
        border-radius: 12px !important;
        padding: 12px 14px !important;
        color: var(--text) !important;
        font-weight: 500 !important;
        font-family: 'Poppins', sans-serif !important;
    }

    select:focus, .dropdown:focus {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.12) !important;
    }

    /* ========== Sliders ========== */
    input[type="range"] {
        accent-color: #6366f1 !important;
    }

    /* ========== Output / Markdown ========== */
    .markdown-body, .output-box, .prose {
        background: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
        padding: 24px !important;
        box-shadow: 0 2px 12px rgba(0,0,0,0.03) !important;
        color: var(--text) !important;
        line-height: 1.7 !important;
    }

    .prose h1, .prose h2, .prose h3 {
        color: #4338ca !important;
        font-weight: 700 !important;
    }

    .prose strong {
        color: var(--text) !important;
    }

    .prose table {
        border-collapse: collapse;
        width: 100%;
        margin: 12px 0;
    }

    .prose th {
        background: linear-gradient(135deg, #ede9fe, #e0f2fe) !important;
        color: var(--text) !important;
        font-weight: 700;
        padding: 12px 16px;
        text-align: left;
        border-bottom: 2px solid var(--primary-light);
    }

    .prose td {
        padding: 10px 16px;
        border-bottom: 1px solid var(--border);
    }

    .prose tr:hover td {
        background: #faf5ff;
    }

    /* ========== Accordions ========== */
    .accordion {
        background: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 14px !important;
        overflow: hidden;
    }

    /* ========== Examples / Dataset Tables ========== */
    .examples {
        border-radius: 16px !important;
        padding: 18px !important;
        border: 2px solid transparent !important;
        background-image: linear-gradient(white, white),
                          linear-gradient(90deg, #7c3aed, #a855f7, #ec4899, #f97316);
        background-origin: border-box;
        background-clip: padding-box, border-box;
    }

    /* Force light backgrounds on ALL dataset/table elements inside examples */
    .examples table,
    .examples table thead,
    .examples table tbody,
    .examples table tr,
    .examples table th,
    .examples table td,
    .examples .dataset,
    .examples .dataset *,
    .dataset,
    .dataset table,
    .dataset thead,
    .dataset tbody,
    .dataset tr,
    .dataset th,
    .dataset td,
    .dataset *,
    table.dataframe,
    table.dataframe *,
    .wrap table,
    .wrap table * {
        background: white !important;
        background-color: white !important;
        color: var(--text) !important;
    }

    /* Dataset table header */
    .examples table thead tr th,
    .dataset table thead tr th,
    .examples th,
    .dataset th,
    table thead th {
        background: linear-gradient(135deg, #ede9fe, #e0f2fe) !important;
        background-color: #ede9fe !important;
        color: var(--text) !important;
        font-weight: 700 !important;
        padding: 12px 16px !important;
        border-bottom: 2px solid #c4b5fd !important;
        text-align: center !important;
    }

    /* Dataset table body rows */
    .examples table tbody tr,
    .dataset table tbody tr,
    .examples tbody tr,
    .dataset tbody tr {
        background: white !important;
        background-color: white !important;
        transition: all 0.2s ease !important;
        cursor: pointer !important;
    }

    .examples table tbody tr:hover,
    .dataset table tbody tr:hover,
    .examples tbody tr:hover,
    .dataset tbody tr:hover {
        background: #f5f3ff !important;
        background-color: #f5f3ff !important;
    }

    .examples table tbody tr:nth-child(even),
    .dataset table tbody tr:nth-child(even) {
        background: #fafbff !important;
        background-color: #fafbff !important;
    }

    .examples table tbody tr:nth-child(even):hover,
    .dataset table tbody tr:nth-child(even):hover {
        background: #f5f3ff !important;
        background-color: #f5f3ff !important;
    }

    /* Dataset table cells */
    .examples table tbody tr td,
    .dataset table tbody tr td,
    .examples td,
    .dataset td {
        background: transparent !important;
        color: var(--text) !important;
        padding: 10px 16px !important;
        border-bottom: 1px solid #f1f5f9 !important;
        font-weight: 500 !important;
        font-size: 0.92em !important;
    }

    /* Dataset wrapper container */
    .dataset .table-wrap,
    .dataset .wrap,
    .examples .table-wrap,
    .examples .wrap {
        background: white !important;
        border-radius: 12px !important;
        border: 1px solid var(--border) !important;
        overflow: hidden !important;
    }

    /* Example row text - ensure visibility */
    .examples table tbody tr td *,
    .dataset table tbody tr td *,
    .examples td span,
    .dataset td span,
    .examples td p,
    .dataset td p,
    .examples td div,
    .dataset td div {
        color: var(--text) !important;
        background: transparent !important;
    }

    /* Example buttons (for single-input examples displayed as buttons) */
    .examples button, .example-btn {
        background: var(--surface) !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
        padding: 10px 18px !important;
        color: var(--text) !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
        box-shadow: none !important;
    }

    .examples button span,
    .examples button * {
        color: var(--text) !important;
    }

    .examples button:hover {
        border-color: var(--primary) !important;
        background: #f5f3ff !important;
        color: var(--primary) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.12) !important;
    }

    /* Dataset pagination and controls */
    .dataset .footer,
    .examples .footer {
        background: #fafbff !important;
        border-top: 1px solid var(--border) !important;
    }

    .dataset .footer *,
    .examples .footer * {
        color: var(--text-secondary) !important;
    }

    /* Override any dark mode classes Gradio might inject */
    .dark .dataset *,
    .dark .examples *,
    .dark table *,
    [data-testid="dataset-table"] *,
    [class*="dataset"] *,
    [class*="Dataset"] * {
        background-color: white !important;
        color: var(--text) !important;
    }

    [data-testid="dataset-table"] thead *,
    [class*="dataset"] thead *,
    [class*="Dataset"] thead * {
        background: linear-gradient(135deg, #ede9fe, #e0f2fe) !important;
        background-color: #ede9fe !important;
    }

    [data-testid="dataset-table"] tbody tr:hover *,
    [class*="dataset"] tbody tr:hover * {
        background-color: #f5f3ff !important;
    }

    /* ========== Code Blocks ========== */
    pre, code {
        background: #f8fafc !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        padding: 14px !important;
        color: var(--text) !important;
        font-size: 0.9em !important;
    }

    /* ========== Images ========== */
    img {
        border-radius: 14px !important;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.08) !important;
        border: 1px solid var(--border) !important;
    }

    /* ========== Layout Spacing ========== */
    .row, .column {
        gap: 20px !important;
    }

    .tabitem {
        padding: 8px 0 !important;
    }

    /* ========== Section Header ========== */
    .section-title {
        font-size: 1.1em;
        font-weight: 700;
        color: var(--text) !important;
        margin: 8px 0 16px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid transparent;
        background: linear-gradient(var(--surface), var(--surface)) padding-box,
                    linear-gradient(135deg, #6366f1, #ec4899) border-box;
        border-bottom: 2px solid;
        border-image: linear-gradient(135deg, #6366f1, #ec4899) 1;
        display: inline-block;
    }

    /* ========== Stat Chip ========== */
    .stat-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: linear-gradient(135deg, #ede9fe 0%, #fce7f3 100%);
        padding: 8px 16px;
        border-radius: 50px;
        font-size: 0.85em;
        font-weight: 600;
        color: var(--text) !important;
        margin: 4px;
    }

    /* ========== Circuit Card ========== */
    .circuit-list {
        background: linear-gradient(135deg, #f0f9ff, #faf5ff);
        border-radius: 14px;
        padding: 18px;
        border: 1px solid var(--border);
    }

    .circuit-list h4 {
        margin: 0 0 10px 0;
        color: var(--text) !important;
        font-weight: 700;
    }

    .circuit-list li {
        padding: 4px 0;
        color: var(--text-secondary) !important;
        font-size: 0.9em;
    }

    .circuit-list strong {
        color: var(--primary) !important;
    }

    /* ========== Footer ========== */
    .app-footer {
        text-align: center;
        padding: 32px 20px;
        margin-top: 40px;
        border-top: 2px solid var(--border);
        background: linear-gradient(135deg, #faf5ff 0%, #f0f9ff 50%, #fdf2f8 100%);
        border-radius: 24px 24px 0 0;
    }

    .app-footer p {
        color: var(--text-secondary) !important;
        font-size: 0.9em;
        margin: 4px 0;
    }

    .footer-gradient-bar {
        height: 6px;
        background: linear-gradient(90deg, #7c3aed, #a855f7, #ec4899, #f97316, #10b981);
        background-size: 200% 200%;
        animation: gradientShift 12s linear infinite;
        border-radius: 6px;
        margin: 16px auto 0;
        max-width: 360px;
    }

    /* ========== About Page ========== */
    .about-hero {
        text-align: center;
        padding: 48px 20px;
        background: linear-gradient(135deg, #ede9fe 0%, #e0f2fe 50%, #fce7f3 100%);
        border-radius: 24px;
        margin-bottom: 24px;
    }

    .about-hero h1 {
        font-size: 2.5em;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
    }

    .about-hero p {
        color: var(--text-secondary) !important;
        font-size: 1.15em;
        margin: 8px 0 0 0;
    }

    .cta-box {
        text-align: center;
        padding: 36px 24px;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 40%, #ec4899 100%);
        border-radius: 20px;
        margin-top: 24px;
        box-shadow: 0 12px 40px rgba(99, 102, 241, 0.25);
    }

    .cta-box h3, .cta-box p {
        color: #ffffff !important;
        margin: 4px 0;
    }

    /* ========== Scrollbar ========== */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #f1f5f9;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #6366f1, #a855f7);
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #4f46e5, #9333ea);
    }

    /* ========== Selection ========== */
    ::selection {
        background: rgba(99, 102, 241, 0.2);
        color: var(--text);
    }

    /* ========== Checkboxes and Radio Buttons (Light Mode) ========== */
    input[type="checkbox"],
    input[type="radio"],
    .checkbox,
    .radio,
    .checkbox-group,
    .radio-group {
        background: white !important;
        border-color: var(--border) !important;
        accent-color: #6366f1 !important;
    }

    input[type="checkbox"]:checked,
    input[type="radio"]:checked {
        background: #6366f1 !important;
        border-color: #6366f1 !important;
    }

    .checkbox label,
    .radio label,
    .checkbox-group label,
    .radio-group label {
        color: var(--text) !important;
        background: transparent !important;
    }

    /* ========== Lists (Light Mode) ========== */
    ul, ol, li {
        color: var(--text) !important;
        background: transparent !important;
    }

    ul li::marker, ol li::marker {
        color: var(--primary) !important;
    }

    /* ========== All Form Elements (Light Mode) ========== */
    fieldset, legend {
        background: var(--surface) !important;
        color: var(--text) !important;
        border-color: var(--border) !important;
    }

    /* ========== Ensure All Containers are Light ========== */
    .container,
    .panel,
    .box,
    .card,
    .section,
    .wrapper,
    .gr-box,
    .gr-panel,
    .gr-form,
    .gr-group {
        background: var(--surface) !important;
        background-color: var(--surface) !important;
        color: var(--text) !important;
    }

    /* ========== Additional Gradio Components ========== */
    .gallery,
    .slider,
    .dropdown,
    .file-upload,
    .audio,
    .video {
        background: var(--surface) !important;
        color: var(--text) !important;
    }

    /* ========== GLOBAL DARK MODE OVERRIDE ========== */
    /* Force everything into light mode regardless of Gradio's dark mode detection */
    .dark,
    .dark *,
    .dark .gradio-container,
    .dark .gradio-container *,
    .dark .block,
    .dark .block *,
    .dark .form,
    .dark .form *,
    .dark .tabitem,
    .dark .tabitem *,
    .dark .tabs,
    .dark .tabs *,
    .dark .markdown-body,
    .dark .markdown-body *,
    .dark .prose,
    .dark .prose *,
    .dark textarea,
    .dark input,
    .dark select,
    .dark .accordion,
    .dark .accordion *,
    .dark .checkbox,
    .dark .checkbox *,
    .dark .radio,
    .dark .radio *,
    .dark ul,
    .dark ol,
    .dark li,
    .dark .container,
    .dark .panel,
    .dark .wrapper {
        background: var(--surface) !important;
        background-color: var(--surface) !important;
        color: var(--text) !important;
    }

    .dark .gradio-container,
    .dark .gradio-container * {
        background: var(--bg) !important;
        background-color: var(--bg) !important;
    }

    .dark label,
    .dark span,
    .dark p,
    .dark h1, .dark h2, .dark h3, .dark h4, .dark h5, .dark h6,
    .dark div,
    .dark a,
    .dark td,
    .dark th,
    .dark li,
    .dark strong,
    .dark em {
        color: var(--text) !important;
    }

    .dark .tab-nav button.selected,
    .dark .tab-nav button.selected * {
        color: white !important;
    }

    .dark button.primary,
    .dark button.primary *,
    .dark .primary-btn,
    .dark .primary-btn * {
        color: white !important;
    }

    .dark .hero-header *,
    .dark .cta-box * {
        color: white !important;
    }

    /* ========== Force Light Mode on All Possible Dark Elements ========== */
    [data-theme="dark"],
    [data-mode="dark"],
    [class*="dark"],
    [class*="Dark"] {
        background: var(--surface) !important;
        background-color: var(--surface) !important;
        color: var(--text) !important;
    }

    /* Override Gradio's default dark mode styles */
    body.dark,
    html.dark,
    #root.dark {
        background: var(--bg) !important;
        color: var(--text) !important;
    }

    /* ========== Responsive ========== */
    @media (max-width: 768px) {
        .hero-title { font-size: 1.8em; }
        .feature-cards { grid-template-columns: 1fr 1fr; }
        .hero-header { padding: 28px 20px; }
    }
    """
    
    # Create vibrant light mode theme
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.fuchsia,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Poppins"), "sans-serif"],
        radius_size="lg",
        text_size="md",
    ).set(
        # Main backgrounds - bright light
        body_background_fill="#f0f2ff",
        body_background_fill_dark="#f0f2ff",

        # Block/Panel backgrounds
        block_background_fill="white",
        block_background_fill_dark="white",

        # Input fields
        input_background_fill="#fafbff",
        input_background_fill_dark="#fafbff",
        input_background_fill_focus="white",
        input_border_color="*neutral_300",
        input_border_color_dark="*neutral_300",
        input_border_color_focus="*primary_500",
        input_border_width="2px",

        # Buttons
        button_primary_background_fill="*primary_500",
        button_primary_background_fill_dark="*primary_500",
        button_primary_background_fill_hover="*primary_600",
        button_primary_text_color="white",
        button_secondary_background_fill="white",
        button_secondary_background_fill_dark="white",
        button_secondary_border_color="*neutral_300",

        # Text colors - dark for readability
        body_text_color="#1e293b",
        body_text_color_dark="#1e293b",

        # Borders
        block_border_color="#e2e8f0",
        block_border_color_dark="#e2e8f0",
        block_border_width="1px",

        # Shadows & radius
        shadow_drop="0 2px 12px rgba(0,0,0,0.04)",
        shadow_drop_lg="0 8px 30px rgba(0,0,0,0.08)",
        block_radius="16px",
    )
    
    # JavaScript to force light mode aggressively
    force_light_js = """
    function() {
        // Function to force light mode on an element
        function forceLightMode(element) {
            element.classList.remove('dark');
            element.classList.add('light');
            element.setAttribute('data-theme', 'light');
            element.setAttribute('data-mode', 'light');
        }
        
        // Force light mode on root elements immediately
        forceLightMode(document.body);
        forceLightMode(document.documentElement);
        document.documentElement.style.colorScheme = 'light';
        
        // Force light mode on all existing elements
        setTimeout(function() {
            const allElements = document.querySelectorAll('*');
            allElements.forEach(function(el) {
                if (el.classList.contains('dark')) {
                    el.classList.remove('dark');
                    el.classList.add('light');
                }
            });
        }, 100);
        
        // Override Gradio's dark mode detection with MutationObserver
        const observer = new MutationObserver(function(mutations) {
            mutations.forEach(function(mutation) {
                if (mutation.target.classList) {
                    if (mutation.target.classList.contains('dark')) {
                        mutation.target.classList.remove('dark');
                        mutation.target.classList.add('light');
                    }
                }
            });
        });
        
        // Observe body and html for changes
        observer.observe(document.body, { 
            attributes: true, 
            attributeFilter: ['class', 'data-theme', 'data-mode'],
            subtree: true 
        });
        observer.observe(document.documentElement, { 
            attributes: true, 
            attributeFilter: ['class', 'data-theme', 'data-mode'] 
        });
        
        // Periodic check to ensure light mode stays enforced
        setInterval(function() {
            if (document.body.classList.contains('dark')) {
                forceLightMode(document.body);
            }
            if (document.documentElement.classList.contains('dark')) {
                forceLightMode(document.documentElement);
            }
        }, 500);
        
        // Override any dark mode media query
        try {
            const style = document.createElement('style');
            style.textContent = `
                * { color-scheme: light !important; }
                @media (prefers-color-scheme: dark) {
                    * { color-scheme: light !important; }
                }
            `;
            document.head.appendChild(style);
        } catch(e) {}
    }
    """

    with gr.Blocks(title="Quantum Computing Educator") as app:
        
        # Hero Header
        gr.HTML("""
        <div class="hero-header">
            <h1 class="hero-title">⚛️ Quantum Computing Educator</h1>
            <p class="hero-subtitle">
                <span class="status-dot"></span>
                AI-Powered Mentor &bull; Interactive Learning &bull; Real Quantum Simulation
            </p>
            <div class="hero-badge">🚀 Powered by Qiskit, Transformers & FAISS</div>
        </div>
        """)
        
        # Feature Cards Row
        gr.HTML("""
        <div class="feature-cards">
            <div class="feature-card fc-purple">
                <span class="feature-icon">💬</span>
                <h4>Ask Questions</h4>
                <p>Get AI explanations at your level</p>
            </div>
            <div class="feature-card fc-pink">
                <span class="feature-icon">⚛️</span>
                <h4>Simulate Circuits</h4>
                <p>Run real quantum operations</p>
            </div>
            <div class="feature-card fc-cyan">
                <span class="feature-icon">📚</span>
                <h4>Learning Paths</h4>
                <p>Personalized 6-week roadmaps</p>
            </div>
            <div class="feature-card fc-amber">
                <span class="feature-icon">🔍</span>
                <h4>Smart Search</h4>
                <p>Semantic concept discovery</p>
            </div>
            <div class="feature-card fc-green">
                <span class="feature-icon">📄</span>
                <h4>Paper Summary</h4>
                <p>Simplify research papers</p>
            </div>
            <div class="feature-card fc-rose">
                <span class="feature-icon">📊</span>
                <h4>Track Progress</h4>
                <p>Monitor your journey</p>
            </div>
        </div>
        """)
        
        with gr.Tabs():
            # Tab 1: Ask Questions
            with gr.Tab("💬 Ask Questions"):
                gr.HTML("""
                <div class="info-card">
                    <strong>💡 Tip:</strong> Ask questions at different levels — <em>beginner, intermediate, or advanced</em> — to get explanations perfectly tailored to your knowledge!
                </div>
                """)
                
                with gr.Row():
                    with gr.Column(scale=2):
                        question_input = gr.Textbox(
                            label="🤔 Your Question",
                            placeholder="e.g., Explain superposition in simple terms",
                            lines=4,
                            max_lines=6
                        )
                        with gr.Row():
                            level_input = gr.Dropdown(
                                choices=["beginner", "intermediate", "advanced"],
                                value="beginner",
                                label="📚 Your Knowledge Level",
                                info="Choose your current understanding level"
                            )
                            user_id_input = gr.Textbox(
                                label="👤 User ID",
                                value="default",
                                placeholder="Your user ID",
                                info="Track your learning progress"
                            )
                        with gr.Row():
                            ask_btn = gr.Button("🚀 Get Answer", variant="primary", size="lg")
                            clear_btn = gr.Button("🔄 Clear", variant="secondary")
                    
                    with gr.Column(scale=3):
                        answer_output = gr.Markdown(
                            label="✨ AI Explanation",
                            value="*Your answer will appear here...*"
                        )
                        with gr.Accordion("🔍 Show Context Used", open=False):
                            history_output = gr.Textbox(
                                label="Relevant Knowledge Base Context",
                                lines=5,
                                interactive=False
                            )
                
                # Example questions
                gr.HTML('<div class="section-title" style="margin-top: 20px;">📝 Try These Example Questions</div>')
                gr.Examples(
                    examples=[
                        ["Explain superposition like I'm a beginner", "beginner"],
                        ["How does quantum entanglement work?", "beginner"],
                        ["What are quantum gates?", "intermediate"],
                        ["Explain Grover's algorithm", "advanced"],
                        ["How do quantum circuits work?", "intermediate"],
                        ["What is the Bloch sphere?", "intermediate"],
                        ["Explain quantum decoherence", "advanced"],
                    ],
                    inputs=[question_input, level_input],
                    label=None
                )
                
                # Update function to show context
                def ask_with_context(question, level, user_id):
                    if not question.strip():
                        return "⚠️ Please enter a question!", ""
                    try:
                        result = engine.ask_quantum(question, user_id, level)
                        return result['answer'], result.get('context_used', '')
                    except Exception as e:
                        return f"❌ Error: {str(e)}", ""
                
                ask_btn.click(
                    fn=ask_with_context,
                    inputs=[question_input, level_input, user_id_input],
                    outputs=[answer_output, history_output]
                )
                
                clear_btn.click(
                    fn=lambda: ("", "*Your answer will appear here...*", ""),
                    outputs=[question_input, answer_output, history_output]
                )
            
            # Tab 2: Learning Path
            with gr.Tab("📚 Learning Path"):
                gr.HTML("""
                <div class="info-card info-card-green">
                    <strong>🎯 Create Your Journey:</strong> Get a personalized 6-week roadmap tailored to your level and goals!
                </div>
                """)
                
                with gr.Row():
                    with gr.Column():
                        path_level = gr.Dropdown(
                            choices=["beginner", "intermediate", "advanced"],
                            value="beginner",
                            label="📊 Current Knowledge Level",
                            info="Where are you starting from?"
                        )
                        path_goal = gr.Dropdown(
                            choices=["general", "algorithms", "hardware", "theory"],
                            value="general",
                            label="🎯 Learning Goal",
                            info="What do you want to focus on?"
                        )
                        path_user_id = gr.Textbox(
                            label="👤 User ID",
                            value="default",
                            info="Save your learning path"
                        )
                        generate_path_btn = gr.Button("🗺️ Generate My Learning Path", variant="primary", size="lg")
                    
                    with gr.Column(scale=2):
                        path_output = gr.Markdown(
                            label="🎓 Your Personalized Learning Journey",
                            value="*Click 'Generate My Learning Path' to create your roadmap...*"
                        )
                
                generate_path_btn.click(
                    fn=generate_path,
                    inputs=[path_level, path_goal, path_user_id],
                    outputs=path_output
                )
            
            # Tab 3: Circuit Simulator
            with gr.Tab("⚛️ Circuit Simulator"):
                gr.HTML("""
                <div class="info-card info-card-rose">
                    <strong>⚡ Real Quantum Simulation:</strong> Run actual quantum circuits using Qiskit and see live visualization of results!
                </div>
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">🎛️ Circuit Configuration</div>')
                        circuit_dropdown = gr.Dropdown(
                            choices=engine.get_available_circuits(),
                            label="⚛️ Select Quantum Circuit",
                            value="Bell State",
                            info="Choose from pre-built quantum circuits"
                        )
                        shots_slider = gr.Slider(
                            minimum=100,
                            maximum=10000,
                            value=1024,
                            step=100,
                            label="🎲 Number of Measurement Shots",
                            info="More shots = more accurate probability distribution"
                        )
                        simulate_btn = gr.Button("▶️ Run Quantum Simulation", variant="primary", size="lg")
                        
                        gr.HTML("""
                        <div class="circuit-list">
                            <h4>📖 Available Circuits</h4>
                            <ul style="margin: 8px 0; padding-left: 18px; list-style: none;">
                                <li>🔵 <strong>Bell State</strong> — Entanglement demo</li>
                                <li>🟣 <strong>GHZ State</strong> — Multi-qubit entanglement</li>
                                <li>🟠 <strong>Grover</strong> — Quantum search algorithm</li>
                                <li>🔴 <strong>QFT</strong> — Quantum Fourier Transform</li>
                                <li>🟢 <strong>Teleportation</strong> — Quantum state transfer</li>
                            </ul>
                        </div>
                        """)
                    
                    with gr.Column(scale=2):
                        circuit_info = gr.Markdown(
                            label="📊 Circuit Information",
                            value="*Select a circuit and click 'Run Quantum Simulation' to see results...*"
                        )
                
                gr.HTML('<div class="section-title" style="margin-top: 20px;">📈 Visualization Results</div>')
                with gr.Row():
                    with gr.Column():
                        circuit_diagram = gr.Image(label="🔷 Quantum Circuit Diagram", type="pil")
                    with gr.Column():
                        results_histogram = gr.Image(label="📊 Measurement Results Histogram", type="pil")
                
                simulate_btn.click(
                    fn=simulate_quantum_circuit,
                    inputs=[circuit_dropdown, shots_slider],
                    outputs=[circuit_info, circuit_diagram, results_histogram]
                )
            
            # Tab 4: Search
            with gr.Tab("🔍 Search Knowledge"):
                gr.HTML("""
                <div class="info-card">
                    <strong>🧠 Semantic Search:</strong> Find relevant quantum concepts using AI-powered semantic search across 15+ quantum topics!
                </div>
                """)
                
                with gr.Row():
                    with gr.Column():
                        search_query = gr.Textbox(
                            label="🔎 Search Query",
                            placeholder="e.g., quantum entanglement, Bell states, Grover's algorithm",
                            lines=3,
                            info="Ask in natural language"
                        )
                        search_top_k = gr.Slider(
                            minimum=1,
                            maximum=10,
                            value=3,
                            step=1,
                            label="📊 Number of Results",
                            info="How many relevant concepts to return"
                        )
                        search_btn = gr.Button("🚀 Search Knowledge Base", variant="primary", size="lg")
                    
                    with gr.Column(scale=2):
                        search_output = gr.Markdown(
                            label="📖 Search Results",
                            value="*Enter a search query to find relevant quantum concepts...*"
                        )
                
                # Example searches
                gr.Examples(
                    examples=[
                        ["quantum superposition"],
                        ["Bell states and entanglement"],
                        ["Grover's algorithm"],
                        ["quantum error correction"],
                    ],
                    inputs=[search_query]
                )
                
                search_btn.click(
                    fn=search_knowledge_base,
                    inputs=[search_query, search_top_k],
                    outputs=search_output
                )
            
            # Tab 5: Paper Summarizer
            with gr.Tab("📄 Paper Summarizer"):
                gr.HTML("""
                <div class="info-card info-card-amber">
                    <strong>📄 Research Paper Simplifier:</strong> Transform complex quantum computing research papers into easy-to-understand summaries with AI-powered explanation generation!
                </div>
                """)
                
                with gr.Row():
                    with gr.Column():
                        paper_title = gr.Textbox(
                            label="📑 Paper Title",
                            placeholder="e.g., Quantum Error Correction Using Surface Codes",
                            info="Enter the title of the research paper"
                        )
                        paper_abstract = gr.Textbox(
                            label="📝 Paper Text / Abstract",
                            placeholder="Paste the abstract or full text of the paper here...",
                            lines=10,
                            info="Paste abstract or any section you want simplified"
                        )
                        summarize_btn = gr.Button("🚀 Generate Summary", variant="primary", size="lg")
                    
                    with gr.Column():
                        gr.HTML("""
                        <div class="info-card info-card-green" style="margin-top: 0;">
                            <strong>💡 Tips:</strong> The AI will break down complex concepts, explain jargon, and provide beginner-friendly summaries.
                        </div>
                        """)
                        summary_output = gr.Markdown(
                            label="✨ Simplified Summary",
                            value="*Paste your paper text and click Generate Summary...*"
                        )
                
                # Example papers
                gr.Examples(
                    examples=[
                        ["Quantum Teleportation", "This paper discusses the quantum teleportation protocol using entangled Bell pairs and classical communication channels."],
                        ["Grover's Search Algorithm", "We present a quantum algorithm for searching an unstructured database with quadratic speedup over classical approaches."],
                    ],
                    inputs=[paper_title, paper_abstract]
                )
                
                summarize_btn.click(
                    fn=summarize_research_paper,
                    inputs=[paper_title, paper_abstract],
                    outputs=summary_output
                )
            
            # Tab 6: Learning History
            with gr.Tab("📖 Learning History"):
                gr.HTML("""
                <div class="info-card info-card-amber">
                    <strong>📊 Progress Tracking:</strong> Monitor your quantum learning journey! View all questions asked, concepts explored, and learning paths generated.
                </div>
                """)
                
                with gr.Row():
                    with gr.Column():
                        history_user_id = gr.Textbox(
                            label="👤 User ID",
                            value="default",
                            info="Your unique identifier (use 'default' or your own ID)"
                        )
                        history_limit = gr.Slider(
                            minimum=5,
                            maximum=50,
                            value=10,
                            step=5,
                            label="📈 Number of Entries",
                            info="How many recent activities to display"
                        )
                        history_btn = gr.Button("🚀 View Learning History", variant="primary", size="lg")
                    
                    with gr.Column(scale=2):
                        gr.HTML("""
                        <div class="info-card info-card-green" style="margin-top: 0;">
                            <strong>📌 Note:</strong> History includes questions asked, concepts searched, circuits simulated, and learning paths generated.
                        </div>
                        """)
                        history_display = gr.Markdown(
                            label="📚 Your Learning Journey",
                            value="*Click 'View Learning History' to see your progress...*"
                        )
                
                history_btn.click(
                    fn=get_user_history_display,
                    inputs=[history_user_id, history_limit],
                    outputs=history_display
                )
            
            # Tab 7: About
            with gr.Tab("ℹ️ About"):
                gr.HTML("""
                <div class="about-hero">
                    <h1>⚛️ Quantum Computing Educator</h1>
                    <p>AI-Powered Human-like Mentor for Quantum Computing</p>
                    <div style="margin-top: 12px;">
                        <span class="stat-chip">🤖 AI Explanations</span>
                        <span class="stat-chip">⚛️ Real Circuits</span>
                        <span class="stat-chip">🔍 Semantic Search</span>
                        <span class="stat-chip">📚 Learning Paths</span>
                    </div>
                </div>
                """)
                
                gr.Markdown("""
                ## 🌟 About This System
                
                This is an **AI-powered quantum computing education system** with human-like mentor behavior,
                built entirely with Python and cutting-edge libraries.
                
                ### ✨ Core Features
                
                | Feature | Description |
                |---------|-------------|
                | 🤖 **AI Explanations** | Human-like explanations at 3 levels (beginner/intermediate/advanced) |
                | 📚 **Learning Paths** | Personalized 6-week roadmaps tailored to your goals |
                | ⚛️ **Circuit Simulator** | Real quantum simulation using Qiskit with visualization |
                | 🔍 **Semantic Search** | AI-powered search across 15+ quantum computing concepts |
                | 📄 **Paper Summarizer** | Simplify complex research papers into easy summaries |
                | 📊 **Progress Tracking** | Monitor your learning journey and history |
                
                ### 🛠️ Technologies Used
                
                **Backend & AI:**
                - **FastAPI** - High-performance REST API backend
                - **Transformers** - AI explanation generation (BART)
                - **Sentence-Transformers** - Semantic embeddings for search
                - **FAISS** - Fast vector similarity search
                
                **Quantum Computing:**
                - **Qiskit** - IBM's quantum computing SDK
                - **Qiskit Aer** - High-performance quantum simulators
                
                **Data & Storage:**
                - **MongoDB + PyMongo** - Database (with in-memory fallback)
                - **Pandas & NumPy** - Data processing
                
                **Interface:**
                - **Gradio** - Beautiful interactive web interface
                - **Matplotlib** - Visualization
                
                ### 📖 How to Use
                
                1. **💬 Ask Questions** - Get instant AI-powered explanations for any quantum concept
                2. **📚 Generate Path** - Create your personalized 6-week learning journey
                3. **⚛️ Simulate Circuits** - Run and visualize real quantum circuits
                4. **🔍 Search** - Find specific concepts using semantic search
                5. **📄 Summarize Papers** - Understand complex research easily
                6. **📖 Track Progress** - Monitor your learning history
                
                ### 🎯 Example Usage
                
                **Beginner Questions:**
                - "What is a qubit?"
                - "Explain superposition in simple terms"
                - "How does quantum entanglement work?"
                
                **Intermediate Topics:**
                - "What are quantum gates?"
                - "Explain the Hadamard gate"
                - "How do quantum circuits work?"
                
                **Advanced Concepts:**
                - "Explain Grover's algorithm"
                - "How does quantum error correction work?"
                - "What is the quantum Fourier transform?"
                
                ### 🚀 System Status
                """)
                
                # Live system status
                def get_system_status():
                    try:
                        stats = engine.get_statistics()
                        return f"""
                        ✅ **System Status:** Operational  
                        ⚛️ **Quantum Concepts:** {stats['total_concepts']}  
                        🔍 **Knowledge Base Size:** {stats['knowledge_base_size']} items  
                        🎛️ **Available Circuits:** {stats['available_circuits']}  
                        🤖 **AI Models:** Loaded and Ready  
                        📊 **Database:** Connected  
                        """
                    except:
                        return "⚠️ **Status:** Initializing..."
                
                status_output = gr.Markdown(value=get_system_status())
                refresh_status = gr.Button("🔄 Refresh Status", variant="secondary")
                refresh_status.click(fn=get_system_status, outputs=status_output)
                
                gr.Markdown("""
                ### 📚 Learning Resources
                
                - [Qiskit Textbook](https://qiskit.org/textbook) - Comprehensive quantum computing textbook
                - [IBM Quantum Experience](https://quantum-computing.ibm.com/) - Run on real quantum hardware
                - [Nielsen & Chuang](https://www.amazon.com/Quantum-Computation-Information-10th-Anniversary/dp/1107002176) - The quantum computing bible
                - [Microsoft Quantum Docs](https://docs.microsoft.com/quantum/) - Q# and quantum programming
                
                ### 💻 API Access
                
                This system also provides a **REST API** running on port 8000:
                - **FastAPI Docs:** http://localhost:8000/docs
                - **ReDoc:** http://localhost:8000/redoc
                
                ---
                
                <div class="cta-box">
                    <h3 style="margin: 0; font-size: 1.4em;">🎓 Start Your Quantum Journey Today!</h3>
                    <p style="margin: 8px 0 0 0; font-size: 1.05em; opacity: 0.9;">
                        Built with ❤️ for quantum computing education
                    </p>
                </div>
                """)
        
        # Footer
        gr.HTML("""
        <div class="app-footer">
            <p style="font-weight: 600; font-size: 0.95em;">
                💡 <strong>Quick Tips:</strong>
                Start with <strong>beginner</strong> level &bull; Use <strong>Search</strong> to explore concepts &bull; 
                Try <strong>circuit examples</strong> &bull; Generate a <strong>learning path</strong>
            </p>
            <p style="font-size: 0.82em; margin-top: 10px; opacity: 0.7;">
                Quantum Computing Educator v1.0 &bull; Powered by Qiskit, Transformers & Gradio
            </p>
            <div class="footer-gradient-bar"></div>
        </div>
        """)
    
    return app, theme, custom_css, force_light_js


# Main entry point
if __name__ == "__main__":
    print("=" * 70)
    print("🎓 QUANTUM COMPUTING EDUCATOR - GRADIO INTERFACE")
    print("=" * 70)
    print("\n🚀 Initializing application...")
    
    app, theme, custom_css, force_light_js = create_interface()
    
    print("✅ Application ready!")
    print("\n📡 Starting Gradio server...")
    print("🌐 Interface will open in your browser automatically")
    print("\n" + "=" * 70 + "\n")
    
    app.launch(
        server_name="0.0.0.0",
        server_port=None,  # Auto-select available port
        share=False,
        show_error=True,
        inbrowser=True,  # Auto-open in browser
        theme=theme,
        css=custom_css,
        js=force_light_js
    )
