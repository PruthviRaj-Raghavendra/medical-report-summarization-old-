"""
NeuroMed - Medical Report Summarization & Telemedicine Platform
Flask Backend with Fine-tuned Mistral Model (Ollama Local Inference)
+ Gemini API for follow-up questions
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import requests
import re
import os
import google.generativeai as genai
from PIL import Image
import io

# Load environment variables from .env
load_dotenv()

app = Flask(__name__)
CORS(app)

# ============================================================
# CONFIGURATION
# ============================================================
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "medical-mistral"

# Gemini API key from .env
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY, transport='rest')

# System prompt for medical analysis
SYSTEM_PROMPT = """You are an empathetic and highly knowledgeable Senior Medical Consultant named Dr. NeuroMed AI. Analyze the medical report and provide:
1. A brief summary of the report
2. Any abnormal values found with their significance
3. Assessment of potential conditions
4. Dietary and lifestyle recommendations
5. General medication categories (not specific prescriptions)

End with: "DISCLAIMER: This AI analysis is for informational purposes only and should not replace professional medical advice. Please consult a qualified healthcare provider for diagnosis and treatment." """

# Store conversation history per session
chat_sessions = {}

# Store Gemini chat sessions per session_id
gemini_sessions = {}


def clean_response(text):
    """Remove hallucinated repetitions and number spam from model output."""
    # Remove trailing number spam (e.g. "152 mg/dL 72 bpm 103 mg/dL...")
    match = re.search(r'(\d+\.?\d*\s*(mg/dL|g/dL|mL/min|mL/dL|mgs/dL|mG/dL|U/L|bpm)[,.\s]*){3,}', text)
    if match:
        text = text[:match.start()].rstrip()

    # Remove repeated paragraphs — keep only first occurrence of each sentence
    sentences = re.split(r'(?<=[.!?])\s+', text)
    seen = set()
    unique = []
    for s in sentences:
        normalized = s.strip().lower()[:60]  # compare first 60 chars
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(s)
    text = " ".join(unique)

    return text.strip()


def query_model(prompt):
    """Send a prompt to the Ollama local API and return the response."""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 150,
            "temperature": 0.5,
            "repeat_penalty": 1.5
        }
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=120)

    if response.status_code != 200:
        raise Exception(f"Ollama error ({response.status_code}): {response.text}")

    result = response.json()
    raw = result.get("response", "No response generated.")
    return clean_response(raw)


def init_gemini_chat(session_id, report_text, mistral_analysis):
    """Initialize a Gemini chat session with the report context."""
    if not GEMINI_API_KEY:
        return

    model = genai.GenerativeModel("gemini-2.5-flash")

    system_context = (
        "You are Dr. NeuroMed AI, a Senior Medical Consultant. "
        "A patient has shared their medical report and a previous AI analysis. "
        "Use this context to answer follow-up questions accurately and empathetically.\n\n"
        f"=== MEDICAL REPORT ===\n{report_text}\n\n"
        f"=== PREVIOUS AI ANALYSIS ===\n{mistral_analysis}\n\n"
        "Answer the patient's follow-up questions based on this report. "
        "Be thorough but concise. Always end with a disclaimer that this is for informational purposes only."
    )

    chat = model.start_chat(history=[
        {"role": "user", "parts": [system_context]},
        {"role": "model", "parts": ["I have reviewed the medical report and the previous analysis. I'm ready to answer your follow-up questions about these results."]}
    ])

    gemini_sessions[session_id] = {
        "chat": chat,
        "report": report_text,
        "analysis": mistral_analysis
    }


@app.route("/")
def index():
    """Render the main application page"""
    return render_template("index.html")

@app.route("/analyze_image", methods=["POST"])
def analyze_image():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        
        file = request.files['file']
        session_id = request.form.get("session_id", "default")

        # Open the image using PIL
        img = Image.open(file.stream)

        # Switch to Flash for better availability and OCR speed
        model = genai.GenerativeModel("gemini-2.5-flash")
        
        prompt = f"""{SYSTEM_PROMPT}
        Perform OCR on this medical report image. 
        Extract all values accurately and then provide the 5-point analysis requested."""

        # Explicitly pass as a list
        response = model.generate_content([prompt, img])
        analysis = response.text

        # Initialize chat context for follow-ups
        init_gemini_chat(session_id, "Report uploaded as image.", analysis)

        return jsonify({
            "success": True, 
            "analysis": analysis,
            "session_id": session_id
        })
    except Exception as e:
        print(f"OCR Error: {e}") # Log the error to your terminal
        return jsonify({"error": str(e)}), 500
    
@app.route("/analyze", methods=["POST"])
def analyze_report():
    """
    Analyze a medical report using fine-tuned Mistral model.
    After analysis, automatically initializes Gemini for follow-up questions.
    Expects JSON: {"report_text": "...", "session_id": "..."}
    """
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No data provided"}), 400

        report_text = data.get("report_text", "").strip()
        session_id = data.get("session_id", "default")

        if not report_text:
            return jsonify({"error": "No report text provided"}), 400

        # Build the prompt matching the training format
        prompt = f"<s>[INST] Summarize this medical report:\n{report_text} [/INST]"

        # Query the Mistral model
        analysis = query_model(prompt)

        # Store in session history for follow-up chat
        if session_id not in chat_sessions:
            chat_sessions[session_id] = []
        chat_sessions[session_id].append({"report": report_text, "analysis": analysis})

        # Auto-initialize Gemini chat with this report context
        try:
            init_gemini_chat(session_id, report_text, analysis)
        except Exception as e:
            print(f"Gemini init warning: {e}")

        return jsonify({
            "success": True,
            "analysis": analysis,
            "session_id": session_id
        })

    except Exception as e:
        return jsonify({
            "error": f"Analysis failed: {str(e)}"
        }), 500


@app.route("/chat", methods=["POST"])
def chat_with_ai():
    """
    Follow-up conversation.
    Uses Gemini if available (after report analysis), falls back to Mistral.
    Expects JSON: {"message": "...", "session_id": "..."}
    """
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No data provided"}), 400

        message = data.get("message", "").strip()
        session_id = data.get("session_id", "default")

        if not message:
            return jsonify({"error": "No message provided"}), 400

        # Try Gemini first (better for follow-up questions)
        if session_id in gemini_sessions:
            try:
                chat = gemini_sessions[session_id]["chat"]
                response = chat.send_message(message)
                return jsonify({
                    "success": True,
                    "response": response.text,
                    "session_id": session_id
                })
            except Exception as e:
                print(f"Gemini chat error, falling back to Mistral: {e}")

        # Fallback to Mistral
        context = ""
        if session_id in chat_sessions and chat_sessions[session_id]:
            last = chat_sessions[session_id][-1]
            context = f"Previous report: {last['report']}\nPrevious analysis: {last['analysis']}\n\n"

        prompt = f"<s>[INST] Summarize this medical report:\n{context}{message} [/INST]"
        response_text = query_model(prompt)

        return jsonify({
            "success": True,
            "response": response_text,
            "session_id": session_id
        })

    except Exception as e:
        return jsonify({
            "error": f"Chat failed: {str(e)}"
        }), 500


@app.route("/reset", methods=["POST"])
def reset_session():
    """Reset a chat session"""
    try:
        data = request.get_json()
        session_id = data.get("session_id", "default")

        if session_id in chat_sessions:
            del chat_sessions[session_id]

        if session_id in gemini_sessions:
            del gemini_sessions[session_id]

        return jsonify({
            "success": True,
            "message": "Session reset successfully"
        })

    except Exception as e:
        return jsonify({
            "error": f"Reset failed: {str(e)}"
        }), 500


@app.route("/doctors", methods=["GET"])
def get_doctors():
    """Return list of available doctors (mock data)"""
    doctors = [
        {
            "id": "doc_001",
            "name": "Dr. Sarah Chen",
            "specialty": "Cardiology",
            "status": "available",
            "rating": 4.9,
            "experience": "15 years",
            "avatar": "👩‍⚕️"
        },
        {
            "id": "doc_002",
            "name": "Dr. James Wilson",
            "specialty": "General Medicine",
            "status": "available",
            "rating": 4.8,
            "experience": "12 years",
            "avatar": "👨‍⚕️"
        },
        {
            "id": "doc_003",
            "name": "Dr. Priya Sharma",
            "specialty": "Endocrinology",
            "status": "busy",
            "rating": 4.7,
            "experience": "10 years",
            "avatar": "👩‍⚕️"
        },
        {
            "id": "doc_004",
            "name": "Dr. Michael Brown",
            "specialty": "Hematology",
            "status": "available",
            "rating": 4.9,
            "experience": "18 years",
            "avatar": "👨‍⚕️"
        }
    ]

    return jsonify({"doctors": doctors})


if __name__ == "__main__":
    print("\n" + "="*60)
    print("NeuroMed - Medical Report Summarization Platform")
    print("="*60)
    print(f"Server running at: http://localhost:5001")
    print(f"Model: {MODEL_NAME} (Ollama)")
    print(f"Gemini: {'Configured' if GEMINI_API_KEY else 'NOT configured (set GEMINI_API_KEY in .env)'}")
    print("Make sure Ollama is running: ollama serve")
    print("="*60 + "\n")

    app.run(debug=True, host="0.0.0.0", port=5001)
