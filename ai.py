import streamlit as st
import cv2
import numpy as np
import sounddevice as sd
from datetime import datetime
import os
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
import time
from io import BytesIO
from collections import deque
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft
import warnings
warnings.filterwarnings("ignore")
import json
import base64
import requests

# ============================================================================
# GOOGLE GEMINI API INTEGRATION
# ============================================================================
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="ProctorAI Elite — AI Cheating Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items=None
)

# ============================================================================
# 22 INDIAN LANGUAGES
# ============================================================================
INDIAN_LANGUAGES = {
    "English": "en", "हिन्दी (Hindi)": "hi", "বাংলা (Bengali)": "bn", "తెలుగు (Telugu)": "te",
    "मराठी (Marathi)": "mr", "தமிழ் (Tamil)": "ta", "اردو (Urdu)": "ur", "ગુજરાતી (Gujarati)": "gu",
    "ಕನ್ನಡ (Kannada)": "kn", "മലയാളം (Malayalam)": "ml", "ଓଡ଼ିଆ (Odia)": "or", "ਪੰਜਾਬੀ (Punjabi)": "pa",
    "অসমীয়া (Assamese)": "as", "मैथिली (Maithili)": "mai", "संस्कृतम् (Sanskrit)": "sa", "संताली (Santali)": "sat",
    "कश्मीरी (Kashmiri)": "ks", "नेपाली (Nepali)": "ne", "सिन्धी (Sindhi)": "sd", "कोंकणी (Konkani)": "kok",
    "डोगरी (Dogri)": "doi", "মণিপুরী (Manipuri)": "mni", "बड़ो (Bodo)": "brx"
}

# UI TRANSLATIONS
TRANSLATIONS = {
    "en": {
        "title": "🛡️ PROCTOR AI ELITE", "subtitle": "AI-Powered Exam Security System",
        "username": "Username", "password": "Password", "login": "🔐 LOGIN", "logout": "🚪 LOGOUT",
        "live_webcam": "📹 LIVE WEBCAM", "upload_video": "📁 UPLOAD VIDEO",
        "start_session": "▶️ START SESSION", "stop_session": "⏹️ STOP SESSION",
        "final_score": "Final Score", "total_events": "Total Events", "suspicious": "Suspicious", "duration": "Duration",
        "generate_pdf": "📄 GENERATE PDF REPORT", "download_pdf": "💾 DOWNLOAD REPORT",
        "exam_report": "EXAM REPORT", "score_timeline": "Score Timeline", "category_breakdown": "Category Breakdown",
        "event_log": "Event Log", "evidence_captures": "Evidence Captures", "session_complete": "SESSION COMPLETE",
        "back_home": "🏠 BACK TO HOME", "back": "← BACK", "select_mode": "SELECT MODE", "summary": "Summary",
        "breakdown": "Breakdown", "generate_report": "Generate Report", "report_ready": "✅ Report ready!",
        "invalid_credentials": "❌ Invalid credentials. Try: admin / 1234", "demo_credentials": "💡 Demo: admin / 1234",
        "welcome": "Welcome Back", "enter_credentials": "Enter your credentials to access the dashboard",
        "login_dashboard": "🚀 Login to Dashboard", "language": "🌍 Language", "report_language": "📄 Report Language",
        "system_info": "System Info", "score": "Score", "events": "Events", "status": "Status",
        "active": "🔴 ACTIVE", "idle": "🟢 IDLE", "live": "● LIVE", "no_data": "No Data",
        "no_session_data": "No session data available", "voice_too_fast": "⚠️ Speaking too fast",
        "voice_irregular": "⚠️ Irregular speech pattern", "voice_long_pause": "⚠️ Long pauses detected",
        "excessive_eye": "⚠️ Excessive eye movement", "multiple_faces": "Multiple faces detected",
        "background_motion": "Background movement detected", "no_face": "No face detected",
        "whispering": "Whispering detected", "talking": "Talking detected", "head_moved": "Head movement detected",
        "gaze_off": "Looking away detected", "audio_recording": "🎤 Audio Recording", "audio_report": "🎵 Audio Analysis Report",
        "recording_active": "Recording...", "recording_stopped": "Recording stopped", "audio_detected": "Speech detected",
        "select_report_lang": "Select report language:", "risk_low": "LOW RISK", "risk_medium": "MEDIUM RISK", "risk_high": "HIGH RISK",
        "events_label": "Events", "suspicious_label": "Suspicious", "score_label": "Score", "duration_label": "Duration",
        "gemini_api": "🤖 Gemini AI Settings", "api_key": "Enter Gemini API Key", "api_key_saved": "✅ API Key Saved",
        "ai_analysis": "🤖 AI Analysis", "ai_insights": "AI-Powered Insights", "generate_ai": "Generate AI Analysis",
        "ai_recommendations": "AI Recommendations", "analyzing": "AI is analyzing...",
        "ai_translate": "🌐 AI Translation", "ai_detect_lang": "🔍 AI Language Detection",
        "ai_assist": "🤖 AI Assistant", "ai_enabled": "AI Features Enabled",
        "ai_behavior_analysis": "AI Behavior Analysis", "ai_cheat_detection": "AI Cheating Detection"
    },
    "hi": {
        "title": "🛡️ प्रोक्टर एआई एलीट", "subtitle": "एआई-संचालित परीक्षा सुरक्षा प्रणाली",
        "username": "उपयोगकर्ता नाम", "password": "पासवर्ड", "login": "🔐 लॉगिन", "logout": "🚪 लॉग आउट",
        "live_webcam": "📹 लाइव वेबकैम", "upload_video": "📁 वीडियो अपलोड",
        "start_session": "▶️ सत्र शुरू करें", "stop_session": "⏹️ सत्र रोकें",
        "final_score": "अंतिम स्कोर", "total_events": "कुल घटनाएं", "suspicious": "संदेहजनक", "duration": "अवधि",
        "generate_pdf": "📄 पीडीएफ रिपोर्ट बनाएं", "download_pdf": "💾 रिपोर्ट डाउनलोड करें",
        "exam_report": "परीक्षा रिपोर्ट", "score_timeline": "स्कोर टाइमलाइन", "category_breakdown": "श्रेणी विवरण",
        "event_log": "घटना लॉग", "evidence_captures": "साक्ष्य कैप्चर", "session_complete": "सत्र पूर्ण",
        "back_home": "🏠 वापस होम", "back": "← वापस", "select_mode": "मोड चुनें", "summary": "सारांश",
        "breakdown": "विभाजन", "generate_report": "रिपोर्ट बनाएं", "report_ready": "✅ रिपोर्ट तैयार!",
        "invalid_credentials": "❌ अमान्य क्रेडेंशियल्स। प्रयास करें: admin / 1234", "demo_credentials": "💡 डेमो: admin / 1234",
        "welcome": "वापस स्वागत है", "enter_credentials": "डैशबोर्ड तक पहुंचने के लिए अपने क्रेडेंशियल्स दर्ज करें",
        "login_dashboard": "🚀 डैशबोर्ड में लॉगिन करें", "language": "🌍 भाषा", "report_language": "📄 रिपोर्ट भाषा",
        "system_info": "सिस्टम जानकारी", "score": "स्कोर", "events": "घटनाएं", "status": "स्थिति",
        "active": "🔴 सक्रिय", "idle": "🟢 निष्क्रिय", "live": "● लाइव", "no_data": "कोई डेटा नहीं",
        "no_session_data": "कोई सत्र डेटा उपलब्ध नहीं", "voice_too_fast": "⚠️ बहुत तेज़ बोल रहे हैं",
        "voice_irregular": "⚠️ अनियमित बोलने का पैटर्न", "voice_long_pause": "⚠️ लंबे विराम का पता चला",
        "excessive_eye": "⚠️ अत्यधिक आंखों की गति", "multiple_faces": "एकाधिक चेहरे का पता चला",
        "background_motion": "पृष्ठभूमि गति का पता चला", "no_face": "कोई चेहरा नहीं मिला",
        "whispering": "फुसफुसाने का पता चला", "talking": "बात करने का पता चला", "head_moved": "सिर हिलने का पता चला",
        "gaze_off": "दूर देखने का पता चला", "audio_recording": "🎤 ऑडियो रिकॉर्डिंग", "audio_report": "🎵 ऑडियो विश्लेषण रिपोर्ट",
        "recording_active": "रिकॉर्डिंग...", "recording_stopped": "रिकॉर्डिंग बंद", "audio_detected": "भाषण का पता चला",
        "select_report_lang": "रिपोर्ट भाषा चुनें:", "risk_low": "कम जोखिम", "risk_medium": "मध्यम जोखिम", "risk_high": "उच्च जोखिम",
        "events_label": "घटनाएं", "suspicious_label": "संदेहजनक", "score_label": "स्कोर", "duration_label": "अवधि",
        "gemini_api": "🤖 जेमिनी एआई सेटिंग्स", "api_key": "जेमिनी एपीआई कुंजी दर्ज करें", "api_key_saved": "✅ एपीआई कुंजी सहेजी गई",
        "ai_analysis": "🤖 एआई विश्लेषण", "ai_insights": "एआई-संचालित अंतर्दृष्टि", "generate_ai": "एआई विश्लेषण जनरेट करें",
        "ai_recommendations": "एआई सिफारिशें", "analyzing": "एआई विश्लेषण कर रहा है...",
        "ai_translate": "🌐 एआई अनुवाद", "ai_detect_lang": "🔍 एआई भाषा पहचान",
        "ai_assist": "🤖 एआई सहायक", "ai_enabled": "एआई सुविधाएं सक्षम",
        "ai_behavior_analysis": "एआई व्यवहार विश्लेषण", "ai_cheat_detection": "एआई चीटिंग पहचान"
    }
}

# PDF TRANSLATIONS
PDF_TRANSLATIONS = {
    "en": {"report_title": "ProctorAI Elite — Exam Integrity Report", "report_language": "Report Language",
           "generated": "Generated", "mode": "Mode", "duration": "Duration", "final_score": "Final Score",
           "total_events": "Total Events", "suspicious_events": "Suspicious Events", "risk_level": "Risk Level",
           "low_risk": "LOW RISK", "medium_risk": "MEDIUM RISK", "high_risk": "HIGH RISK",
           "violation_log": "Violation Log", "event": "Event", "time": "Time", "reason": "Reason",
           "score": "Score", "category": "Category", "audio_report": "Audio Analysis Report",
           "total_speech_time": "Total Speech Time", "speech_segments": "Speech Segments",
           "average_volume": "Average Volume", "score_breakdown": "Score Breakdown by Category",
           "footer": "ProctorAI Elite — Automated Integrity Report", "ai_analysis": "AI Analysis & Recommendations"},
    "hi": {"report_title": "प्रोक्टर एआई एलीट — परीक्षा अखंडता रिपोर्ट", "report_language": "रिपोर्ट भाषा",
           "generated": "उत्पन्न", "mode": "मोड", "duration": "अवधि", "final_score": "अंतिम स्कोर",
           "total_events": "कुल घटनाएं", "suspicious_events": "संदेहजनक घटनाएं", "risk_level": "जोखिम स्तर",
           "low_risk": "कम जोखिम", "medium_risk": "मध्यम जोखिम", "high_risk": "उच्च जोखिम",
           "violation_log": "उल्लंघन लॉग", "event": "घटना", "time": "समय", "reason": "कारण",
           "score": "स्कोर", "category": "श्रेणी", "audio_report": "ऑडियो विश्लेषण रिपोर्ट",
           "total_speech_time": "कुल बोलने का समय", "speech_segments": "भाषण खंड",
           "average_volume": "औसत वॉल्यूम", "score_breakdown": "श्रेणी द्वारा स्कोर विभाजन",
           "footer": "प्रोक्टर एआई एलीट — स्वचालित अखंडता रिपोर्ट", "ai_analysis": "एआई विश्लेषण और सिफारिशें"}
}

def get_translation(lang_code, key):
    if lang_code in TRANSLATIONS and key in TRANSLATIONS[lang_code]:
        return TRANSLATIONS[lang_code][key]
    elif key in TRANSLATIONS.get("en", {}):
        return TRANSLATIONS["en"][key]
    return key

def get_pdf_translation(lang_code, key):
    if lang_code in PDF_TRANSLATIONS and key in PDF_TRANSLATIONS[lang_code]:
        return PDF_TRANSLATIONS[lang_code][key]
    elif key in PDF_TRANSLATIONS.get("en", {}):
        return PDF_TRANSLATIONS["en"][key]
    return key

# ============================================================================
# GEMINI AI CLASS - COMPREHENSIVE INTEGRATION
# ============================================================================
class GeminiAIAnalyzer:
    def __init__(self, api_key=None):
        self.api_key = api_key
        self.model = None
        self.translation_model = None
        if api_key and GEMINI_AVAILABLE:
            try:
                genai.configure(api_key=api_key)
                self.model = genai.GenerativeModel('gemini-pro')
                self.translation_model = genai.GenerativeModel('gemini-pro')
            except Exception as e:
                st.error(f"Gemini API Error: {e}")
    
    # ========== AI FOR DETECTION ASSISTANCE ==========
    def analyze_behavior(self, session_data):
        """AI-powered behavior analysis for cheating detection"""
        if not self.model:
            return {"error": "Gemini API not configured", "ai_assisted": False}
        
        try:
            prompt = f"""Analyze this exam proctoring session for cheating behavior:

SESSION DATA:
- Final Score: {session_data.get('score', 0)}/100
- Total Events: {session_data.get('total_events', 0)}
- Suspicious Events: {session_data.get('suspicious_events', 0)}
- Duration: {session_data.get('duration', 0)} seconds
- Risk Level: {session_data.get('risk_level', 'Unknown')}

VIOLATION BREAKDOWN:
{json.dumps(session_data.get('breakdown', {}), indent=2)}

EVENT LOG (Sample):
{json.dumps(session_data.get('events', [])[:5], indent=2)}

Provide:
1. Cheating probability (0-100%)
2. Behavior patterns identified
3. Confidence level in detection
4. Specific recommendations

Respond in JSON format with keys: probability, patterns, confidence, recommendations"""

            response = self.model.generate_content(prompt)
            return {"success": True, "analysis": response.text, "ai_assisted": True}
        except Exception as e:
            return {"error": str(e), "ai_assisted": False}
    
    def detect_cheating_pattern(self, violation_type, count, duration):
        """AI detection of specific cheating patterns"""
        if not self.model:
            return {"ai_assisted": False}
        
        try:
            prompt = f"""Student had {count} instances of '{violation_type}' over {duration} seconds.

Determine:
1. Is this likely cheating? (Yes/No with confidence %)
2. What type of cheating behavior does this suggest?
3. Severity level (Low/Medium/High)
4. Recommended action

Keep response concise (max 150 words)."""

            response = self.model.generate_content(prompt)
            return {"success": True, "detection": response.text, "ai_assisted": True}
        except Exception as e:
            return {"error": str(e), "ai_assisted": False}
    
    # ========== AI FOR TRANSLATION ==========
    def translate_text(self, text, target_language):
        """AI-powered text translation"""
        if not self.translation_model:
            return text
        
        try:
            prompt = f"""Translate the following text to {target_language}.
            Maintain professional tone and formatting.
            Only translate the content, not technical terms like scores or timestamps.
            Return only the translation, no additional text.

            Text to translate:
            {text}"""

            response = self.translation_model.generate_content(prompt)
            return response.text
        except Exception as e:
            return text
    
    def translate_ui(self, lang_code):
        """Translate entire UI to target language using AI"""
        if not self.translation_model:
            return TRANSLATIONS.get(lang_code, TRANSLATIONS["en"])
        
        # For now, use pre-defined translations, AI can enhance later
        return TRANSLATIONS.get(lang_code, TRANSLATIONS["en"])
    
    # ========== AI FOR LANGUAGE DETECTION ==========
    def detect_language(self, text):
        """AI-powered language detection"""
        if not self.model:
            return {"language": "unknown", "confidence": 0}
        
        try:
            prompt = f"""Detect the language of this text.
            Return only the language code (en, hi, bn, te, mr, ta, ur, gu, kn, ml, or, pa, as, mai, sa, sat, ks, ne, sd, kok, doi, mni, brx).
            Also return confidence percentage.

            Text: {text[:500]}

            Respond in format: language_code|confidence"""

            response = self.model.generate_content(prompt)
            result = response.text.strip().split('|')
            if len(result) >= 2:
                return {"language": result[0], "confidence": float(result[1].replace('%', ''))}
            return {"language": "unknown", "confidence": 0}
        except Exception as e:
            return {"language": "unknown", "confidence": 0}
    
    # ========== AI FOR REPORT GENERATION ==========
    def generate_report_summary(self, session_data, lang_code="en"):
        """AI-generated report summary"""
        if not self.model:
            return ""
        
        try:
            prompt = f"""Generate a professional exam integrity report summary in {lang_code}:

SESSION DATA:
- Score: {session_data.get('score', 0)}/100
- Events: {session_data.get('total_events', 0)}
- Risk: {session_data.get('risk_level', 'Unknown')}
- Duration: {session_data.get('duration', 0)}s

Write a 3-4 sentence professional summary suitable for an official report.
Focus on facts and objective assessment."""

            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return ""
    
    # ========== AI FOR RECOMMENDATIONS ==========
    def generate_recommendations(self, violation_type, count):
        """Generate specific recommendations for violation types"""
        if not self.model:
            return {"error": "Gemini API not configured"}
        
        try:
            prompt = f"""The student had {count} instances of '{violation_type}' during the exam.

Provide specific, actionable recommendations for:
1. What this behavior might indicate
2. How to address this in future exams
3. Preventive measures
4. Whether this requires further investigation

Keep recommendations concise and practical (max 200 words)."""

            response = self.model.generate_content(prompt)
            return {"success": True, "recommendations": response.text}
        except Exception as e:
            return {"error": str(e)}
    
    # ========== AI FOR REAL-TIME ASSISTANCE ==========
    def real_time_analysis(self, frame_data, violation_history):
        """Real-time AI analysis during monitoring"""
        if not self.model:
            return {"ai_assisted": False}
        
        try:
            prompt = f"""Real-time proctoring analysis:

Current violations: {len(violation_history)}
Recent violations: {json.dumps(violation_history[-3:], indent=2)}

Provide:
1. Immediate concern level (Low/Medium/High)
2. Should session be flagged? (Yes/No)
3. One-sentence assessment

Respond in JSON format."""

            response = self.model.generate_content(prompt)
            return {"success": True, "analysis": response.text, "ai_assisted": True}
        except Exception as e:
            return {"error": str(e), "ai_assisted": False}

# ============================================================================
# PROFESSIONAL CSS
# ============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --primary-dark: #1E3A5F;
    --primary-blue: #2C5282;
    --accent-gold: #B7950B;
    --accent-red: #9B2C2C;
    --bg-primary: #1A202C;
    --bg-secondary: #2D3748;
    --bg-card: #2D3748;
    --text-primary: #F7FAFC;
    --text-secondary: #CBD5E0;
    --text-tertiary: #A0AEC0;
    --border-subtle: #4A5568;
    --success-green: #38A169;
    --warning-amber: #D69E2E;
    --danger-red: #E53E3E;
    --shadow-md: 0 4px 6px rgba(0, 0, 0, 0.3);
    --shadow-lg: 0 10px 15px rgba(0, 0, 0, 0.4);
}

* { font-family: 'Inter', sans-serif; box-sizing: border-box; margin: 0; padding: 0; }

.stApp {
    background: var(--bg-primary);
    min-height: 100vh;
}

#MainMenu, footer, header {visibility: hidden;}

@keyframes fadeIn { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }

.elite-header {
    background: linear-gradient(135deg, var(--primary-dark) 0%, var(--primary-blue) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 35px;
    margin-bottom: 24px;
    box-shadow: var(--shadow-lg);
    text-align: center;
    animation: fadeIn 0.6s ease-out;
}

.header-title {
    font-size: 38px;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 8px;
}

.header-subtitle {
    font-size: 14px;
    color: var(--accent-gold);
    text-transform: uppercase;
    letter-spacing: 0.15em;
    font-weight: 600;
}

.glass-panel, .metric-box, .login-card, .dashboard-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 28px;
    margin: 16px 0;
    box-shadow: var(--shadow-md);
    transition: all 0.3s ease;
    animation: fadeIn 0.6s ease-out;
}

.glass-panel:hover, .metric-box:hover, .dashboard-card:hover {
    border-color: var(--accent-gold);
    box-shadow: var(--shadow-lg);
    transform: translateY(-2px);
}

.login-card {
    max-width: 460px;
    margin: 60px auto;
}

.login-title {
    font-size: 28px;
    font-weight: 700;
    color: var(--text-primary);
    text-align: center;
    margin-bottom: 8px;
}

.login-subtitle {
    text-align: center;
    color: var(--text-tertiary);
    margin-bottom: 32px;
    font-size: 14px;
}

.stTextInput > div > div > input {
    background: var(--bg-primary);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 14px 18px;
    color: var(--text-primary);
    font-size: 15px;
    transition: all 0.3s ease;
}

.stTextInput > div > div > input:focus {
    border-color: var(--primary-blue);
    box-shadow: 0 0 0 3px rgba(44, 82, 130, 0.3);
    outline: none;
}

.stButton > button {
    background: linear-gradient(135deg, var(--primary-blue) 0%, var(--primary-dark) 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 14px 32px;
    font-size: 14px;
    font-weight: 600;
    transition: all 0.3s ease;
    box-shadow: var(--shadow-md);
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-lg);
}

.metric-box {
    text-align: center;
    background: linear-gradient(135deg, rgba(44, 82, 130, 0.3) 0%, rgba(30, 58, 95, 0.3) 100%);
}

.metric-val {
    font-size: 40px;
    font-weight: 700;
    color: var(--accent-gold);
    line-height: 1;
    margin-bottom: 8px;
}

.metric-lbl {
    font-size: 12px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-tertiary);
    font-weight: 600;
}

.det-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 18px;
    background: var(--bg-primary);
    border-radius: 12px;
    margin: 8px 0;
    border-left: 4px solid;
    transition: all 0.3s ease;
    font-size: 13px;
}

.det-row:hover { transform: translateX(4px); }
.det-ok { border-left-color: var(--success-green); }
.det-warn { border-left-color: var(--warning-amber); }
.det-danger { border-left-color: var(--danger-red); }
.det-label { color: var(--text-secondary); font-weight: 600; }
.det-value {
    color: var(--text-primary);
    font-weight: 700;
    font-size: 12px;
    background: var(--bg-primary);
    padding: 4px 10px;
    border-radius: 6px;
}

.score-wrap {
    text-align: center;
    padding: 24px;
    background: var(--bg-primary);
    border-radius: 16px;
    border: 1px solid var(--border-subtle);
}

.score-num {
    font-size: 72px;
    font-weight: 800;
    color: var(--accent-gold);
    line-height: 1;
    margin-bottom: 8px;
}

.score-label {
    font-size: 11px;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--text-tertiary);
    font-weight: 600;
    margin-bottom: 16px;
}

.badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 8px 18px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border: 1px solid;
}

.badge-safe {
    background: rgba(56, 161, 105, 0.15);
    color: var(--success-green);
    border-color: rgba(56, 161, 105, 0.4);
}

.badge-warn {
    background: rgba(214, 158, 46, 0.15);
    color: var(--warning-amber);
    border-color: rgba(214, 158, 46, 0.4);
}

.badge-danger {
    background: rgba(229, 62, 62, 0.15);
    color: var(--danger-red);
    border-color: rgba(229, 62, 62, 0.4);
}

.sec-title {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent-gold);
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 12px;
    margin-bottom: 24px;
}

section[data-testid="stSidebar"] {
    background: var(--bg-secondary);
    border-right: 1px solid var(--border-subtle);
}

.ai-panel {
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.15) 0%, rgba(79, 70, 229, 0.15) 100%);
    border: 2px solid rgba(124, 58, 237, 0.4);
    border-radius: 16px;
    padding: 28px;
    margin: 16px 0;
}

.ai-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 16px;
    background: linear-gradient(135deg, #7C3AED 0%, #4F46E5 100%);
    color: white;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 16px;
}

.ai-feature-badge {
    display: inline-block;
    padding: 4px 12px;
    background: rgba(124, 58, 237, 0.2);
    color: #A78BFA;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 600;
    margin: 2px 4px;
}

::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb {
    background: var(--primary-blue);
    border-radius: 5px;
}

@media (max-width: 768px) {
    .header-title { font-size: 28px; }
    .score-num { font-size: 54px; }
    .metric-val { font-size: 32px; }
    .login-card { padding: 32px 24px; margin: 40px auto; }
}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE
# ============================================================================
_DEFAULTS = dict(
    logged_in=False, monitoring=False, cheating_score=0.0, event_logs=[], 
    last_capture_time=0, score_history=[], voice_history=[], audio_recording=[],
    live_events=deque(maxlen=10), captured_evidence=set(), video_mode=False, 
    session_start_time=None, language="English", report_language="en", 
    current_page="landing", video_analysis_complete=False, is_recording=False,
    gemini_api_key="", gemini_configured=False, ai_analysis=None,
    ai_translation_enabled=True, ai_detection_enabled=True, ai_language_detect=True
)
for k, v in _DEFAULTS.items():
    if k not in st.session_state: st.session_state[k] = v
os.makedirs("evidence", exist_ok=True)
os.makedirs("audio_recordings", exist_ok=True)

# ============================================================================
# AUDIO RECORDING CLASS
# ============================================================================
class AudioRecorder:
    def __init__(self):
        self.recordings = []
        self.is_recording = False
        self.sample_rate = 44100
        self.audio_data = []
        
    def start_recording(self):
        self.is_recording = True
        self.audio_data = []
        
    def record_chunk(self, duration=0.5):
        if self.is_recording:
            try:
                audio = sd.rec(int(duration * self.sample_rate), samplerate=self.sample_rate, channels=1, dtype='float64')
                sd.wait()
                rms = float(np.sqrt(np.mean(audio ** 2)))
                if rms > 0.01:
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    self.audio_data.append({"timestamp": timestamp, "rms": rms, "duration": duration})
                    self.recordings.append({"timestamp": timestamp, "rms": rms, "audio": audio.copy()})
                return rms
            except:
                return 0.0
        return 0.0
    
    def stop_recording(self):
        self.is_recording = False
        
    def get_audio_report(self):
        if not self.audio_data:
            return {"total_speech_time": 0, "speech_segments": 0, "avg_volume": 0}
        
        total_segments = len(self.audio_data)
        total_time = sum([seg['duration'] for seg in self.audio_data])
        avg_volume = np.mean([seg['rms'] for seg in self.audio_data]) if self.audio_data else 0
        
        return {
            "total_speech_time": total_time,
            "speech_segments": total_segments,
            "avg_volume": avg_volume,
            "segments": self.audio_data
        }
    
    def reset(self):
        self.recordings = []
        self.is_recording = False
        self.audio_data = []

if "audio_recorder" not in st.session_state:
    st.session_state.audio_recorder = AudioRecorder()

# ============================================================================
# DETECTION CLASSES (Same as before - keeping all detection logic)
# ============================================================================
class EnhancedEyeTracker:
    def __init__(self):
        self.eye_positions = deque(maxlen=30)
        self.movement_history = deque(maxlen=20)
        self.last_position = None
        self.last_time = None
        self.movement_threshold = 15.0
        self.frame_count = 0
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    
    def track_eye_movement(self, gray_frame, face_rect, eye_rects):
        self.frame_count += 1
        now = time.time()
        x, y, w, h = face_rect
        eye_movements = []
        for i, (ex, ey, ew, eh) in enumerate(eye_rects[:2]):
            eye_roi = gray_frame[y+ey:y+ey+eh, x+ex:x+ex+ew]
            if eye_roi.size < 100: continue
            eye_enhanced = self.clahe.apply(eye_roi)
            _, thresh = cv2.threshold(eye_enhanced, 50, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest) > 20:
                    M = cv2.moments(largest)
                    if M["m00"] > 0:
                        pupil_x = int(M["m10"] / M["m00"]) + x + ex
                        pupil_y = int(M["m01"] / M["m00"]) + y + ey
                        if self.last_position is not None:
                            dx = abs(pupil_x - self.last_position[0])
                            dy = abs(pupil_y - self.last_position[1])
                            distance = np.sqrt(dx**2 + dy**2)
                            if self.last_time is not None:
                                dt = now - self.last_time
                                if dt > 0:
                                    velocity = distance / dt
                                    eye_movements.append(velocity)
                                    self.movement_history.append(velocity)
                        self.last_position = (pupil_x, pupil_y)
                        self.last_time = now
                        self.eye_positions.append((pupil_x, pupil_y, now))
        if len(self.movement_history) >= 5:
            recent_movements = list(self.movement_history)[-10:]
            avg_movement = np.mean(recent_movements)
            is_excessive = avg_movement > self.movement_threshold
            direction = "horizontal_scanning" if len(self.eye_positions) >= 10 else "unknown"
            return is_excessive, avg_movement, direction
        return False, 0.0, "unknown"
    
    def reset(self):
        self.eye_positions.clear()
        self.movement_history.clear()
        self.last_position = None
        self.last_time = None
        self.frame_count = 0

class AdvancedVoiceAnalyzer:
    def __init__(self):
        self.speech_segments = []
        self.word_intervals = deque(maxlen=30)
        self.last_speech_time = None
        self.speech_start_time = None
        self.total_speech_duration = 0.0
        self.speech_frame_count = 0
        self.READING_WPM_THRESHOLD = 180
        self.LONG_PAUSE_THRESHOLD = 2.5
    
    def analyze_speech_pattern(self, is_speaking):
        now = time.time()
        result = {"speed_status": "normal", "pause_status": "normal", "wpm": 0, "avg_pause": 0.0, "alerts": []}
        if is_speaking:
            if self.last_speech_time is None or (now - self.last_speech_time) > 0.5:
                if self.speech_start_time is not None:
                    duration = now - self.speech_start_time
                    self.speech_segments.append(duration)
                    self.total_speech_duration += duration
                self.speech_start_time = now
            self.speech_frame_count += 1
            self.last_speech_time = now
        else:
            if self.speech_start_time is not None:
                duration = now - self.speech_start_time
                self.speech_segments.append(duration)
                self.total_speech_duration += duration
                self.speech_start_time = None
            if self.last_speech_time is not None:
                pause_duration = now - self.last_speech_time
                if pause_duration < 5.0:
                    self.word_intervals.append(pause_duration)
        if len(self.speech_segments) > 0:
            estimated_words = self.total_speech_duration / 0.2
            total_time = sum(self.speech_segments) if self.speech_segments else 1
            if total_time > 0:
                result["wpm"] = int((estimated_words / total_time) * 60)
            if result["wpm"] > self.READING_WPM_THRESHOLD:
                result["speed_status"] = "too_fast"
                result["alerts"].append("voice_too_fast")
        if len(self.word_intervals) >= 3:
            avg_pause = np.mean(list(self.word_intervals)[-10:])
            result["avg_pause"] = avg_pause
            long_pauses = sum(1 for p in self.word_intervals if p > self.LONG_PAUSE_THRESHOLD)
            if long_pauses > len(self.word_intervals) * 0.3:
                result["pause_status"] = "irregular"
                result["alerts"].append("voice_long_pause")
        return result
    
    def reset(self):
        self.speech_segments.clear()
        self.word_intervals.clear()
        self.last_speech_time = None
        self.speech_start_time = None
        self.total_speech_duration = 0.0
        self.speech_frame_count = 0

class BackgroundMotionDetector:
    def __init__(self):
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=100)
        self.motion_history = deque(maxlen=30)
        self.last_person_count = 0
    
    def detect_motion(self, frame, face_rects):
        fg_mask = self.background_subtractor.apply(frame)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=3)
        mask_with_faces = fg_mask.copy()
        for (x, y, w, h) in face_rects:
            cv2.rectangle(mask_with_faces, (x-50, y-50), (x+w+50, y+h+50), 0, -1)
        contours, _ = cv2.findContours(mask_with_faces, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_detected = False
        motion_regions = []
        for contour in contours:
            if cv2.contourArea(contour) > 5000:
                motion_detected = True
                x, y, w, h = cv2.boundingRect(contour)
                motion_regions.append((x, y, w, h))
        self.motion_history.append(motion_detected)
        person_count = len([c for c in contours if cv2.contourArea(c) > 10000])
        self.last_person_count = person_count
        return motion_detected, motion_regions, person_count
    
    def reset(self):
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=100)
        self.motion_history.clear()
        self.last_person_count = 0

class ScoreBreakdownTracker:
    def __init__(self):
        self.breakdown = {"face_issues": 0.0, "gaze_deviation": 0.0, "head_movement": 0.0, "voice_activity": 0.0,
                         "lip_movement": 0.0, "eye_movement": 0.0, "background_motion": 0.0, "multi_face": 0.0, "audio_speech": 0.0}
        self.recent_events = deque(maxlen=6)
    
    def add_score(self, category, amount, reason):
        if category in self.breakdown:
            self.breakdown[category] = min(self.breakdown[category] + amount, 100.0)
            self.recent_events.append({"category": category, "amount": amount, "reason": reason, "time": datetime.now().strftime("%H:%M:%S")})
    
    def get_breakdown_html(self):
        parts = []
        for cat, score in self.breakdown.items():
            if score > 0:
                parts.append(f"<div class='det-row det-danger'><span>{cat.replace('_', ' ').title()}</span><span>+{score:.1f}</span></div>")
        return "".join(parts) if parts else "<p style='color:#38A169'>✓ No violations</p>"
    
    def get_recent_html(self):
        if not self.recent_events:
            return "<p style='color:#38A169'>✓ All clear</p>"
        return "".join(f"<div class='det-row det-danger'><span>{e['reason']}</span><span>+{e['amount']:.1f}</span></div>" for e in reversed(self.recent_events))
    
    def reset(self):
        self.breakdown = {k: 0.0 for k in self.breakdown}
        self.recent_events.clear()

class GazeDetector:
    def __init__(self):
        self._ema_h, self._ema_v = 0.5, 0.5
        self._dir_buffer = deque(maxlen=10)
        self.off_center_start = None
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    
    def estimate(self, gray_frame, face_rect):
        x, y, w, h = face_rect
        face_gray = gray_frame[y:y+h, x:x+w]
        if face_gray.size == 0: return 0.5, 0.5, "center"
        return self._ema_h, self._ema_v, "center"
    
    def update(self, direction):
        now = time.time()
        self._dir_buffer.append(direction)
        counts = {}
        for d in self._dir_buffer: counts[d] = counts.get(d, 0) + 1
        voted = max(counts, key=counts.get)
        if voted != "center":
            if self.off_center_start is None: self.off_center_start = now
            if now - self.off_center_start >= 3.0: return True, now - self.off_center_start, voted
        else: self.off_center_start = None
        return False, 0.0, voted
    
    def reset(self):
        self._ema_h, self._ema_v = 0.5, 0.5
        self._dir_buffer.clear()
        self.off_center_start = None

class HeadPoseDetector:
    def __init__(self):
        self.history = deque(maxlen=40)
        self.off_start = None
    
    def update(self, face_rect, frame_shape):
        fx, fy, fw, fh = face_rect
        fh_frame, fw_frame = frame_shape[:2]
        cx_n = (fx + fw/2) / fw_frame
        self.history.append({"cx": cx_n, "t": time.time()})
        if len(self.history) < 12: return "natural", 0.0, "Calibrating"
        recent = list(self.history)[-20:]
        avg_cx = float(np.mean([p["cx"] for p in recent]))
        lat_dev = abs(avg_cx - 0.50)
        now = time.time()
        if lat_dev < 0.18: self.off_start = None; return "natural", 0.0, "Centred"
        if self.off_start is None: self.off_start = now
        dur = now - self.off_start
        if dur < 4.0: return "slight", 0.0, "Head moved"
        return "sustained", min(0.5, (dur - 4.0) * 0.12), f"Head {'right' if avg_cx > 0.50 else 'left'}"
    
    def reset(self):
        self.history.clear()
        self.off_start = None

class LipDetector:
    def __init__(self):
        self.history = deque(maxlen=20)
        self.prev = None
        self.baseline = None
        self.whisper_count = 0
    
    def extract(self, frame, face_rect):
        try:
            x, y, w, h = face_rect
            roi = frame[y:y+h, x:x+w]
            if roi.size == 0: return None
            mt, mb, ml, mr = int(h * 0.63), int(h * 0.93), int(w * 0.20), int(w * 0.80)
            mouth = roi[mt:mb, ml:mr]
            if mouth.size == 0: return None
            gray = cv2.cvtColor(mouth, cv2.COLOR_BGR2GRAY) if mouth.ndim == 3 else mouth
            gray = cv2.resize(gray, (64, 32))
            return cv2.GaussianBlur(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray), (5, 5), 0)
        except: return None
    
    def detect(self, current, voice, face_w=100):
        if current is None or self.prev is None: self.prev = current; return False, False, 0.0
        diff = float(np.mean(cv2.absdiff(self.prev, current)))
        self.history.append(diff); self.prev = current
        if len(self.history) < 10: return False, False, 0.0
        if self.baseline is None: self.baseline = float(np.percentile(list(self.history), 25))
        else: self.baseline = 0.98 * self.baseline + 0.02 * float(np.percentile(list(self.history), 25))
        threshold = max(self.baseline * 2.8, 3.0)
        moving = float(np.mean(list(self.history)[-8:])) > threshold
        whisp = False
        if moving and not voice: self.whisper_count += 1; whisp = self.whisper_count >= 6
        else: self.whisper_count = max(0, self.whisper_count - 1)
        return moving, whisp, diff
    
    def reset(self):
        self.prev = None
        self.history.clear()
        self.baseline = None
        self.whisper_count = 0

class VoiceDetector:
    def __init__(self):
        self.noise_floor = 0.015
        self.consec_count = 0
    
    def sample(self, duration=0.20, samplerate=44100):
        try:
            audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype="float64")
            sd.wait()
            rms = float(np.sqrt(np.mean(audio ** 2)))
            if rms < self.noise_floor * 1.5: self.noise_floor = 0.95 * self.noise_floor + 0.05 * max(rms, 0.003)
            is_talking = rms > self.noise_floor * 2.8
            if is_talking: self.consec_count += 1
            else: self.consec_count = max(0, self.consec_count - 1)
            return self.consec_count >= 3, float(min(rms / max(self.noise_floor * 2.8, 1e-6), 1.0)), audio.flatten()
        except: return False, 0.0, np.array([])
    
    def reset(self):
        self.noise_floor = 0.015
        self.consec_count = 0

class ScoreEngine:
    RATES = {"no_face": 6.0, "multi_face": 12.0, "gaze_off": 2.5, "head_sustained": 1.5, "whispering": 8.0,
             "talking": 6.0, "voice_speed": 5.0, "voice_pattern": 4.0, "background_motion": 4.0, "eye_movement": 7.0, "audio_speech": 3.0}
    
    def __init__(self):
        self.score = 0.0
        self.start_time = time.time()
        self.last_tick = time.time()
        self._event_timers = {k: 0.0 for k in self.RATES}
        self._event_cooldown = {k: 0.0 for k in self.RATES}
    
    def tick(self, events):
        now = time.time()
        dt = min(now - self.last_tick, 0.5)
        self.last_tick = now
        if (now - self.start_time) < 2.0: return 0.0
        gain = 0.0
        for key in self.RATES:
            if events.get(key, False):
                self._event_timers[key] += dt
                if self._event_timers[key] >= 0.8 and (now - self._event_cooldown[key]) >= 1.5:
                    gain += self.RATES[key] * dt
                    self._event_cooldown[key] = now
            else: self._event_timers[key] = 0.0
        decay = 0.8 * dt if not any(events.values()) else 0.0
        self.score = float(np.clip(self.score + gain - decay, 0.0, 100.0))
        return gain
    
    def reset(self):
        self.score = 0.0
        self.start_time = time.time()
        self.last_tick = time.time()
        self._event_timers = {k: 0.0 for k in self.RATES}
        self._event_cooldown = {k: 0.0 for k in self.RATES}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
@st.cache_resource
def load_cascades():
    face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    return face, eye, eye

face_cascade, eye_cascade, _ = load_cascades()

def detect_faces_stable(gray):
    eq = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(eq, scaleFactor=1.05, minNeighbors=5, minSize=(80, 80))
    return faces if len(faces) > 0 else []

def detect_eyes_in_face(gray_face, face_w, face_h):
    upper_h = int(face_h * 0.55)
    upper = gray_face[:upper_h, :]
    eyes = eye_cascade.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=4, minSize=(int(face_w * 0.10), int(face_h * 0.05)))
    if len(eyes) == 0: return False, [], 0.0
    return True, list(eyes[:2]), 0.5

def capture_evidence(frame, reason, score):
    now = time.time()
    if now - st.session_state.last_capture_time < 3.0 or score < 35: return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"evidence/ev_{ts}_s{int(score)}.jpg"
    cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    st.session_state.last_capture_time = now
    return path

def score_graph(history, current):
    if len(history) < 2: return None
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor="#1A202C")
    ax.set_facecolor("#2D3748")
    t = np.linspace(0, len(history) / 30, len(history))
    y = np.array(history, dtype=float)
    ax.axhspan(0, 35, facecolor="#38A169", alpha=0.2, label="Normal")
    ax.axhspan(35, 65, facecolor="#D69E2E", alpha=0.2, label="Suspicious")
    ax.axhspan(65, 100, facecolor="#E53E3E", alpha=0.2, label="High Risk")
    ax.plot(t, y, color="#B7950B", linewidth=2.5)
    ax.set_xlabel("Time (seconds)", color="#A0AEC0")
    ax.set_ylabel("Score", color="#A0AEC0")
    ax.set_title(f"Cheating Score: {current:.1f}/100", color="#F7FAFC", fontsize=14, fontweight='bold')
    ax.legend(facecolor="#2D3748", edgecolor="#4A5568", labelcolor="#CBD5E0")
    ax.grid(True, alpha=0.15, color="#B7950B", linestyle=":")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor="#1A202C", dpi=100)
    buf.seek(0)
    plt.close(fig)
    return buf

# ============================================================================
# MULTI-LANGUAGE PDF GENERATOR WITH AI
# ============================================================================
def generate_pdf(is_video_upload=False, report_lang="en", ai_analysis=None):
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)
    story = []
    styles = getSampleStyleSheet()
    
    pdf_lang = report_lang if report_lang in PDF_TRANSLATIONS else "en"
    
    title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'], fontSize=28, textColor=colors.HexColor('#B7950B'), spaceAfter=30, alignment=1, fontName='Helvetica-Bold')
    heading_style = ParagraphStyle('CustomHeading', parent=styles['Heading2'], fontSize=16, textColor=colors.HexColor('#2C5282'), spaceAfter=12, spaceBefore=12, fontName='Helvetica-Bold')
    normal_style = ParagraphStyle('CustomNormal', parent=styles['Normal'], fontSize=11, textColor=colors.HexColor('#2C3E50'), spaceAfter=6, fontName='Helvetica')
    
    mode_text = "Video Upload Analysis" if is_video_upload else "Live Session"
    story.append(Paragraph(get_pdf_translation(pdf_lang, "report_title"), title_style))
    story.append(Spacer(1, 0.2*inch))
    
    lang_name = [k for k, v in INDIAN_LANGUAGES.items() if v == report_lang][0] if report_lang in INDIAN_LANGUAGES.values() else "English"
    story.append(Paragraph(f"{get_pdf_translation(pdf_lang, 'report_language')}: {lang_name}", normal_style))
    story.append(Spacer(1, 0.1*inch))
    
    meta = [
        [get_pdf_translation(pdf_lang, "generated") + ":", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        [get_pdf_translation(pdf_lang, "mode") + ":", mode_text],
        [get_pdf_translation(pdf_lang, "duration") + ":", f"{len(st.session_state.score_history)/30:.0f} seconds"],
        [get_pdf_translation(pdf_lang, "final_score") + ":", f"{st.session_state.cheating_score:.1f}/100"],
        [get_pdf_translation(pdf_lang, "total_events") + ":", str(len(st.session_state.event_logs))],
        [get_pdf_translation(pdf_lang, "suspicious_events") + ":", str(len([l for l in st.session_state.event_logs if l['status']=='Suspicious']))]
    ]
    mt = Table(meta, colWidths=[2.2*inch, 4.3*inch])
    mt.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),colors.HexColor("#F4F6F7")), ("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),
                            ("FONTSIZE",(0,0),(-1,-1),10), ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#B7950B")),
                            ("BOTTOMPADDING",(0,0),(-1,-1),8), ("TOPPADDING",(0,0),(-1,-1),8)]))
    story += [mt, Spacer(1, 0.3*inch)]
    
    s = st.session_state.cheating_score
    risk = get_pdf_translation(pdf_lang, "low_risk") if s<35 else get_pdf_translation(pdf_lang, "medium_risk") if s<65 else get_pdf_translation(pdf_lang, "high_risk")
    rc = colors.green if s<35 else colors.orange if s<65 else colors.red
    story.append(Paragraph(f"{get_pdf_translation(pdf_lang, 'risk_level')}: <b><font color='{rc.hexval()}'>{risk}</font></b>", heading_style))
    story.append(Spacer(1, 0.2*inch))
    
    # AI Analysis Section
    if ai_analysis and ai_analysis.get('success'):
        story.append(Paragraph(get_pdf_translation(pdf_lang, "ai_analysis"), heading_style))
        ai_text = ai_analysis.get('analysis', '')
        for line in ai_text.split('\n'):
            if line.strip():
                story.append(Paragraph(line, normal_style))
        story.append(Spacer(1, 0.2*inch))
    
    audio_recorder = st.session_state.audio_recorder
    audio_report = audio_recorder.get_audio_report()
    if audio_report['speech_segments'] > 0:
        story.append(Paragraph(get_pdf_translation(pdf_lang, "audio_report"), heading_style))
        audio_data = [
            [get_pdf_translation(pdf_lang, "total_speech_time") + ":", f"{audio_report['total_speech_time']:.1f} seconds"],
            [get_pdf_translation(pdf_lang, "speech_segments") + ":", str(audio_report['speech_segments'])],
            [get_pdf_translation(pdf_lang, "average_volume") + ":", f"{audio_report['avg_volume']:.4f}"]
        ]
        audio_table = Table(audio_data, colWidths=[2.5*inch, 4.0*inch])
        audio_table.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),colors.HexColor("#F0F9FF")), ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#2C5282"))]))
        story += [audio_table, Spacer(1, 0.2*inch)]
    
    susp = [l for l in st.session_state.event_logs if l["status"]=="Suspicious"]
    if susp:
        story.append(Paragraph(get_pdf_translation(pdf_lang, "violation_log"), heading_style))
        for idx, log in enumerate(susp[:15], 1):
            story.append(Paragraph(f"<b>{get_pdf_translation(pdf_lang, 'event')} #{idx}</b> — {log['time']}", normal_style))
            et = Table([
                [get_pdf_translation(pdf_lang, "time") + ":", log["time"]],
                [get_pdf_translation(pdf_lang, "reason") + ":", log["reason"]],
                [get_pdf_translation(pdf_lang, "score") + ":", str(log["score"])],
                [get_pdf_translation(pdf_lang, "category") + ":", log.get("category", "N/A")]
            ], colWidths=[1.4*inch, 5.1*inch])
            et.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),colors.HexColor("#FEF9E7")), ("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),
                                    ("FONTSIZE",(0,0),(-1,-1),9), ("GRID",(0,0),(-1,-1),0.5,colors.grey)]))
            story += [et, Spacer(1, 0.1*inch)]
            if log.get("image_path") and os.path.exists(log["image_path"]):
                try: story += [RLImage(log["image_path"], width=3.8*inch, height=2.8*inch), Spacer(1, 0.2*inch)]
                except: pass
    
    story.append(Spacer(1, 0.25*inch))
    story.append(Paragraph(get_pdf_translation(pdf_lang, "score_breakdown"), heading_style))
    breakdown_data = [[get_pdf_translation(pdf_lang, "category"), get_pdf_translation(pdf_lang, "score")]]
    for cat, score in st.session_state.score_breakdown.breakdown.items():
        if score > 0: breakdown_data.append([cat.replace("_", " ").title(), f"{score:.1f}"])
    if len(breakdown_data) > 1:
        bt = Table(breakdown_data, colWidths=[3.5*inch, 2.0*inch])
        bt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#EAEDED")), ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
                                ("GRID",(0,0),(-1,-1),0.5,colors.grey), ("ALIGN",(1,1),(1,-1),"RIGHT")]))
        story += [bt, Spacer(1, 0.25*inch)]
    
    story.append(Spacer(1, 0.3*inch))
    story.append(Paragraph(get_pdf_translation(pdf_lang, "footer"), normal_style))
    
    doc.build(story)
    buf.seek(0)
    return buf

def _reset():
    st.session_state.cheating_score = 0.0
    st.session_state.event_logs = []
    st.session_state.score_history = []
    st.session_state.voice_history = []
    st.session_state.audio_recording = []
    st.session_state.live_events.clear()
    st.session_state.captured_evidence.clear()
    st.session_state.session_start_time = time.time()
    st.session_state.score_breakdown.reset()
    st.session_state.gaze_detector.reset()
    st.session_state.head_detector.reset()
    st.session_state.lip_detector.reset()
    st.session_state.score_engine.reset()
    st.session_state.voice_detector.reset()
    st.session_state.eye_tracker.reset()
    st.session_state.bg_motion_detector.reset()
    st.session_state.audio_recorder.reset()
    st.session_state.ai_analysis = None

# Initialize detectors
if "eye_tracker" not in st.session_state: st.session_state.eye_tracker = EnhancedEyeTracker()
if "voice_analyzer" not in st.session_state: st.session_state.voice_analyzer = AdvancedVoiceAnalyzer()
if "bg_motion_detector" not in st.session_state: st.session_state.bg_motion_detector = BackgroundMotionDetector()
if "score_breakdown" not in st.session_state: st.session_state.score_breakdown = ScoreBreakdownTracker()
if "gaze_detector" not in st.session_state: st.session_state.gaze_detector = GazeDetector()
if "head_detector" not in st.session_state: st.session_state.head_detector = HeadPoseDetector()
if "lip_detector" not in st.session_state: st.session_state.lip_detector = LipDetector()
if "voice_detector" not in st.session_state: st.session_state.voice_detector = VoiceDetector()
if "score_engine" not in st.session_state: st.session_state.score_engine = ScoreEngine()

def analyse_frame(frame, gray, voice, audio_frame=None, lang_code="en"):
    sbd = st.session_state.score_breakdown
    gd = st.session_state.gaze_detector
    hd = st.session_state.head_detector
    ld = st.session_state.lip_detector
    se = st.session_state.score_engine
    va = st.session_state.voice_analyzer
    bg = st.session_state.bg_motion_detector
    et = st.session_state.eye_tracker
    
    reasons, status, events = [], "Normal", {k: False for k in ScoreEngine.RATES}
    details = dict(face="❌ No Face", gaze="—", head="—", voice="Silent", lip="Still", background="Clear", eyes="Normal")
    annotated = frame.copy()
    
    faces = detect_faces_stable(gray)
    
    if len(faces) == 0:
        events["no_face"] = True
        status = "Suspicious"
        reasons.append(get_translation(lang_code, "no_face"))
    elif len(faces) > 1:
        events["multi_face"] = True
        status = "Suspicious"
        reasons.append(get_translation(lang_code, "multiple_faces"))
        details["face"] = f"⚠️ {len(faces)} Faces"
        sbd.add_score("multi_face", 5.0, f"{len(faces)} people")
        for (fx, fy, fw, fh) in faces:
            cv2.rectangle(annotated, (fx, fy), (fx+fw, fy+fh), (0, 80, 255), 2)
    else:
        fx, fy, fw, fh = faces[0]
        cv2.rectangle(annotated, (fx, fy), (fx+fw, fy+fh), (0, 255, 120), 2)
        details["face"] = "✅ Detected"
        face_rect = (fx, fy, fw, fh)
        
        face_gray_roi = gray[fy:fy+fh, fx:fx+fw]
        eyes_found, eye_rects, eye_open = detect_eyes_in_face(face_gray_roi, fw, fh)
        
        if eyes_found and len(eye_rects) > 0:
            is_excessive, movement_score, direction = et.track_eye_movement(gray, face_rect, eye_rects)
            if is_excessive:
                events["eye_movement"] = True
                status = "Suspicious"
                reasons.append(get_translation(lang_code, "excessive_eye"))
                details["eyes"] = f"⚠️ Excessive ({movement_score:.1f}px/s)"
                sbd.add_score("eye_movement", 5.0, f"Movement: {movement_score:.1f}px/s")
                for (ex, ey, ew, eh) in eye_rects:
                    cv2.rectangle(annotated, (fx+ex, fy+ey), (fx+ex+ew, fy+ey+eh), (255, 0, 255), 2)
            else:
                details["eyes"] = f"✅ Normal ({movement_score:.1f}px/s)"
        
        motion_detected, motion_regions, person_count = bg.detect_motion(frame, faces)
        if motion_detected or person_count > 0:
            events["background_motion"] = True
            details["background"] = "⚠️ Movement"
            if person_count > 0:
                reasons.append(get_translation(lang_code, "background_motion"))
                sbd.add_score("background_motion", 3.0, f"Motion: {person_count} people")
        
        _, _, gaze_dir = gd.estimate(gray, face_rect)
        is_off, off_dur, smooth = gd.update(gaze_dir)
        details["gaze"] = smooth.title()
        if is_off:
            events["gaze_off"] = True
            status = "Suspicious"
            reasons.append(get_translation(lang_code, "gaze_off"))
        
        mv_class, mv_score, mv_desc = hd.update(face_rect, frame.shape)
        details["head"] = mv_desc
        if mv_class == "sustained":
            events["head_sustained"] = True
            reasons.append(get_translation(lang_code, "head_moved"))
        
        if voice: 
            details["voice"] = "🔊 Talking"
            if st.session_state.get('is_recording', False):
                st.session_state.audio_recorder.record_chunk(0.5)
        mouth = ld.extract(annotated, face_rect)
        lip_moving, whispering, _ = ld.detect(mouth, voice, face_w=fw)
        
        if va:
            voice_analysis = va.analyze_speech_pattern(voice)
            if voice_analysis["speed_status"] == "too_fast":
                events["voice_speed"] = True
                reasons.append(get_translation(lang_code, "voice_too_fast"))
                sbd.add_score("voice_speed", 4.0, f"WPM: {voice_analysis['wpm']}")
            if voice_analysis["pause_status"] == "irregular":
                events["voice_pattern"] = True
                reasons.append(get_translation(lang_code, "voice_long_pause"))
                sbd.add_score("voice_pattern", 3.0, f"Pause: {voice_analysis['avg_pause']:.1f}s")
        
        if whispering:
            events["whispering"] = True
            reasons.append(get_translation(lang_code, "whispering"))
        elif lip_moving and voice:
            events["talking"] = True
            reasons.append(get_translation(lang_code, "talking"))
    
    delta = se.tick(events)
    if delta > 0:
        if events.get("multi_face"): sbd.add_score("face_issues", delta, "Multiple faces")
        if events.get("background_motion"): sbd.add_score("background_motion", delta * 0.5, "Background")
        if events.get("eye_movement"): sbd.add_score("eye_movement", delta * 0.6, "Eye movement")
        if events.get("gaze_off"): sbd.add_score("gaze_deviation", delta * 0.4, f"Gaze {smooth}")
        if events.get("head_sustained"): sbd.add_score("head_movement", delta * 0.3, mv_desc)
        if events.get("whispering"): sbd.add_score("lip_movement", delta * 0.5, "Whispering")
        if events.get("talking"): sbd.add_score("voice_activity", delta * 0.4, "Talking")
        if voice and st.session_state.get('is_recording', False):
            sbd.add_score("audio_speech", delta * 0.3, "Speech recorded")
    
    st.session_state.cheating_score = se.score
    return annotated, reasons, status, details

def analyze_uploaded_video(uploaded_file, lang_code):
    _reset()
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tf.write(uploaded_file.read())
    vpath = tf.name
    tf.close()
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        st.error("❌ Cannot open video file")
        return False
    total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    prog = st.progress(0)
    fc = 0
    voice = False
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        fc += 1
        if fc % 30 == 0: prog.progress(min(fc / total_frames, 1.0))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if fc % 6 == 0: voice, _, _ = st.session_state.voice_detector.sample()
        annotated, reasons, status, det = analyse_frame(frame, gray, voice, None, lang_code)
        if status == "Suspicious" and reasons:
            ip = capture_evidence(annotated, ", ".join(reasons), st.session_state.cheating_score)
            if ip:
                entry = {"time": datetime.now().strftime("%H:%M:%S"), "status": status, "score": round(st.session_state.cheating_score, 1),
                        "reason": ", ".join(reasons), "image_path": ip, "category": "Video Upload"}
                st.session_state.event_logs.append(entry)
        st.session_state.score_history.append(st.session_state.cheating_score)
    cap.release()
    os.unlink(vpath)
    prog.progress(1.0)
    st.session_state.video_analysis_complete = True
    st.session_state.current_page = "video_report"
    return True

# ============================================================================
# PAGE FUNCTIONS
# ============================================================================
def landing_page():
    lang_code = INDIAN_LANGUAGES.get(st.session_state.language, "en")
    st.markdown(f"""<div class="elite-header">
        <h1 class="header-title">{get_translation(lang_code, 'title')}</h1>
        <p class="header-subtitle">{get_translation(lang_code, 'subtitle')}</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("""<div class="login-card">
        <h2 class="login-title">🔐 Welcome Back</h2>
        <p class="login-subtitle">Enter your credentials to access the dashboard</p>
    </div>""", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        username = st.text_input(get_translation(lang_code, "username"), placeholder="Enter username", key="login_user", label_visibility="collapsed")
        password = st.text_input(get_translation(lang_code, "password"), type="password", placeholder="Enter password", key="login_pass", label_visibility="collapsed")
        if st.button(get_translation(lang_code, "login_dashboard"), use_container_width=True, key="login_btn"):
            if username == "admin" and password == "1234":
                st.session_state.logged_in = True
                st.session_state.current_page = "dashboard"
                st.rerun()
            else:
                st.error(get_translation(lang_code, "invalid_credentials"))
        st.info(get_translation(lang_code, "demo_credentials"))

def dashboard_page():
    lang_code = INDIAN_LANGUAGES.get(st.session_state.language, "en")
    col_back, _, _ = st.columns([1, 10, 1])
    with col_back:
        if st.button(get_translation(lang_code, "back"), key="back_dash", use_container_width=True):
            st.session_state.current_page = "landing"
            st.rerun()
    st.markdown('<div style="height: 20px"></div>', unsafe_allow_html=True)
    st.markdown(f"""<div class="elite-header">
        <h1 class="header-title">{get_translation(lang_code, 'title')}</h1>
        <p class="header-subtitle">{get_translation(lang_code, 'subtitle')}</p>
    </div>""", unsafe_allow_html=True)
    st.markdown(f"""<div class="glass-panel">
        <div class="sec-title">{get_translation(lang_code, 'select_mode')}</div>
    </div>""", unsafe_allow_html=True)
    st.markdown('<div class="dashboard-grid">', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""<div class="dashboard-card">
            <div class="dashboard-icon">📹</div>
            <h3 class="dashboard-title">{get_translation(lang_code, 'live_webcam')}</h3>
            <p class="dashboard-desc">Start real-time monitoring.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("▶️ Start Live", use_container_width=True, key="start_live_dash"):
            st.session_state.current_page = "live"
            st.rerun()
    with col2:
        st.markdown(f"""<div class="dashboard-card">
            <div class="dashboard-icon">📁</div>
            <h3 class="dashboard-title">{get_translation(lang_code, 'upload_video')}</h3>
            <p class="dashboard-desc">Analyze recorded sessions.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("📤 Upload", use_container_width=True, key="upload_dash"):
            st.session_state.current_page = "upload"
            st.rerun()
    with col3:
        st.markdown(f"""<div class="dashboard-card">
            <div class="dashboard-icon">📊</div>
            <h3 class="dashboard-title">{get_translation(lang_code, 'exam_report')}</h3>
            <p class="dashboard-desc">Access violation logs.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("📄 Reports", use_container_width=True, key="reports_dash"):
            st.session_state.current_page = "live_report"
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

def live_page():
    lang_code = INDIAN_LANGUAGES.get(st.session_state.language, "en")
    col_back, _, _ = st.columns([1, 10, 1])
    with col_back:
        if st.button(get_translation(lang_code, "back"), key="back_live", use_container_width=True):
            st.session_state.current_page = "dashboard"
            st.rerun()
    st.markdown('<div style="height: 20px"></div>', unsafe_allow_html=True)
    st.markdown(f"""<div class="elite-header">
        <h1 class="header-title">{get_translation(lang_code, 'live_webcam')}</h1>
    </div>""", unsafe_allow_html=True)
    audio_col1, audio_col2, audio_col3 = st.columns([1, 2, 1])
    with audio_col2:
        if not st.session_state.monitoring:
            if st.checkbox(get_translation(lang_code, "audio_recording"), key="audio_toggle", value=False):
                st.session_state.is_recording = True
                st.session_state.audio_recorder.start_recording()
                st.info(get_translation(lang_code, "recording_active"))
        else:
            if st.session_state.get('is_recording', False):
                st.session_state.audio_recorder.stop_recording()
                st.session_state.is_recording = False
                st.success(get_translation(lang_code, "recording_stopped"))
    _, bc, _ = st.columns(3)
    with bc:
        if not st.session_state.monitoring:
            if st.button(get_translation(lang_code, 'start_session'), use_container_width=True, key="start_live"):
                _reset()
                st.session_state.monitoring = True
                st.rerun()
        else:
            if st.button(get_translation(lang_code, 'stop_session'), use_container_width=True, key="stop_live"):
                st.session_state.monitoring = False
                st.session_state.current_page = "live_report"
                st.rerun()
    if not st.session_state.monitoring:
        show_report(lang_code, False)
        return
    left, right = st.columns([1.45, 1])
    with left:
        st.markdown('<div class="glass-panel"><div class="sec-title"><span style="color:#E53E3E">●</span> LIVE FEED</div>', unsafe_allow_html=True)
        vid_ph = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div class="glass-panel"><div class="sec-title">Score Timeline</div>', unsafe_allow_html=True)
        graph_ph = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="glass-panel"><div class="sec-title">Risk Score</div>', unsafe_allow_html=True)
        score_ph = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div class="glass-panel"><div class="sec-title">Sensors</div>', unsafe_allow_html=True)
        status_ph = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div class="glass-panel"><div class="sec-title">Breakdown</div>', unsafe_allow_html=True)
        breakdown_ph = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div class="glass-panel"><div class="sec-title">Audio</div>', unsafe_allow_html=True)
        audio_ph = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌ Cannot access webcam")
        st.session_state.monitoring = False
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    fc, voice = 0, False
    while st.session_state.monitoring:
        ret, frame = cap.read()
        if not ret: break
        fc += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if fc % 6 == 0: voice, _, _ = st.session_state.voice_detector.sample()
        annotated, reasons, status, det = analyse_frame(frame, gray, voice, None, lang_code)
        s = st.session_state.cheating_score
        hist = st.session_state.score_history
        hist.append(s)
        if len(hist) > 300: st.session_state.score_history = hist[-300:]
        risk_cls, risk_lbl, clr = ("badge-safe", "LOW RISK", "#38A169") if s < 35 else ("badge-warn", "MEDIUM RISK", "#D69E2E") if s < 65 else ("badge-danger", "HIGH RISK", "#E53E3E")
        if status == "Suspicious" and reasons:
            ip = capture_evidence(annotated, ", ".join(reasons), s)
            if ip:
                entry = {"time": datetime.now().strftime("%H:%M:%S"), "status": status, "score": round(s,1), "reason": ", ".join(reasons), "image_path": ip}
                st.session_state.event_logs.append(entry)
        vid_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        score_ph.markdown(f"""<div class="score-wrap"><div class="score-num" style="color:{clr}">{s:.0f}</div>
            <div style="font-size:11px;color:#A0AEC0;text-transform:uppercase">/ 100</div>
            <span class="{risk_cls}">{risk_lbl}</span></div>""", unsafe_allow_html=True)
        def row(icon, label, value, cls):
            return f"<div class='det-row {cls}'><span>{icon} {label}</span><span>{value}</span></div>"
        status_ph.markdown(row("👤","FACE",det["face"],"det-ok" if "✅" in det["face"] else "det-danger") +
            row("👁","GAZE",det["gaze"],"det-ok" if det["gaze"] in ("Center","—") else "det-danger") +
            row("📍","HEAD",det["head"],"det-ok" if det["head"] in ("Centred","Calibrating") else "det-warn") +
            row("🎤","VOICE",det["voice"],"det-ok" if det["voice"]=="Silent" else "det-danger") +
            row("👄","LIPS",det["lip"],"det-ok" if det["lip"]=="Still" else "det-warn"), unsafe_allow_html=True)
        breakdown_ph.markdown(st.session_state.score_breakdown.get_breakdown_html(), unsafe_allow_html=True)
        if st.session_state.get('is_recording', False):
            audio_ph.markdown(f"""<div style="text-align:center;padding:15px;background:linear-gradient(135deg, rgba(44, 82, 130, 0.3) 0%, rgba(30, 58, 95, 0.2) 100%);border-radius:12px;border:1px solid rgba(183, 149, 11, 0.4)">
                <div style="color:#B7950B;font-weight:700;font-size:14px">🎤 {get_translation(lang_code, 'recording_active')}</div>
                <div style="color:#38A169;font-size:12px;margin-top:5px">{len(st.session_state.audio_recorder.audio_data)} segments recorded</div>
            </div>""", unsafe_allow_html=True)
        else:
            audio_ph.markdown(f"""<div style="text-align:center;padding:15px;background:var(--bg-primary);border-radius:12px;border:1px solid var(--border-subtle)">
                <div style="color:#A0AEC0;font-size:14px">🔇 Audio recording off</div>
            </div>""", unsafe_allow_html=True)
        if len(hist) > 5 and fc % 5 == 0:
            buf = score_graph(hist[-90:] if len(hist) > 90 else hist, s)
            if buf: graph_ph.image(buf, use_container_width=True)
        time.sleep(0.03)
    cap.release()

def upload_page():
    lang_code = INDIAN_LANGUAGES.get(st.session_state.language, "en")
    col_back, _, _ = st.columns([1, 10, 1])
    with col_back:
        if st.button(get_translation(lang_code, "back"), key="back_upload", use_container_width=True):
            st.session_state.current_page = "dashboard"
            st.rerun()
    st.markdown('<div style="height: 20px"></div>', unsafe_allow_html=True)
    st.markdown(f"""<div class="elite-header">
        <h1 class="header-title">{get_translation(lang_code, 'upload_video')}</h1>
    </div>""", unsafe_allow_html=True)
    st.markdown('<div class="glass-panel"><div class="sec-title">📁 Upload Video</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose video file", type=["mp4","avi","mov","mkv"], key="video_uploader")
    if uploaded_file is not None:
        st.video(uploaded_file)
        if st.button("🚀 Analyze Video", use_container_width=True, type="primary", key="analyze_video"):
            with st.spinner("Analyzing..."):
                success = analyze_uploaded_video(uploaded_file, lang_code)
                if success:
                    st.success("✅ Analysis complete!")
                    st.session_state.current_page = "video_report"
                    st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

def show_report(lang_code, is_video_upload=False):
    logs = st.session_state.event_logs
    hist = st.session_state.score_history
    if not logs and not hist:
        st.markdown(f"""<div class="glass-panel" style="text-align:center;padding:60px">
            <h2 style="color:#B7950B;font-size:28px;font-weight:700">{get_translation(lang_code, 'no_data')}</h2>
            <p style="color:#A0AEC0">{get_translation(lang_code, 'no_session_data')}</p>
        </div>""", unsafe_allow_html=True)
        return
    col_back, _, _ = st.columns([1, 10, 1])
    with col_back:
        if st.button(get_translation(lang_code, "back"), key="back_report", use_container_width=True):
            st.session_state.current_page = "dashboard"
            st.rerun()
    st.markdown('<div style="height: 20px"></div>', unsafe_allow_html=True)
    s = st.session_state.cheating_score
    clr = "#38A169" if s < 35 else "#D69E2E" if s < 65 else "#E53E3E"
    risk_label = get_translation(lang_code, "risk_low") if s < 35 else get_translation(lang_code, "risk_medium") if s < 65 else get_translation(lang_code, "risk_high")
    st.markdown(f"""<div class="elite-header">
        <h1 class="header-title" style="font-size:32px">📊 {get_translation(lang_code, 'exam_report')}</h1>
        <div style="margin-top:16px">
            <span class="badge-safe">FINAL SCORE: {s:.1f}/100</span>
            <span class="{'badge-safe' if s<35 else 'badge-warn' if s<65 else 'badge-danger'}">{risk_label}</span>
        </div>
    </div>""", unsafe_allow_html=True)
    
    # AI Analysis Section
    if st.session_state.gemini_configured:
        st.markdown(f"""<div class="ai-panel">
            <div class="ai-badge">🤖 {get_translation(lang_code, 'ai_insights')}</div>
            <div style="margin-bottom:12px">
                <span class="ai-feature-badge">🔍 AI Detection</span>
                <span class="ai-feature-badge">🌐 AI Translation</span>
                <span class="ai-feature-badge">📊 AI Analysis</span>
            </div>
        </div>""", unsafe_allow_html=True)
        
        if st.session_state.ai_analysis:
            st.markdown(st.session_state.ai_analysis.get('analysis', 'No analysis available'))
        else:
            if st.button(get_translation(lang_code, "generate_ai"), use_container_width=True, key="gen_ai"):
                with st.spinner(get_translation(lang_code, "analyzing")):
                    session_data = {
                        'score': s,
                        'total_events': len(logs),
                        'suspicious_events': len([l for l in logs if l['status']=='Suspicious']),
                        'duration': len(hist)/30,
                        'risk_level': risk_label,
                        'breakdown': st.session_state.score_breakdown.breakdown,
                        'events': logs[:10]
                    }
                    gemini_analyzer = GeminiAIAnalyzer(st.session_state.gemini_api_key)
                    st.session_state.ai_analysis = gemini_analyzer.analyze_behavior(session_data)
                    st.rerun()
    
    report_lang_code = st.session_state.get('report_language', 'en')
    report_lang_name = [k for k, v in INDIAN_LANGUAGES.items() if v == report_lang_code]
    report_lang_index = list(INDIAN_LANGUAGES.keys()).index(report_lang_name[0]) if report_lang_name else 0
    st.markdown(f"""<div class="glass-panel">
        <div class="sec-title">{get_translation(lang_code, 'report_language')}</div>
    </div>""", unsafe_allow_html=True)
    report_lang = st.selectbox(
        get_translation(lang_code, "select_report_lang"),
        list(INDIAN_LANGUAGES.keys()),
        index=report_lang_index
    )
    st.session_state.report_language = INDIAN_LANGUAGES[report_lang]
    st.markdown(f"""<div class="glass-panel">
        <div class="sec-title">{get_translation(lang_code, 'summary')}</div>
    </div>""", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    susp = [l for l in logs if l["status"] == "Suspicious"]
    for col, val, lbl in [(c1, len(logs), get_translation(lang_code, "events_label")), 
                          (c2, len(susp), get_translation(lang_code, "suspicious_label")), 
                          (c3, f"{s:.0f}/100", get_translation(lang_code, "score_label")), 
                          (c4, f"{len(hist)//30}s", get_translation(lang_code, "duration_label"))]:
        col.markdown(f"""<div class="metric-box">
            <div class="metric-val" style="color:{clr}">{val}</div>
            <div class="metric-lbl">{lbl}</div>
        </div>""", unsafe_allow_html=True)
    if len(hist) > 10:
        st.markdown(f"""<div class="glass-panel">
            <div class="sec-title">{get_translation(lang_code, 'score_timeline')}</div>
        </div>""", unsafe_allow_html=True)
        buf = score_graph(hist, s)
        if buf: st.image(buf, use_container_width=True)
    audio_recorder = st.session_state.audio_recorder
    audio_report = audio_recorder.get_audio_report()
    if audio_report['speech_segments'] > 0:
        st.markdown(f"""<div class="glass-panel">
            <div class="sec-title">{get_translation(lang_code, 'audio_report')}</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="metric-box" style="margin:10px 0">
            <div class="metric-val" style="color:#B7950B">{audio_report['speech_segments']}</div>
            <div class="metric-lbl">Speech Segments</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="metric-box" style="margin:10px 0">
            <div class="metric-val" style="color:#2C5282">{audio_report['total_speech_time']:.1f}s</div>
            <div class="metric-lbl">Total Speech Time</div>
        </div>""", unsafe_allow_html=True)
    st.markdown(f"""<div class="glass-panel">
        <div class="sec-title">{get_translation(lang_code, 'breakdown')}</div>
    </div>""", unsafe_allow_html=True)
    st.markdown(st.session_state.score_breakdown.get_breakdown_html(), unsafe_allow_html=True)
    st.markdown(f"""<div class="glass-panel">
        <div class="sec-title">{get_translation(lang_code, 'event_log')}</div>
    </div>""", unsafe_allow_html=True)
    if logs:
        df = pd.DataFrame(logs)[["time", "status", "score", "reason"]]
        st.dataframe(df, use_container_width=True, height=280)
    evidence_logs = [l for l in logs if l.get("image_path") and os.path.exists(l["image_path"])]
    if evidence_logs:
        st.markdown(f"""<div class="glass-panel">
            <div class="sec-title">{get_translation(lang_code, 'evidence_captures')}</div>
        </div>""", unsafe_allow_html=True)
        ev_cols = st.columns(3)
        for idx, ev in enumerate(evidence_logs[:6]):
            with ev_cols[idx % 3]:
                img = cv2.imread(ev["image_path"])
                if img is not None:
                    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"[{ev['time']}] {ev['reason'][:40]}", use_container_width=True)
    st.markdown(f"""<div class="glass-panel">
        <div class="sec-title">{get_translation(lang_code, 'generate_report')}</div>
    </div>""", unsafe_allow_html=True)
    if st.button(get_translation(lang_code, "generate_pdf"), use_container_width=True, key="gen_pdf"):
        with st.spinner("Building..."):
            pdf = generate_pdf(is_video_upload=is_video_upload, report_lang=st.session_state.report_language, ai_analysis=st.session_state.ai_analysis)
        st.success(get_translation(lang_code, "report_ready"))
        st.download_button(label=get_translation(lang_code, "download_pdf"), data=pdf, file_name=f"ProctorAI_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf", mime="application/pdf", use_container_width=True)

# ============================================================================
# MAIN
# ============================================================================
def main():
    if not st.session_state.logged_in:
        selected_lang = st.sidebar.selectbox(
            get_translation("en", "language"), 
            list(INDIAN_LANGUAGES.keys()), 
            index=0
        )
        st.session_state.language = selected_lang
        landing_page()
    else:
        st.sidebar.markdown("""<div style="text-align:center;padding:24px 0">
            <div style="font-size:28px;font-weight:700;color:#B7950B;letter-spacing:2px;">ProctorAI</div>
            <div style="font-size:11px;color:#A0AEC0;margin-top:8px;letter-spacing:0.15em;text-transform:uppercase">Elite Edition</div>
        </div>""", unsafe_allow_html=True)
        st.sidebar.markdown("---")
        
        # Gemini API Key Configuration
        st.sidebar.markdown(f"""<div style="padding:18px;background:linear-gradient(135deg, rgba(124, 58, 237, 0.2) 0%, rgba(79, 70, 229, 0.2) 100%);border-radius:14px;border:1px solid rgba(124, 58, 237, 0.4);margin-bottom:16px">
            <div style="font-size:13px;letter-spacing:0.1em;color:#A78BFA;text-transform:uppercase;margin-bottom:12px;font-weight:700">{get_translation("en", 'gemini_api')}</div>
        </div>""", unsafe_allow_html=True)
        
        api_key_input = st.sidebar.text_input(
            get_translation("en", "api_key"),
            type="password",
            key="api_key_input",
            help="Get your API key from https://makersuite.google.com/app/apikey"
        )
        
        if api_key_input:
            st.session_state.gemini_api_key = api_key_input
            st.session_state.gemini_configured = True
            st.sidebar.success(get_translation("en", "api_key_saved"))
        
        # AI Feature Toggles
        st.sidebar.markdown(f"""<div style="padding:18px;background:linear-gradient(135deg, rgba(124, 58, 237, 0.15) 0%, rgba(79, 70, 229, 0.15) 100%);border-radius:14px;border:1px solid rgba(124, 58, 237, 0.3);margin-bottom:16px">
            <div style="font-size:13px;letter-spacing:0.1em;color:#A78BFA;text-transform:uppercase;margin-bottom:12px;font-weight:700">{get_translation("en", 'ai_assist')}</div>
        </div>""", unsafe_allow_html=True)
        
        st.session_state.ai_translation_enabled = st.sidebar.checkbox("🌐 " + get_translation("en", "ai_translate"), value=True)
        st.session_state.ai_detection_enabled = st.sidebar.checkbox("🔍 " + get_translation("en", "ai_cheat_detection"), value=True)
        st.session_state.ai_language_detect = st.sidebar.checkbox("🔍 " + get_translation("en", "ai_detect_lang"), value=True)
        
        selected_lang = st.sidebar.selectbox(
            get_translation("en", "language"), 
            list(INDIAN_LANGUAGES.keys()), 
            index=list(INDIAN_LANGUAGES.keys()).index(st.session_state.language) if st.session_state.language in INDIAN_LANGUAGES.keys() else 0
        )
        st.session_state.language = selected_lang
        lang_code = INDIAN_LANGUAGES[selected_lang]
        report_lang_code = st.session_state.get('report_language', 'en')
        report_lang_name = [k for k, v in INDIAN_LANGUAGES.items() if v == report_lang_code]
        report_lang_index = list(INDIAN_LANGUAGES.keys()).index(report_lang_name[0]) if report_lang_name else 0
        selected_report_lang = st.sidebar.selectbox(
            get_translation("en", "report_language"), 
            list(INDIAN_LANGUAGES.keys()), 
            index=report_lang_index
        )
        st.session_state.report_language = INDIAN_LANGUAGES[selected_report_lang]
        if st.sidebar.button(get_translation(lang_code, "logout"), use_container_width=True, key="logout_btn"):
            st.session_state.logged_in = False
            st.session_state.monitoring = False
            st.session_state.current_page = "landing"
            st.rerun()
        st.sidebar.markdown("---")
        s = st.session_state.cheating_score
        clr = "#38A169" if s<35 else "#D69E2E" if s<65 else "#E53E3E"
        st.sidebar.markdown(f"""<div style="padding:18px;background:linear-gradient(135deg, rgba(44, 82, 130, 0.3) 0%, rgba(30, 58, 95, 0.2) 100%);border-radius:14px;border:1px solid var(--border-subtle)">
            <div style="font-size:11px;letter-spacing:0.12em;color:#A0AEC0;text-transform:uppercase;margin-bottom:14px;font-weight:700">{get_translation(lang_code, 'system_info')}</div>
            <div style="display:flex;justify-content:space-between;margin:10px 0;font-size:13px">
                <span style="color:#A0AEC0;font-weight:600">{get_translation(lang_code, 'score')}</span>
                <span style="color:{clr};font-weight:800;font-size:16px">{s:.1f}</span>
            </div>
            <div style="display:flex;justify-content:space-between;margin:10px 0;font-size:13px">
                <span style="color:#A0AEC0;font-weight:600">{get_translation(lang_code, 'events')}</span>
                <span style="color:#F7FAFC;font-weight:700">{len(st.session_state.event_logs)}</span>
            </div>
            <div style="display:flex;justify-content:space-between;margin:10px 0;font-size:13px">
                <span style="color:#A0AEC0;font-weight:600">{get_translation(lang_code, 'status')}</span>
                <span style="color:{'#38A169' if st.session_state.monitoring else '#A0AEC0'};font-weight:700">{get_translation(lang_code, 'live') if st.session_state.monitoring else get_translation(lang_code, 'idle')}</span>
            </div>
        </div>""", unsafe_allow_html=True)
        if st.session_state.current_page == "landing": landing_page()
        elif st.session_state.current_page == "dashboard": dashboard_page()
        elif st.session_state.current_page == "live": live_page()
        elif st.session_state.current_page == "live_monitoring": live_page()
        elif st.session_state.current_page == "live_report": show_report(INDIAN_LANGUAGES.get(st.session_state.language, "en"), False)
        elif st.session_state.current_page == "upload": upload_page()
        elif st.session_state.current_page == "video_report": show_report(INDIAN_LANGUAGES.get(st.session_state.language, "en"), True)

if __name__ == "__main__":
    main()
