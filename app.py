import streamlit as st
import pandas as pd
import plotly.express as px
import os
import html
import re
import time
import joblib
from io import BytesIO
from dotenv import load_dotenv
from google import genai

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
# ==========================================
# PERMANENT NEW CUSTOMER BATCH STORAGE
# ==========================================

import os
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BATCH_STORAGE_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "new_prediction_batches"
)

os.makedirs(BATCH_STORAGE_DIR, exist_ok=True)


def save_prediction_batch(batch_id, file_name, data):

    csv_path = os.path.join(
        BATCH_STORAGE_DIR,
        f"{batch_id}.csv"
    )

    json_path = os.path.join(
        BATCH_STORAGE_DIR,
        f"{batch_id}.json"
    )

    data.to_csv(csv_path, index=False)

    metadata = {
        "batch_id": batch_id,
        "file_name": file_name,
        "created_at": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)


def load_saved_prediction_batches():

    history = []

    if not os.path.exists(BATCH_STORAGE_DIR):
        return history

    for file_name in os.listdir(BATCH_STORAGE_DIR):

        if not file_name.endswith(".json"):
            continue

        json_path = os.path.join(
            BATCH_STORAGE_DIR,
            file_name
        )

        with open(json_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        csv_path = os.path.join(
            BATCH_STORAGE_DIR,
            f"{metadata['batch_id']}.csv"
        )

        if os.path.exists(csv_path):

            batch_df = pd.read_csv(csv_path)

            history.append({
                "batch_id": metadata["batch_id"],
                "file_name": metadata["file_name"],
                "created_at": metadata["created_at"],
                "data": batch_df
            })

    history.sort(
        key=lambda x: x["created_at"],
        reverse=True
    )

    return history

def delete_saved_prediction_batch(batch_id):

    csv_path = os.path.join(
        BATCH_STORAGE_DIR,
        f"{batch_id}.csv"
    )

    json_path = os.path.join(
        BATCH_STORAGE_DIR,
        f"{batch_id}.json"
    )

    # Delete CSV file
    if os.path.exists(csv_path):
        os.remove(csv_path)

    # Delete JSON file
    if os.path.exists(json_path):
        os.remove(json_path)

    # Remove from session history
    st.session_state.new_prediction_history = [
        batch
        for batch in st.session_state.new_prediction_history
        if batch["batch_id"] != batch_id
    ]

# ==========================================
# LOAD SAVED BATCH HISTORY ON APP START
# ==========================================

if "new_prediction_history" not in st.session_state:
    st.session_state.new_prediction_history = (
        load_saved_prediction_batches()
    )


# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "outputs", "customer_risk_predictions.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "customer_churn_model.joblib")
ROBOT_PATH = os.path.join(BASE_DIR, "assets", "gemini_robot.png")

NAVY = "#172554"
BLUE = "#2563EB"
LIGHT_BLUE = "#93C5FD"
TEAL = "#0D9488"
RED = "#EF4444"
GREEN = "#10B981"
MUTED = "#64748B"

# =====================================================
# 2. GEMINI CONFIGURATION
# =====================================================

load_dotenv(os.path.join(BASE_DIR, ".env"))

try:
    GEMINI_API_KEY = st.secrets.get(
        "GEMINI_API_KEY",
        os.getenv("GEMINI_API_KEY")
    )
except Exception:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

gemini_client = None

if GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception:
        gemini_client = None

# =====================================================
# 3. LOAD DATA AND MODEL
# =====================================================


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)

    required = [
        "customerID",
        "Churn",
        "Churn_Risk",
        "Churn_Probability",
        "Predicted_Churn",
        "Dataset_Split"
    ]

    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data["Churn_Probability"] = pd.to_numeric(
        data["Churn_Probability"], errors="coerce"
    ).fillna(0)

    data["Predicted_Churn"] = pd.to_numeric(
        data["Predicted_Churn"], errors="coerce"
    ).fillna(0).astype(int)

    data["Churn_Risk"] = (
        data["Churn_Risk"].fillna("Low").astype(str)
    )

    data["Dataset_Split"] = (
        data["Dataset_Split"].fillna("").astype(str).str.strip()
    )

    if not data["Dataset_Split"].isin(["Train", "Test"]).all():
        raise ValueError("Dataset_Split contains invalid values.")

    return data


@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    threshold = float(artifact.get("threshold", 0.3))
    features = list(pipeline.named_steps["preprocessor"].feature_names_in_)
    return pipeline, threshold, features


try:
    df = load_data()
    model_pipeline, model_threshold, model_features = load_model()
except Exception as exc:
    st.error(f"Application loading error: {exc}")
    st.stop()

# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def get_actual_churn(data):
    return (
        data["Churn"].astype(str).str.strip().str.lower().eq("yes")
    )


def get_customer(customer_id):
    rows = df[df["customerID"].astype(str) == str(customer_id)]
    return None if rows.empty else rows.iloc[0]


def safe_value(row, *columns, default="N/A"):
    for column in columns:
        if column in row.index:
            value = row[column]
            if pd.notna(value):
                return value
    return default


def generate_fallback_explanation(customer):
    tenure = safe_value(customer, "tenure", default=0)
    contract = safe_value(customer, "Contract")
    payment = safe_value(customer, "PaymentMethod")
    risk = str(safe_value(customer, "Churn_Risk", default="Low"))
    probability = float(safe_value(customer, "Churn_Probability", default=0))

    indicators = []
    try:
        if float(tenure) < 12:
            indicators.append("The customer has a short tenure.")
    except (TypeError, ValueError):
        pass
    if contract == "Month-to-month":
        indicators.append("The customer uses a month-to-month contract.")
    if payment == "Electronic check":
        indicators.append("The customer uses electronic check payment.")
    if not indicators:
        indicators.append(
            "Review customer usage, service experience and billing history."
        )

    if risk.lower() == "high":
        strategies = [
            "Contact the customer through a personalized retention call.",
            "Offer a suitable long-term contract benefit.",
            "Review pricing and service concerns.",
            "Provide relevant loyalty benefits.",
            "Follow up after the retention offer."
        ]
        priority = "Immediate Attention"
    else:
        strategies = [
            "Maintain regular customer engagement.",
            "Share relevant service upgrades.",
            "Monitor customer satisfaction.",
            "Offer loyalty benefits when appropriate.",
            "Review the customer's risk periodically."
        ]
        priority = "Regular Monitoring"

    return {
        "risk_interpretation": (
            f"The model identifies this customer as {risk} Risk with a "
            f"predicted churn probability of {probability:.2f}%. "
            "This is a prediction, not confirmation that the customer will leave."
        ),
        "possible_indicators": indicators,
        "retention_strategies": strategies,
        "action_plan": [
            "Review the customer profile and service usage.",
            "Contact the customer with a personalized message.",
            "Offer a suitable retention solution.",
            "Monitor the customer's response."
        ],
        "monitoring_suggestions": [
            "Monitor customer satisfaction.",
            "Review monthly billing changes.",
            "Track service complaints and engagement."
        ],
        "priority": priority,
        "ai_status": "Fallback Analysis"
    }






def generate_gemini_analysis(customer, selected_customer, predicted_label,
                             probability, risk, contract, tenure, internet,
                             monthly, total, payment, gender, senior,
                             partner, dependents):

    if gemini_client is None:
        return None, "Gemini API key is not configured."
    # Extract additional customer service features

    online_security = customer.get("OnlineSecurity", "Not available")
    tech_support = customer.get("TechSupport", "Not available")
    online_backup = customer.get("OnlineBackup", "Not available")
    device_protection = customer.get("DeviceProtection", "Not available")
    streaming_tv = customer.get("StreamingTV", "Not available")
    streaming_movies = customer.get("StreamingMovies", "Not available")
    paperless_billing = customer.get("PaperlessBilling", "Not available")
    phone_service = customer.get("PhoneService", "Not available")
    multiple_lines = customer.get("MultipleLines", "Not available")

    prompt = f"""
You are a professional Customer Churn and Retention Analyst.

Analyze the customer using ONLY the data provided below.

CUSTOMER INFORMATION:

Customer ID: {selected_customer}
Predicted Churn: {predicted_label}
Churn Probability: {probability}%
Customer Risk: {risk}
Contract: {contract}
Tenure: {tenure} months
Internet Service: {internet}
Monthly Charges: ${monthly}
Total Charges: ${total}
Payment Method: {payment}
Gender: {gender}
Senior Citizen: {senior}
Partner: {partner}
Dependents: {dependents}
Online Security: {online_security}
Tech Support: {tech_support}
Online Backup: {online_backup}
Device Protection: {device_protection}
Streaming TV: {streaming_tv}
Streaming Movies: {streaming_movies}
Paperless Billing: {paperless_billing}
Phone Service: {phone_service}
Multiple Lines: {multiple_lines}

IMPORTANT ANALYSIS RULES:

1. Treat churn probability as a model prediction, not confirmed churn.
2. Do not assume customer complaints, dissatisfaction, billing disputes,
   service issues, or support tickets unless provided.
3. Do not make assumptions based on gender, age, senior citizen status,
   partner status, or dependents.
4. Explain possible churn indicators using only relevant customer data.
5. Present discounts and special offers as suggestions,
   not as confirmed company policies.
6. Avoid repeating generic suggestions without explaining their relevance.
7. Never invent customer information or usage patterns.

PROVIDE THE FOLLOWING SECTIONS:

1. Customer Risk Interpretation
   - Explain the predicted risk and probability.
   - Mention relevant customer details.

2. Possible Churn Indicators
   - Identify relevant risk factors.
   - Explain why each factor may matter.
   - Do not make unsupported assumptions.

3. Retention Strategies
   - Provide five practical, customer-specific suggestions.
   - Include possible actions related to pricing, contracts,
     payment methods, or services where relevant.

4. Recommended Action Plan
   - Provide four clear, sequential steps.
   - Make the steps practical and actionable.

5. Monitoring Suggestions
   - Provide three relevant monitoring suggestions.
   - Clearly distinguish available data from information
     that needs to be collected.

6. Priority
   - High, Medium, or Low.
   - Explain the reason briefly.

OUTPUT REQUIREMENTS:

- Use simple professional English.
- Use clear headings and bullet points.
- Keep the response concise and practical.
- Personalize the analysis using customer data.
- Do not use demographic stereotypes.
- Do not claim that a suggested action will definitely
  prevent customer churn.
"""

    last_error = None

    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash"
    ]

    for model_name in models_to_try:

        try:
            print(f"Trying Gemini Model: {model_name}")

            response = gemini_client.models.generate_content(
                model=model_name,
                contents=prompt
            )

            answer = response.text

            if answer and answer.strip():
                print(f"Success with: {model_name}")
                return answer, None

            last_error = f"{model_name} returned an empty response."

        except Exception as exc:

            last_error = str(exc)

            print(f"{model_name} failed: {last_error}")
            print("Switching to the next Gemini model...")

            continue

    return None, last_error or "Gemini analysis could not be generated."

def create_customer_pdf(result, selected_customer, probability, risk):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CustomTitle", parent=styles["Title"], alignment=TA_CENTER,
        textColor=colors.HexColor("#1E3A8A"), fontSize=20, spaceAfter=15
    )
    heading_style = ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"],
        textColor=colors.HexColor("#1D4ED8"), spaceBefore=12, spaceAfter=7
    )
    elements = [
        Paragraph("Customer Churn Analysis Report", title_style),
        Paragraph(f"Customer ID: {html.escape(str(selected_customer))}", styles["BodyText"]),
        Paragraph(f"Predicted Risk: {html.escape(str(risk))}", styles["BodyText"]),
        Paragraph(f"Churn Probability: {probability:.2f}%", styles["BodyText"]),
        Spacer(1, 15)
    ]

    if isinstance(result, dict):
        sections = [
            ("Risk Interpretation", "risk_interpretation"),
            ("Possible Churn Indicators", "possible_indicators"),
            ("Retention Strategies", "retention_strategies"),
            ("Action Plan", "action_plan"),
            ("Monitoring Suggestions", "monitoring_suggestions"),
            ("Priority", "priority")
        ]
        for heading, key in sections:
            elements.append(Paragraph(heading, heading_style))
            value = result.get(key, "Not available")
            values = value if isinstance(value, list) else [value]
            for item in values:
                elements.append(
                    Paragraph("• " + html.escape(str(item)), styles["BodyText"])
                )
    else:
        elements.append(Paragraph("Gemini AI Analysis", heading_style))
        for line in str(result).splitlines():
            if line.strip():
                elements.append(Paragraph(html.escape(line), styles["BodyText"]))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


# =====================================================
# 5. PREMIUM THEME + ORIGINAL CSS
# =====================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#F8FAFC 0%,#EEF2FF 55%,#F0F9FF 100%);
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}
#MainMenu, footer {visibility:hidden;}

section[data-testid="stSidebar"] {
    background: #14264A !important;

    min-width: 280px !important;
    max-width: 280px !important;
    border-right: 1px solid #263D68 !important;
}
section[data-testid="stSidebar"] > div {
    background: #14264A !important;
}
section[data-testid="stSidebar"] > div:first-child {padding-top:1.5rem;}
section[data-testid="stSidebar"] * {color:#E2E8F0;}
.sidebar-brand {
    display:flex; align-items:center; gap:12px;
    padding:12px 5px 28px 12px; border-left:4px solid #60A5FA;
}
.sidebar-logo {font-size:34px;}
.sidebar-brand-title {
    color:#FFFFFF !important; font-size:18px; font-weight:800; line-height:1.3;
}
.sidebar-brand-subtitle {color:#B8C9E8 !important;font-size:12px;margin-top:5px;}
.sidebar-menu-title {
    color:#91A9D1; font-size:11px; font-weight:800;
    letter-spacing:1.5px; margin:8px 0 12px 5px;
}
section[data-testid="stSidebar"] div.stButton {margin-bottom:7px;}
section[data-testid="stSidebar"] div.stButton > button {
    min-height:47px !important; border-radius:11px !important;
    font-size:14px !important; font-weight:650 !important;
    border:1px solid transparent !important; text-align:left;
    transition:all .25s ease;
}
section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"] {
    background:#20375F !important;color:#EAF2FF !important;
}
section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"] p {
    color:#EAF2FF !important;
}
section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"]:hover {
    background:#34558A !important;border-color:#638BCB !important;
    transform:translateX(3px);
}
section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"]:hover p {
    color:#FFFFFF !important;
}
section[data-testid="stSidebar"] button[data-testid="baseButton-primary"] {
    background:linear-gradient(110deg,#7739E9,#5265E9) !important;
    color:white !important;box-shadow:0 4px 12px rgba(99,70,220,.3) !important;
}
section[data-testid="stSidebar"] button[data-testid="baseButton-primary"] p {
    color:white !important;
}
section[data-testid="stSidebar"] hr {border-color:#344B70 !important;}

.sidebar-promo {
    position:relative;overflow:hidden;height:180px;margin-top:65px;
    border-radius:16px;background:linear-gradient(145deg,#E2ECFF,#D9DFFF);
    text-align:center;padding-top:15px;color:#172554;
}
.sidebar-rocket {font-size:40px;margin-bottom:8px;position:relative;z-index:3;}
.sidebar-promo-text {font-size:15px;font-weight:800;line-height:1.5;position:relative;z-index:3;color:#172554;}
.sidebar-wave-one {
    position:absolute;bottom:-28px;left:-15%;width:130%;height:75px;
    background:linear-gradient(100deg,#7435E9,#9B70F4);
    border-radius:48% 52% 0 0;transform:rotate(-5deg);
}
.sidebar-wave-two {
    position:absolute;bottom:-38px;right:-30%;width:130%;height:75px;
    background:linear-gradient(100deg,#78B9FF,#A5D2FF);
    border-radius:50% 50% 0 0;transform:rotate(7deg);
}

.hero-container {
    background:linear-gradient(110deg,#172554,#1D4ED8,#2563EB);
    padding:30px 32px;border-radius:20px;margin-bottom:25px;
    box-shadow:0 12px 30px rgba(30,64,175,.18);
    position:relative;overflow:hidden;
}
.hero-container:after {
    content:"";position:absolute;width:220px;height:220px;border-radius:50%;
    background:rgba(255,255,255,.07);right:45px;top:-110px;
}
.hero-title {font-size:30px;font-weight:850;color:#FFFFFF;letter-spacing:-.7px;}
.hero-subtitle {font-size:14px;color:#DBEAFE;margin-top:8px;}
.hero-tag {
    display:inline-block;background:rgba(255,255,255,.14);color:#FFFFFF;
    border:1px solid rgba(255,255,255,.2);padding:6px 12px;
    border-radius:30px;font-size:11px;margin-bottom:12px;letter-spacing:1px;
}
h1,h2,h3 {color:#172554 !important;font-weight:750 !important;}
.section-subtitle {color:#64748B;font-size:14px;margin-top:-10px;margin-bottom:18px;}

[data-testid="stMetric"] {
    background:linear-gradient(145deg,#FFFFFF,#F8FAFC);
    padding:22px 20px;border-radius:17px;border:1px solid #E2E8F0;
    border-top:4px solid #2563EB;min-height:115px;
    box-shadow:0 7px 22px rgba(30,64,175,.06);transition:all .3s ease;
}
[data-testid="stMetric"]:hover {
    transform:translateY(-5px);box-shadow:0 14px 28px rgba(30,64,175,.13);
}
[data-testid="stMetricLabel"] {color:#64748B !important;font-size:13px;font-weight:650;}
[data-testid="stMetricValue"] {color:#172554 !important;font-size:28px;font-weight:850;}
.info-note {
    background:linear-gradient(100deg,#EFF6FF,#F8FAFC);
    border-left:4px solid #2563EB;border-radius:11px;padding:15px 19px;
    color:#1E3A8A;font-size:13px;line-height:1.7;margin:18px 0 25px;
    box-shadow:0 4px 12px rgba(37,99,235,.04);
}
[data-testid="stPlotlyChart"] {
    background:#FFFFFF;border:1px solid #E2E8F0;border-radius:18px;
    padding:12px;box-shadow:0 8px 25px rgba(30,64,175,.06);
    transition:all .3s ease;
}
[data-testid="stPlotlyChart"]:hover {
    transform:translateY(-3px);box-shadow:0 13px 28px rgba(30,64,175,.11);
}
.stButton button {border-radius:10px;font-weight:650;}
.stAlert {border-radius:12px;}
@keyframes fadeUp {
    from {opacity:0;transform:translateY(12px);}
    to {opacity:1;transform:translateY(0);}
}
.main-content {animation:fadeUp .5s ease-out;}

/* Gemini AI page: original profile, hero and action styles */
.gemini-header {display:flex;align-items:center;justify-content:space-between;margin-bottom:15px;gap:12px;flex-wrap:wrap;}
.gemini-title {font-size:30px;font-weight:800;color:#111827;}
.gemini-subtitle {color:#475569;font-size:14px;}
.gemini-badge {background:#F1F0FF;color:#3730A3;border:1px solid #DDD6FE;padding:10px 18px;border-radius:25px;font-weight:600;font-size:13px;}
.gemini-hero {
    background:linear-gradient(110deg,#D9EEFF,#EEF0FF,#E9DFFF);
    border:1px solid #D9E2FF;border-radius:20px;padding:25px;min-height:205px;
    display:flex;flex-direction:column;justify-content:center;
}
.gemini-hero h1 {color:#111827 !important;font-size:30px;margin-bottom:10px;}
.gemini-hero p {color:#334155;font-size:16px;}
.gemini-feature {display:inline-block;background:rgba(255,255,255,.8);color:#27345C;padding:9px 13px;margin:5px 5px 0 0;border-radius:25px;font-size:13px;font-weight:600;}
.gemini-section-title {font-size:19px;font-weight:750;color:#172554;margin-top:12px;margin-bottom:8px;}
.gemini-profile-card {background:#FFFFFF;border:1px solid #E2E8F0;border-radius:13px;padding:15px;min-height:145px;box-shadow:0 2px 8px rgba(15,23,42,.04);}
.gemini-profile-title {color:#3730A3;font-weight:700;font-size:15px;margin-bottom:12px;}
.gemini-profile-line {color:#1E293B;font-size:13px;margin:7px 0;}
.gemini-action {background:linear-gradient(110deg,#E0ECFF,#EDE9FE);border:1px solid #DDE5FF;border-radius:16px;padding:18px;margin-top:15px;}
/* Gemini action button only */
.gemini-generate-button div.stButton > button {
    background:linear-gradient(100deg,#6D28D9,#4F46E5) !important;
    color:white !important;border:none;border-radius:12px;font-weight:650;min-height:48px;
}
.gemini-generate-button div.stButton > button:hover {
    background:linear-gradient(100deg,#5B21B6,#4338CA) !important;color:white !important;
}

/* AI insight card styling */
.ai-report-header {
    background:linear-gradient(110deg,#14264A,#4338CA);
    padding:25px;border-radius:18px;margin-bottom:18px;
}
.ai-report-header h2 {color:#FFFFFF !important;margin:0;}
.ai-report-header p {color:#DBEAFE;margin:8px 0 0;}
.ai-risk-strip {
    background:#F8FAFC;border:1px solid #E2E8F0;border-radius:14px;
    padding:16px;margin-bottom:15px;overflow:hidden;
}
.ai-risk-label {color:#334155;font-weight:700;font-size:13px;letter-spacing:.5px;}
.ai-risk-badge {float:right;color:white;padding:6px 16px;border-radius:20px;font-weight:700;font-size:12px;}
.ai-insight-heading {padding:14px;border-radius:10px;margin-bottom:12px;}
.ai-insight-heading h3 {font-size:18px !important;margin:0;color:#172554 !important;}
.ai-action-step {
    display:flex;gap:14px;align-items:flex-start;padding:12px;margin-bottom:8px;
    background:#ECFDF5;border-radius:10px;border-left:4px solid #059669;
}
.ai-step-number {
    background:#059669;color:white;min-width:30px;height:30px;border-radius:50%;
    display:flex;align-items:center;justify-content:center;font-weight:700;
}
.ai-step-text {color:#14532D;padding-top:5px;font-weight:500;}
.ai-report-footer {
    background:linear-gradient(110deg,#EEF2FF,#EDE9FE);border:1px solid #C7D2FE;
    padding:18px;border-radius:14px;text-align:center;margin-top:20px;
}
.ai-report-footer h4 {color:#3730A3 !important;margin:0;}
.ai-report-footer p {color:#475569;margin:6px 0 0;}

@media (max-width:768px) {
    .hero-title {font-size:23px;}
    .hero-container {padding:23px;}
    [data-testid="stMetric"] {padding:15px;}
    .gemini-title {font-size:24px;}
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("""
<div class="sidebar-brand">
    <div class="sidebar-logo">📊</div>
    <div>
        <div class="sidebar-brand-title">Customer<br>Churn Intelligence</div>
        <div class="sidebar-brand-subtitle">AI-Powered Insights</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(
    '<div class="sidebar-menu-title">MAIN MENU</div>',
    unsafe_allow_html=True
)

pages = {
    "Home": "🏠",
    "Customers": "👥",
    "Gemini AI": "✨",
    "Analytics": "📊",
    "Retention": "💡",
    "New Prediction": "🔮"
}
if "page" not in st.session_state:
    st.session_state.page = "Home"

if st.session_state.page not in pages:
    st.session_state.page = "Home"

for page_name, page_icon in pages.items():
    if st.sidebar.button(
        f"{page_icon}    {page_name}",
        key=f"menu_{page_name}",
        use_container_width=True,
        type="primary" if st.session_state.page == page_name else "secondary"
    ):
        st.session_state.page = page_name
        st.rerun()
# ------------------------------------------
# RESET SCROLL POSITION WHEN PAGE CHANGES
# ------------------------------------------

# ------------------------------------------
# RESET SCROLL POSITION WHEN PAGE CHANGES
# ------------------------------------------

if "previous_page" not in st.session_state:
    st.session_state.previous_page = st.session_state.page

if "scroll_reset_id" not in st.session_state:
    st.session_state.scroll_reset_id = 0

if st.session_state.page != st.session_state.previous_page:

    st.session_state.scroll_reset_id += 1
    scroll_id = st.session_state.scroll_reset_id

    scroll_script = """
        <!-- scroll-reset-__SCROLL_ID__ -->
        <script>
            (function () {
                const RESET_ID = __SCROLL_ID__;
                let stopped = false;
                let timers = [];
                let observer = null;

                function getParentWindow() {
                    try {
                        if (window.parent && window.parent !== window && window.parent.document) {
                            return window.parent;
                        }
                    } catch (err) {}
                    return window;
                }

                const parentWin = getParentWindow();
                let doc;

                try {
                    doc = parentWin.document;
                } catch (err) {
                    return;
                }

                function isInsideSidebar(el) {
                    try {
                        return !!(
                            el &&
                            el.closest &&
                            el.closest('[data-testid="stSidebar"]')
                        );
                    } catch (err) {
                        return false;
                    }
                }

                function scrollElementToTop(el) {
                    if (!el || isInsideSidebar(el)) return;

                    try {
                        if (typeof el.scrollTo === "function") {
                            el.scrollTo({
                                top: 0,
                                left: 0,
                                behavior: "instant"
                            });
                        }
                    } catch (err) {}

                    try {
                        el.scrollTop = 0;
                    } catch (err) {}
                }

                function resetMainScroll() {
                    if (stopped) return;

                    const selectors = [
                        '[data-testid="stMain"]',
                        'section.main',
                        '[data-testid="stAppViewContainer"]',
                        '[data-testid="stApp"]',
                        'main'
                    ];

                    selectors.forEach((selector) => {
                        doc.querySelectorAll(selector).forEach((el) => {
                            scrollElementToTop(el);
                        });
                    });

                    const contentTargets = doc.querySelectorAll(
                        '[data-testid="stMainBlockContainer"], [data-testid="stAppViewBlockContainer"], .block-container'
                    );

                    contentTargets.forEach((target) => {
                        let el = target;

                        while (
                            el &&
                            el !== doc.body &&
                            el !== doc.documentElement
                        ) {
                            if (!isInsideSidebar(el)) {
                                try {
                                    const style = parentWin.getComputedStyle(el);
                                    const overflowY = style.overflowY;

                                    if (
                                        el.scrollTop > 0 ||
                                        (
                                            el.scrollHeight > el.clientHeight &&
                                            (
                                                overflowY === "auto" ||
                                                overflowY === "scroll" ||
                                                overflowY === "overlay"
                                            )
                                        )
                                    ) {
                                        scrollElementToTop(el);
                                    }
                                } catch (err) {}
                            }

                            el = el.parentElement;
                        }
                    });

                    scrollElementToTop(doc.scrollingElement);
                    scrollElementToTop(doc.documentElement);
                    scrollElementToTop(doc.body);

                    try {
                        parentWin.scrollTo({
                            top: 0,
                            left: 0,
                            behavior: "instant"
                        });
                    } catch (err) {
                        try {
                            parentWin.scrollTo(0, 0);
                        } catch (err2) {}
                    }
                }

                function cleanup() {
                    stopped = true;

                    timers.forEach((id) => clearTimeout(id));
                    timers = [];

                    if (observer) {
                        observer.disconnect();
                        observer = null;
                    }

                    ["wheel", "touchmove", "pointerdown", "keydown"].forEach((evt) => {
                        try {
                            parentWin.removeEventListener(
                                evt,
                                cleanup,
                                true
                            );
                        } catch (err) {}
                    });
                }

                ["wheel", "touchmove", "pointerdown", "keydown"].forEach((evt) => {
                    try {
                        parentWin.addEventListener(
                            evt,
                            cleanup,
                            {
                                passive: true,
                                capture: true
                            }
                        );
                    } catch (err) {}
                });

                resetMainScroll();

                if (
                    typeof parentWin.requestAnimationFrame === "function"
                ) {
                    parentWin.requestAnimationFrame(() => {
                        resetMainScroll();
                        parentWin.requestAnimationFrame(resetMainScroll);
                    });
                }

                [50, 150, 350, 650, 1100].forEach((delay) => {
                    timers.push(
                        setTimeout(resetMainScroll, delay)
                    );
                });

                const observeTarget =
                    doc.querySelector('[data-testid="stMain"]') ||
                    doc.querySelector('section.main') ||
                    doc.querySelector('[data-testid="stAppViewContainer"]') ||
                    doc.body;

                if (
                    observeTarget &&
                    typeof MutationObserver !== "undefined"
                ) {
                    observer = new MutationObserver(() => {
                        resetMainScroll();
                    });

                    observer.observe(observeTarget, {
                        childList: true,
                        subtree: true
                    });
                }

                timers.push(setTimeout(cleanup, 1500));

            })();
        </script>
    """.replace("__SCROLL_ID__", str(scroll_id))

    st.components.v1.html(scroll_script, height=0)

    st.session_state.previous_page = st.session_state.page

# =====================================================
# 7. MAIN HERO HEADER
# =====================================================

st.markdown("""
<div class="hero-container">
    <div class="hero-tag">AI POWERED ANALYTICS</div>
    <div class="hero-title">Customer Churn Intelligence</div>
    <div class="hero-subtitle">
        Analyze customer churn, identify high-risk customers, and explore ways to improve customer retention.
    </div>
</div>
""", unsafe_allow_html=True)

# =====================================================
# 8. HOME DASHBOARD
# =====================================================

if st.session_state.page == "Home":
    st.markdown('<div class="main-content">', unsafe_allow_html=True)
    st.title("🏠 Overview Dashboard")
    st.markdown(
        '<div class="section-subtitle">A summary of customer data, historical churn activity, and predicted risk.</div>',
        unsafe_allow_html=True
    )

    total_customers = len(df)
    actual_churn = get_actual_churn(df)
    actual_churn_count = int(actual_churn.sum())
    actual_churn_rate = actual_churn_count / total_customers * 100 if total_customers else 0
    predicted_churned = int((df["Predicted_Churn"] == 1).sum())
    predicted_churn_rate = predicted_churned / total_customers * 100 if total_customers else 0
    predicted_high_risk = int(df["Churn_Risk"].str.lower().eq("high").sum())
    low_risk = int(df["Churn_Risk"].str.lower().eq("low").sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("👥 Total Customers", f"{total_customers:,}")
    with k2:
        st.metric("📌 Actual Churn", f"{actual_churn_count:,}")
    with k3:
        st.metric("📉 Actual Churn Rate", f"{actual_churn_rate:.2f}%")
    with k4:
        st.metric("🚨 Predicted High Risk", f"{predicted_high_risk:,}")

    st.markdown(
        '<div class="info-note"><b>Important:</b> Actual Churn represents historical outcomes in the dataset. Predicted Churn and Risk represent the machine learning model output.</div>',
        unsafe_allow_html=True
    )

    st.markdown("## 📊 Customer Insights")
    st.markdown(
        '<div class="section-subtitle">View model predictions and customer risk segments.</div>',
        unsafe_allow_html=True
    )
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        predicted_counts = pd.DataFrame({
            "Prediction": ["Predicted Churn", "Not Predicted"],
            "Customers": [predicted_churned, total_customers - predicted_churned]
        })
        fig = px.pie(
            predicted_counts, names="Prediction", values="Customers",
            hole=0.72, color="Prediction",
            color_discrete_map={"Predicted Churn": BLUE, "Not Predicted": LIGHT_BLUE}
        )
        fig.update_traces(
            textinfo="percent+label", textfont=dict(size=13, color=NAVY),
            marker=dict(line=dict(color="#FFFFFF", width=4)),
            hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Percentage: %{percent}<extra></extra>"
        )
        fig.update_layout(
            title=dict(text="Predicted Churn Distribution", font=dict(size=19, color=NAVY), x=.05),
            height=390, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Arial", color=NAVY),
            legend=dict(title="", orientation="h", y=-.08, x=.5, xanchor="center"),
            margin=dict(t=65, b=45, l=20, r=20),
            annotations=[dict(
                text=f"<b>{total_customers:,}</b><br><span style='font-size:12px'>Customers</span>",
                x=.5, y=.5, showarrow=False, font=dict(size=21, color=NAVY)
            )]
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with chart_col2:
        risk_counts = pd.DataFrame({
            "Risk": ["High", "Low"],
            "Customers": [predicted_high_risk, low_risk]
        })
        risk_counts["Share"] = risk_counts["Customers"] / total_customers * 100 if total_customers else 0
        fig = px.bar(
            risk_counts, x="Risk", y="Customers", color="Risk", text="Customers",
            color_discrete_map={"High": RED, "Low": TEAL}, custom_data=["Share"]
        )
        fig.update_traces(
            texttemplate="%{y:,}<br>%{customdata[0]:.1f}%", textposition="outside",
            textfont=dict(size=13, color=NAVY), marker_line_width=0,
            hovertemplate="<b>%{x} Risk</b><br>Customers: %{y:,}<br>Share: %{customdata[0]:.1f}%<extra></extra>"
        )
        fig.update_layout(
            title=dict(text="Predicted Customer Risk", font=dict(size=19, color=NAVY), x=.05),
            height=390, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Arial", color=NAVY), showlegend=False,
            xaxis=dict(title="Risk Category", showgrid=False, tickfont=dict(size=13, color=NAVY)),
            yaxis=dict(title="Number of Customers", showgrid=True, gridcolor="#E2E8F0", zeroline=False, rangemode="tozero"),
            margin=dict(t=65, b=45, l=45, r=25), bargap=.55
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    a, b = st.columns(2)
    a.metric("Predicted Churn Customers", f"{predicted_churned:,}")
    b.metric("Predicted Churn Rate", f"{predicted_churn_rate:.2f}%")

 	
    st.markdown("</div>", unsafe_allow_html=True)

# =====================================================
# 9. CUSTOMERS PAGE
# =====================================================

elif st.session_state.page == "Customers":

    st.title("👥 Customer Risk Analysis")
    st.caption("Search, filter and analyze individual customer predictions.")

    # ------------------------------------------
    # CUSTOMER SOURCE SELECTION
    # ------------------------------------------

    selected_source = st.radio(
        "Select Customer Source",
        ["Original Customers", "New Uploaded Customers"],
        horizontal=True,
        key="customers_source"
    )

    # ------------------------------------------
    # SELECT CUSTOMER DATA
    # ------------------------------------------

    if selected_source == "Original Customers":

        customers_df = df.copy()

        st.info("Showing original historical customers.")

    else:

        customer_history = st.session_state.get(
            "new_prediction_history", []
        )

        if not customer_history:
            st.warning(
                "No new customer uploads available. "
                "Please upload customers from the New Prediction page first."
            )
            st.stop()

        batch_options = {
            f"{batch['file_name']} | {batch['batch_id']}": batch
            for batch in customer_history
        }

        selected_batch_label = st.selectbox(
            "Select Upload Batch",
            list(batch_options.keys()),
            key="customers_new_batch"
        )

        selected_batch = batch_options[selected_batch_label]

        customers_df = selected_batch["data"].copy()

        st.info(
            f"Showing new uploaded customers | Batch: {selected_batch['batch_id']}"
        )

    # ------------------------------------------
    # SEARCH AND FILTER
    # ------------------------------------------

    c1, c2 = st.columns(2)

    with c1:
        search_id = st.text_input(
            "Search Customer ID",
            placeholder="Enter Customer ID",
            key="customers_search_id"
        )

    with c2:
        risk_filter = st.selectbox(
            "Filter by Risk",
            ["All", "High", "Low"],
            key="customers_risk_filter"
        )

    filtered_df = customers_df.copy()

    if search_id:
        filtered_df = filtered_df[
            filtered_df["customerID"].astype(str).str.contains(
                search_id,
                case=False,
                na=False
            )
        ]

    if risk_filter != "All" and "Churn_Risk" in filtered_df.columns:
        filtered_df = filtered_df[
            filtered_df["Churn_Risk"].astype(str).str.lower()
            == risk_filter.lower()
        ]

    # ------------------------------------------
    # CUSTOMER TABLE
    # ------------------------------------------

    st.write(f"Customers found: {len(filtered_df):,}")

    display_columns = [
        col for col in [
            "customerID",
            "gender",
            "tenure",
            "Contract",
            "MonthlyCharges",
            "Churn",
            "Churn_Probability",
            "Churn_Risk"
        ]
        if col in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True,
        hide_index=True
    )

    # ------------------------------------------
    # INDIVIDUAL CUSTOMER PROFILE
    # ------------------------------------------

    st.subheader("👤 Individual Customer Profile")

    if not filtered_df.empty:

        selected_id = st.selectbox(
            "Select Customer",
            filtered_df["customerID"].astype(str).tolist(),
            key="customer_detail_select"
        )

        if selected_source == "Original Customers":

            customer = get_customer(selected_id)

            if customer is not None:
                customer = customer.to_dict() if hasattr(customer, "to_dict") else customer

        else:

            selected_row = filtered_df[
                filtered_df["customerID"].astype(str) == selected_id
            ]

            customer = selected_row.iloc[0].to_dict()

        if customer is not None:

            # SAFE VALUE CONVERSION

            def customer_number(value, default=0):
                try:
                    number = pd.to_numeric(value, errors="coerce")
                    return default if pd.isna(number) else float(number)
                except (TypeError, ValueError):
                    return default

            # CUSTOMER KPI CARDS

            st.markdown("### 📊 Customer Overview")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Customer ID",
                str(customer.get("customerID", "N/A"))
            )

            c2.metric(
                "Churn Risk",
                str(customer.get("Churn_Risk", "N/A"))
            )

            c3.metric(
                "Churn Probability",
                f"{customer_number(customer.get('Churn_Probability', 0)):.2f}%"
            )

            c4.metric(
                "Tenure",
                f"{customer.get('tenure', 'N/A')} Months"
            )

            st.divider()

            # RISK STATUS

            risk = str(customer.get("Churn_Risk", "Unknown"))

            st.markdown("### 🎯 Risk Assessment")

            if risk.lower() == "low":

                st.success(
                    "🟢 Low Risk - Customer is unlikely to churn."
                )

            elif risk.lower() == "medium":

                st.warning(
                    "🟡 Medium Risk - Customer needs attention."
                )

            elif risk.lower() == "high":

                st.error(
                    "🔴 High Risk - Immediate retention action recommended."
                )

            else:

                st.info("Risk information is not available.")

            # CUSTOMER DETAILS

            st.markdown("### 📋 Customer Information")

            details = {
                "Gender": customer.get("gender", "N/A"),
                "Senior Citizen": customer.get("SeniorCitizen", "N/A"),
                "Partner": customer.get("Partner", "N/A"),
                "Dependents": customer.get("Dependents", "N/A"),
                "Phone Service": customer.get("PhoneService", "N/A"),
                "Multiple Lines": customer.get("MultipleLines", "N/A"),
                "Internet Service": customer.get("InternetService", "N/A"),
                "Online Security": customer.get("OnlineSecurity", "N/A"),
                "Online Backup": customer.get("OnlineBackup", "N/A"),
                "Device Protection": customer.get("DeviceProtection", "N/A"),
                "Tech Support": customer.get("TechSupport", "N/A"),
                "Streaming TV": customer.get("StreamingTV", "N/A"),
                "Streaming Movies": customer.get("StreamingMovies", "N/A"),
                "Contract": customer.get("Contract", "N/A"),
                "Paperless Billing": customer.get("PaperlessBilling", "N/A"),
                "Payment Method": customer.get("PaymentMethod", "N/A"),
                "Monthly Charges": f"${customer_number(customer.get('MonthlyCharges', 0)):.2f}",
                "Total Charges": f"${customer_number(customer.get('TotalCharges', 0)):.2f}",
                "Actual Churn": customer.get("Churn", "Not Available"),
                "Predicted Churn": (
                    "Yes"
                    if customer_number(customer.get("Predicted_Churn", 0)) == 1
                    else "No"
                )
            }

            details_df = pd.DataFrame(
                list(details.items()),
                columns=["Customer Attribute", "Details"]
            )

            st.dataframe(
                details_df,
                use_container_width=True,
                hide_index=True
            )

    else:

        st.warning("No customers found.")

# =====================================================
# 10. GEMINI AI PAGE
# =====================================================

elif st.session_state.page == "Gemini AI":
    st.markdown("""
    <div class="gemini-header">
        <div>
            <div class="gemini-title">✨ Gemini AI Assistant</div>
            <div class="gemini-subtitle">Your intelligent Customer Churn &amp; Retention Advisor</div>
        </div>
        <div class="gemini-badge">🌐 Powered by Google Gemini</div>
    </div>
    """, unsafe_allow_html=True)

    hero_col1, hero_col2 = st.columns([1, 1.65], gap="medium")
    with hero_col1:
        if os.path.exists(ROBOT_PATH):
            st.image(ROBOT_PATH, use_container_width=True)
        else:
            st.markdown(
                '<div class="gemini-hero" style="text-align:center;font-size:64px;">🤖</div>',
                unsafe_allow_html=True
            )
    with hero_col2:
        st.markdown("""
        <div class="gemini-hero">
            <h1>Unlock <span style="color:#4F46E5;">AI-Powered</span> Insights</h1>
            <p>Get personalized churn analysis and smart retention strategies for your customers.</p>
            <span class="gemini-feature">🧠 Smart Analysis</span>
            <span class="gemini-feature">🎯 Actionable Insights</span>
            <span class="gemini-feature">🛡️ Better Retention</span>
        </div>
        """, unsafe_allow_html=True)

  
    # ------------------------------------------
    # CUSTOMER SOURCE SELECTION
    # ------------------------------------------

    st.markdown(
        '<div class="gemini-section-title">📂 Select Customer Source</div>',
        unsafe_allow_html=True
    )

    customer_history = st.session_state.get(
        "new_prediction_history", []
    )

    source_options = [
        "Original Customers",
        "New Uploaded Customers"
    ]

    selected_source = st.radio(
        "Choose Customer Source",
        source_options,
        horizontal=True,
        key="gemini_customer_source"
    )

    selected_batch_id = None

    if selected_source == "Original Customers":

        customer_ids = df["customerID"].astype(str).tolist()

        selected_customer_id = st.selectbox(
            "Choose Original Customer",
            customer_ids,
            label_visibility="collapsed",
            key="gemini_original_customer"
        )

        customer = get_customer(selected_customer_id)

    else:

        if not customer_history:

            st.warning(
                "No new customer uploads available. "
                "Please upload customers from New Prediction page."
            )
            st.stop()

        # Select Upload Batch
        batch_options = {
            f"{batch['file_name']} | {batch['batch_id']}":
            batch
            for batch in customer_history
        }

        selected_batch_label = st.selectbox(
            "Select Upload Batch",
            list(batch_options.keys()),
            key="gemini_new_batch"
        )

        selected_batch = batch_options[selected_batch_label]

        selected_batch_id = selected_batch["batch_id"]

        uploaded_customers = selected_batch["data"]

        # Select Customer from selected batch
        uploaded_customer_ids = (
            uploaded_customers["customerID"].astype(str).tolist()
        )

        selected_customer_id = st.selectbox(
            "Choose New Customer",
            uploaded_customer_ids,
            key="gemini_new_customer"
        )

        customer = uploaded_customers[
            uploaded_customers["customerID"].astype(str)
            == selected_customer_id
        ].iloc[0]

    # Unique identity to keep Original and New results separate
    customer_result_key = (
        f"Original_{selected_customer_id}"
        if selected_source == "Original Customers"
        else f"{selected_batch_id}_{selected_customer_id}"
    )

    prediction = safe_value(customer, "Predicted_Churn", default=0)
    probability = float(safe_value(customer, "Churn_Probability", default=0))
    risk = str(safe_value(customer, "Churn_Risk", default="Low"))
    predicted_label = "Yes" if str(prediction).strip().lower() in ["1", "yes", "true"] else "No"
    tenure = safe_value(customer, "tenure")
    contract = safe_value(customer, "Contract")
    internet = safe_value(customer, "InternetService", "Internet")
    monthly = safe_value(customer, "MonthlyCharges")
    total = safe_value(customer, "TotalCharges")
    payment = safe_value(customer, "PaymentMethod")
    gender = safe_value(customer, "gender", "Gender")
    senior = safe_value(customer, "SeniorCitizen")
    partner = safe_value(customer, "Partner")
    dependents = safe_value(customer, "Dependents")

    st.markdown('<div class="gemini-section-title">📊 Machine Learning Prediction</div>', unsafe_allow_html=True)
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("📈 Predicted Churn", predicted_label)
    metric2.metric("％ Churn Probability", f"{probability:.2f}%")
    metric3.metric("🛡️ Customer Risk", risk)
    st.progress(max(0.0, min(probability / 100, 1.0)))
    st.caption(f"Model threshold: {model_threshold * 100:.0f}% | Probability at or above the threshold is classified as High Risk.")

    st.divider()
    st.markdown('<div class="gemini-section-title">👥 Customer Profile</div>', unsafe_allow_html=True)
    profile1, profile2, profile3 = st.columns(3)
    with profile1:
        st.markdown(f"""
        <div class="gemini-profile-card">
            <div class="gemini-profile-title">🗄️ Subscription Details</div>
            <div class="gemini-profile-line">Contract: {html.escape(str(contract))}</div>
            <div class="gemini-profile-line">Tenure: {html.escape(str(tenure))} months</div>
            <div class="gemini-profile-line">Internet: {html.escape(str(internet))}</div>
        </div>""", unsafe_allow_html=True)
    with profile2:
        st.markdown(f"""
        <div class="gemini-profile-card">
            <div class="gemini-profile-title">💳 Billing Details</div>
            <div class="gemini-profile-line">Monthly Charges: ${html.escape(str(monthly))}</div>
            <div class="gemini-profile-line">Total Charges: ${html.escape(str(total))}</div>
            <div class="gemini-profile-line">Payment Method: {html.escape(str(payment))}</div>
        </div>""", unsafe_allow_html=True)
    with profile3:
        st.markdown(f"""
        <div class="gemini-profile-card">
            <div class="gemini-profile-title">👤 Customer Information</div>
            <div class="gemini-profile-line">Gender: {html.escape(str(gender))}</div>
            <div class="gemini-profile-line">Senior Citizen: {html.escape(str(senior))}</div>
            <div class="gemini-profile-line">Partner: {html.escape(str(partner))}</div>
            <div class="gemini-profile-line">Dependents: {html.escape(str(dependents))}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="gemini-action">
        <h3 style="color:#172554 !important;margin:0;">✨ Ask Gemini AI to Analyze This Customer</h3>
        <p style="color:#334155;margin:6px 0 0;">Get detailed insights, identify churn indicators and discover personalized retention strategies.</p>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    _, button_col = st.columns([1.4, 1])
    with button_col:
        generate_analysis = st.button(
            "🤖 Generate AI Analysis & Retention Strategy →",
            use_container_width=True, type="primary", key="generate_gemini_analysis"
        )

    if generate_analysis:
        with st.spinner("Gemini AI is analyzing the customer..."):
            ai_result, api_error = generate_gemini_analysis(
                customer, selected_customer_id, predicted_label, probability,
                risk, contract, tenure, internet, monthly, total, payment,
                gender, senior, partner, dependents
            )
            if ai_result:
                st.session_state["gemini_result"] = ai_result
                st.session_state["gemini_result_customer"] = customer_result_key
                st.session_state["gemini_used_fallback"] = False
                st.session_state["gemini_error"] = None
            else:
                st.session_state["gemini_result"] = generate_fallback_explanation(customer)
                st.session_state["gemini_result_customer"] = customer_result_key
                st.session_state["gemini_used_fallback"] = True
                st.session_state["gemini_error"] = api_error

    # The complete result display is intentionally inside the Gemini page branch.
              # The complete result display is intentionally inside the Gemini page branch.

    if (
        st.session_state.get("gemini_result") is not None
        and st.session_state.get("gemini_result_customer") == customer_result_key
    ):

        result = st.session_state["gemini_result"]
        used_fallback = st.session_state.get("gemini_used_fallback", False)
        st.divider()
        st.markdown("""
        <div class="ai-report-header">
            <h2>🤖 AI Customer Insights</h2>
            <p>Intelligent Churn Analysis &amp; Retention Strategy</p>
        </div>
        """, unsafe_allow_html=True)

        if used_fallback:
            error_detail = st.session_state.get("gemini_error")
            st.warning("⚡ Project Fallback Analysis | Gemini temporarily unavailable.")
            if error_detail:
                with st.expander("Technical detail"):
                    st.caption(str(error_detail))
        else:
            st.success("✨ Google Gemini AI Analysis Generated Successfully")

        badge_color = "#DC2626" if risk.lower() == "high" else "#059669"
        st.markdown(f"""
        <div class="ai-risk-strip">
            <span class="ai-risk-label">CUSTOMER RISK STATUS</span>
            <span class="ai-risk-badge" style="background:{badge_color};">{html.escape(risk.upper())} RISK</span>
        </div>
        """, unsafe_allow_html=True)

        k1, k2, k3 = st.columns(3)
        k1.metric("👤 Customer ID", selected_customer_id)
        k2.metric("📊 Churn Probability", f"{probability:.2f}%")
        k3.metric("📅 Customer Tenure", f"{tenure} Months")
        st.progress(max(0.0, min(probability / 100, 1.0)))
        st.divider()

        def display_final_card(title, content, icon, bg, accent):
            with st.container(border=True):
                st.markdown(f"""
                <div class="ai-insight-heading" style="background:{bg};border-left:5px solid {accent};">
                    <h3>{icon} {html.escape(title)}</h3>
                </div>
                """, unsafe_allow_html=True)
                if isinstance(content, list):
                    for item in content:
                        st.markdown(f"- {item}")
                elif content is not None:
                    st.markdown(str(content))
                else:
                    st.write("Not available.")

        if isinstance(result, dict):
            display_final_card(
                "Customer Risk Interpretation", result.get("risk_interpretation"),
                "🔍", "#EFF6FF", "#2563EB"
            )
            display_final_card(
                "Possible Churn Indicators", result.get("possible_indicators"),
                "🚩", "#FFF7ED", "#EA580C"
            )
            display_final_card(
                "Retention Strategies", result.get("retention_strategies"),
                "🎯", "#F5F3FF", "#7C3AED"
            )

            st.markdown("### 📋 Recommended Action Plan")
            action_plan = result.get("action_plan", [])
            if isinstance(action_plan, str):
                action_steps = [
                    line.strip().lstrip("-• ")
                    for line in action_plan.splitlines() if line.strip()
                ]
            elif isinstance(action_plan, list):
                action_steps = action_plan
            else:
                action_steps = []

            if action_steps:
                with st.container(border=True):
                    for index, step in enumerate(action_steps, start=1):
                        st.markdown(f"""
                        <div class="ai-action-step">
                            <div class="ai-step-number">{index}</div>
                            <div class="ai-step-text">{html.escape(str(step))}</div>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.info("No action plan available.")

            display_final_card(
                "Monitoring Suggestions", result.get("monitoring_suggestions"),
                "📈", "#ECFEFF", "#0891B2"
            )
            st.markdown("### Priority")
            st.info(str(result.get("priority", "Review customer risk and monitor regularly.")))
        else:
            # Preserve the original text-result card presentation.
            full_report = str(result)
            
            heading_specs = [
                ("Customer Risk Interpretation", "🔍", "#EFF6FF", "#2563EB"),
                ("Possible Churn Indicators", "🚩", "#FFF7ED", "#EA580C"),
                ("Three Practical Retention Strategies", "🎯", "#F5F3FF", "#7C3AED"),
                ("Retention Strategies", "🎯", "#F5F3FF", "#7C3AED"),
                ("Recommended Action Plan", "📋", "#ECFDF5", "#059669"),
                ("Monitoring Suggestions", "📈", "#ECFEFF", "#0891B2"),
                ("Priority", "⭐", "#FEFCE8", "#CA8A04")
            ]

            pattern = (
                r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?"
                r"(?:\d+[.)]\s*)?"
                r"(Customer Risk Interpretation|Possible Churn Indicators|"
                r"Three Practical Retention Strategies|Retention Strategies|"
                r"Recommended Action Plan|Monitoring Suggestions|Priority)"
                r"(?:\*\*)?\s*:?\s*$"
            )

            matches = list(re.finditer(pattern, full_report))

            if matches:

                for index, match in enumerate(matches):

                    end = (
                        matches[index + 1].start()
                        if index + 1 < len(matches)
                        else len(full_report)
                    )

                    content = full_report[match.end():end].strip()

                    heading = match.group(1)

                    spec = next(
                        (x for x in heading_specs if x[0] == heading),
                        None
                    )

                    if spec:

                        display_final_card(
                            "Retention Strategies"
                            if heading == "Three Practical Retention Strategies"
                            else heading,
                            content,
                            spec[1],
                            spec[2],
                            spec[3]
                        )

            else:

                display_final_card(
                    "Gemini AI Analysis",
                    full_report,
                    "✨",
                    "#EFF6FF",
                    "#2563EB"
                )

        st.divider()
        pdf_file = create_customer_pdf(result, selected_customer_id, probability, risk)
        st.download_button(
            "📄 Download Analysis as PDF",
            data=pdf_file,
            file_name=f"Customer_{selected_customer_id}_Churn_Analysis.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        if isinstance(result, dict):
            text_report = []
            for heading, key in [
                ("Customer Risk Interpretation", "risk_interpretation"),
                ("Possible Churn Indicators", "possible_indicators"),
                ("Retention Strategies", "retention_strategies"),
                ("Recommended Action Plan", "action_plan"),
                ("Monitoring Suggestions", "monitoring_suggestions"),
                ("Priority", "priority")
            ]:
                value = result.get(key, "")
                if isinstance(value, list):
                    value = "\n".join(f"- {item}" for item in value)
                text_report.append(f"{heading}\n{value}")
            copy_text = "\n\n".join(text_report)
        else:
            copy_text = str(result)

        st.download_button(
            "📋 Download Analysis as TXT",
            data=copy_text,
            file_name=f"Customer_{selected_customer_id}_Analysis.txt",
            mime="text/plain",
            use_container_width=True
        )

        st.markdown("""
        <div class="ai-report-footer">
            <h4>✨ Smarter Decisions. Stronger Retention.</h4>
            <p>Powered by Machine Learning &amp; Generative AI</p>
        </div>
        """, unsafe_allow_html=True)

   
# =====================================================
# 11. ANALYTICS PAGE
# =====================================================


elif st.session_state.page == "Analytics":

    st.title("📊 Customer Analytics Dashboard")

    # ------------------------------------------
    # CUSTOMER SOURCE SELECTION
    # ------------------------------------------

    selected_analytics_source = st.radio(
        "Select Customer Data Source",
        ["Original Customers", "New Uploaded Customers"],
        horizontal=True,
        key="analytics_customer_source"
    )

    # ------------------------------------------
    # SELECT DATA SOURCE
    # ------------------------------------------

    if selected_analytics_source == "Original Customers":

        analytics_df = df.copy()

        # ------------------------------------------
        # TRAIN / TEST DATASET SELECTION
        # ------------------------------------------

        split_selection = st.segmented_control(
            "Select Dataset Split",
            options=["All Customers", "Train", "Test"],
            default="All Customers",
            key="analytics_dataset_split"
        )

        if split_selection != "All Customers":

            analytics_df = analytics_df[
                analytics_df["Dataset_Split"] == split_selection
            ].copy()

        st.markdown(
            '<div class="info-note">These charts analyze actual historical churn from the original customer dataset. The ML risk chart is shown separately as a prediction.</div>',
            unsafe_allow_html=True
        )

        has_actual_churn = "Churn" in analytics_df.columns

    else:

        customer_history = st.session_state.get(
            "new_prediction_history", []
        )

        if not customer_history:
            st.warning(
                "No new customer uploads available. "
                "Please upload and predict customers from the New Prediction page."
            )
            st.stop()

        batch_options = {
            f"{batch['file_name']} | {batch['batch_id']}": batch
            for batch in customer_history
        }

        selected_batch_label = st.selectbox(
            "Select Upload Batch",
            list(batch_options.keys()),
            key="analytics_new_batch"
        )

        selected_batch = batch_options[selected_batch_label]

        analytics_df = selected_batch["data"].copy()

        st.markdown(
            f"""
            <div class="info-note">
                Analytics for newly uploaded customers.
                Batch: {selected_batch['batch_id']}
            </div>
            """,
            unsafe_allow_html=True
        )

        has_actual_churn = (
            "Churn" in analytics_df.columns
            and analytics_df["Churn"].notna().all()
        )

    # ------------------------------------------
    # KPI CARDS
    # ------------------------------------------

    total_customers = len(analytics_df)

    high_risk_count = (
        analytics_df["Churn_Risk"].astype(str).str.lower() == "high"
    ).sum() if "Churn_Risk" in analytics_df.columns else 0

    low_risk_count = (
        analytics_df["Churn_Risk"].astype(str).str.lower() == "low"
    ).sum() if "Churn_Risk" in analytics_df.columns else 0

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("High Risk Customers", f"{high_risk_count:,}")
    c3.metric("Low Risk Customers", f"{low_risk_count:,}")

    # ------------------------------------------
    # ACTUAL CHURN ANALYSIS
    # ------------------------------------------

    if has_actual_churn:

        actual_churn_count = int(
            get_actual_churn(analytics_df).sum()
        )

        non_churn_count = total_customers - actual_churn_count

        c1, c2 = st.columns(2)

        c1.metric("Actual Churn Customers", f"{actual_churn_count:,}")
        c2.metric("Customers Retained", f"{non_churn_count:,}")

        st.markdown("### Actual Churn Distribution")

        actual_counts = (
            analytics_df["Churn"]
            .astype(str)
            .value_counts()
            .reset_index()
        )

        actual_counts.columns = ["Churn", "Customers"]

        fig = px.pie(
            actual_counts,
            names="Churn",
            values="Customers",
            hole=.5
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.info(
            "Actual Churn analysis is not available because "
            "the uploaded data does not contain confirmed Churn labels. "
            "The following charts show ML predicted risk."
        )

    # ------------------------------------------
    # CHURN BY CONTRACT
    # ------------------------------------------

    if "Contract" in analytics_df.columns and has_actual_churn:

        st.markdown("### Churn by Contract Type")

        contract_data = (
            analytics_df.groupby(["Contract", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group"
        )

        st.plotly_chart(fig, use_container_width=True)

    elif "Contract" in analytics_df.columns:

        st.markdown("### Customer Distribution by Contract")

        contract_data = (
            analytics_df.groupby("Contract")
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Customers",
            color="Contract"
        )

        st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------
    # TENURE ANALYSIS
    # ------------------------------------------

    if "tenure" in analytics_df.columns:

        st.markdown("### Churn by Tenure")

        tenure_df = analytics_df.copy()

        tenure_df["Tenure Group"] = pd.cut(
            pd.to_numeric(
                tenure_df["tenure"],
                errors="coerce"
            ),
            bins=[-1, 12, 24, 48, 72, 100],
            labels=[
                "0-12 Months",
                "13-24 Months",
                "25-48 Months",
                "49-72 Months",
                "73+ Months"
            ]
        )

        if has_actual_churn:

            tenure_data = (
                tenure_df.groupby(
                    ["Tenure Group", "Churn"],
                    observed=False
                )
                .size()
                .reset_index(name="Customers")
            )

            fig = px.bar(
                tenure_data,
                x="Tenure Group",
                y="Customers",
                color="Churn",
                barmode="group"
            )

        else:

            tenure_data = (
                tenure_df.groupby(
                    "Tenure Group",
                    observed=False
                )
                .size()
                .reset_index(name="Customers")
            )

            fig = px.bar(
                tenure_data,
                x="Tenure Group",
                y="Customers",
                color="Tenure Group"
            )

        st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------
    # MONTHLY CHARGES
    # ------------------------------------------

    if "MonthlyCharges" in analytics_df.columns:

        st.markdown("### Monthly Charges Distribution")

        fig = px.histogram(
            analytics_df,
            x="MonthlyCharges",
            color="Churn" if has_actual_churn else "Churn_Risk",
            nbins=30,
            barmode="overlay"
        )

        st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------
    # PAYMENT METHOD
    # ------------------------------------------

    if "PaymentMethod" in analytics_df.columns:

        st.markdown("### Churn by Payment Method")

        if has_actual_churn:

            payment_data = (
                analytics_df.groupby(
                    ["PaymentMethod", "Churn"]
                )
                .size()
                .reset_index(name="Customers")
            )

            fig = px.bar(
                payment_data,
                x="PaymentMethod",
                y="Customers",
                color="Churn",
                barmode="group"
            )

        else:

            payment_data = (
                analytics_df.groupby(
                    ["PaymentMethod", "Churn_Risk"]
                )
                .size()
                .reset_index(name="Customers")
            )

            fig = px.bar(
                payment_data,
                x="PaymentMethod",
                y="Customers",
                color="Churn_Risk",
                barmode="group",
                color_discrete_map={
                    "High": RED,
                    "Low": TEAL
                }
            )

        st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------
    # ML PREDICTED RISK DISTRIBUTION
    # ------------------------------------------

    if "Churn_Risk" in analytics_df.columns:

        st.divider()

        st.markdown("### 🤖 ML Model Predicted Risk Distribution")

        st.caption(
            "This chart shows model predictions, not confirmed historical churn."
        )

        risk_data = (
            analytics_df["Churn_Risk"]
            .value_counts()
            .reset_index()
        )

        risk_data.columns = ["Risk", "Customers"]

        fig = px.bar(
            risk_data,
            x="Risk",
            y="Customers",
            color="Risk",
            color_discrete_map={
                "High": RED,
                "Low": TEAL
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------
    # CUSTOMER DATA DOWNLOAD
    # ------------------------------------------

    st.divider()

    st.download_button(
        "📥 Download Analytics Data CSV",
        data=analytics_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_analytics_data.csv",
        mime="text/csv",
        use_container_width=True
    )

# =====================================================
# 12. RETENTION PAGE
# =====================================================

elif st.session_state.page == "Retention":

    st.title("💡 Customer Retention Recommendations")
    st.caption("Identify high-risk customers and create retention strategies.")

    # ------------------------------------------
    # CUSTOMER SOURCE SELECTION
    # ------------------------------------------

    selected_source = st.radio(
        "Select Customer Source",
        ["Original Customers", "New Uploaded Customers"],
        horizontal=True,
        key="retention_customer_source"
    )

    # ------------------------------------------
    # SELECT CUSTOMER DATA
    # ------------------------------------------

    if selected_source == "Original Customers":

        retention_df = df.copy()

        st.info("Showing retention analysis for original customers.")

    else:

        customer_history = st.session_state.get(
            "new_prediction_history", []
        )

        if not customer_history:
            st.warning(
                "No new customer uploads available. "
                "Please upload and predict customers from New Prediction page."
            )
            st.stop()

        batch_options = {
            f"{batch['file_name']} | {batch['batch_id']}": batch
            for batch in customer_history
        }

        selected_batch_label = st.selectbox(
            "Select Upload Batch",
            list(batch_options.keys()),
            key="retention_new_batch"
        )

        selected_batch = batch_options[selected_batch_label]

        retention_df = selected_batch["data"].copy()

        st.info(
            f"Retention analysis for new customers | "
            f"Batch: {selected_batch['batch_id']}"
        )

    # ------------------------------------------
    # HIGH RISK CUSTOMER DATA
    # ------------------------------------------

    if "Churn_Risk" not in retention_df.columns:
        st.error("Churn Risk column is missing from the selected data.")
        st.stop()

    high_risk_df = retention_df[
        retention_df["Churn_Risk"].astype(str).str.lower() == "high"
    ].copy()

    high_risk_count = len(high_risk_df)

    total_customers = len(retention_df)

    avg_probability = (
        pd.to_numeric(
            high_risk_df["Churn_Probability"],
            errors="coerce"
        ).mean()
        if high_risk_count and "Churn_Probability" in high_risk_df.columns
        else 0
    )

    # ------------------------------------------
    # KPI CARDS
    # ------------------------------------------

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "High Risk Customers",
        f"{high_risk_count:,}"
    )

    c2.metric(
        "Average Churn Probability",
        f"{avg_probability:.2f}%"
    )

    c3.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    # ------------------------------------------
    # HIGH RISK CUSTOMER LIST
    # ------------------------------------------

    st.markdown("### 🔴 High Risk Customer List")

    display_columns = [
        col for col in [
            "customerID",
            "tenure",
            "Contract",
            "MonthlyCharges",
            "PaymentMethod",
            "Churn_Probability",
            "Churn_Risk"
        ]
        if col in high_risk_df.columns
    ]

    if high_risk_count:

        high_risk_sorted = high_risk_df.copy()

        if "Churn_Probability" in high_risk_sorted.columns:
            high_risk_sorted = high_risk_sorted.sort_values(
                "Churn_Probability",
                ascending=False
            )

        st.dataframe(
            high_risk_sorted[display_columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success("No high-risk customers found in this selection.")

    # ------------------------------------------
    # DOWNLOAD HIGH RISK CUSTOMERS
    # ------------------------------------------

    st.download_button(
        "⬇️ Download High Risk Customers",
        data=high_risk_df.to_csv(index=False).encode("utf-8"),
        file_name="high_risk_customers.csv",
        mime="text/csv"
    )

    # ------------------------------------------
    # GENERAL RETENTION STRATEGIES
    # ------------------------------------------

    st.divider()

    st.markdown("### 💡 Recommended Retention Strategies")

    strategies = [
        (
            "📞 Personalized Customer Contact",
            "Contact high-risk customers and understand their concerns."
        ),
        (
            "💰 Suitable Pricing Offers",
            "Provide relevant discounts or suitable service packages."
        ),
        (
            "📄 Contract Upgrade Benefits",
            "Explain the benefits of longer-term contracts."
        ),
        (
            "🛠️ Service Experience Improvement",
            "Resolve technical issues and improve customer satisfaction."
        ),
        (
            "⭐ Loyalty Programs",
            "Provide relevant loyalty benefits to retain valuable customers."
        )
    ]

    for title, description in strategies:

        st.markdown(
            f'<div class="info-note"><b>{title}</b><br>{description}</div>',
            unsafe_allow_html=True
        )

    # ------------------------------------------
    # INDIVIDUAL CUSTOMER RETENTION PLAN
    # ------------------------------------------

    st.divider()

    st.markdown("### 👤 Individual Customer Retention Plan")

    if high_risk_count:

        selected_id = st.selectbox(
            "Select High Risk Customer",
            high_risk_df["customerID"].astype(str).tolist(),
            key="retention_customer"
        )

        selected_customer = high_risk_df[
            high_risk_df["customerID"].astype(str) == selected_id
        ].iloc[0]

        customer = selected_customer.to_dict()

        # SAFE NUMERIC CONVERSION

        def retention_number(value, default=0):
            try:
                number = pd.to_numeric(value, errors="coerce")
                return default if pd.isna(number) else float(number)
            except (TypeError, ValueError):
                return default

        st.markdown("#### 📊 Customer Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Customer ID",
            selected_id
        )

        c2.metric(
            "Churn Probability",
            f"{retention_number(customer.get('Churn_Probability', 0)):.2f}%"
        )

        c3.metric(
            "Monthly Charges",
            f"${retention_number(customer.get('MonthlyCharges', 0)):.2f}"
        )

        st.markdown("#### 🎯 Personalized Suggested Actions")

        # CONTRACT BASED STRATEGY

        if customer.get("Contract") == "Month-to-month":

            st.warning(
                "📄 Suggested Action: Explain the benefits of a longer-term contract."
            )

        # PAYMENT METHOD BASED STRATEGY

        if customer.get("PaymentMethod") == "Electronic check":

            st.info(
                "💳 Suggested Action: Review payment experience and explain convenient payment options."
            )

        # TENURE BASED STRATEGY

        tenure = retention_number(customer.get("tenure", 0))

        if tenure < 12:

            st.info(
                "🤝 Suggested Action: Provide onboarding support and early-stage engagement."
            )

        elif tenure >= 12:

            st.info(
                "⭐ Suggested Action: Offer personalized loyalty benefits based on customer history."
            )

        # INTERNET SERVICE BASED STRATEGY

        if customer.get("InternetService") == "Fiber optic":

            st.info(
                "🛠️ Suggested Action: Check internet service quality and resolve technical issues."
            )

        st.success(
            "📞 Priority Action: Contact this high-risk customer with a personalized retention offer."
        )

    else:

        st.info(
            "Individual retention plans will be available when high-risk customers are present."
        )

# =====================================================
# 13. NEW PREDICTION PAGE
# =====================================================


elif st.session_state.page == "New Prediction":

    st.title("🔮 New Customer Churn Prediction")

    st.write(
        "Upload a CSV file containing new customer details. "
        "The trained Machine Learning pipeline will predict "
        "churn probability and customer risk."
    )

    st.info(
        "Upload new customer records only. "
        "Do not use the historical prediction output CSV as a new customer input."
    )

    # ------------------------------------------
    # SESSION STATE INITIALIZATION
    # ------------------------------------------

    if "new_prediction_upload_version" not in st.session_state:
        st.session_state.new_prediction_upload_version = 0

    # ------------------------------------------
    # CLEAR PREVIOUS ACTIVE PREDICTION
    # ------------------------------------------

    if st.button("🗑️ Clear Previous Prediction", use_container_width=True):

        st.session_state.pop("new_prediction_result", None)
        st.session_state.pop("new_prediction_source", None)
        st.session_state.pop("new_prediction_batch_id", None)

        st.session_state.new_prediction_upload_version += 1

        st.success("Current prediction cleared successfully!")

        st.rerun()
    # ------------------------------------------
    # DOWNLOAD CSV TEMPLATE
    # ------------------------------------------

    template_df = pd.DataFrame(columns=["customerID"] + model_features)

    st.download_button(
        "⬇️ Download New Customer CSV Template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="new_customer_template.csv",
        mime="text/csv"
    )

    # ------------------------------------------
    # UPLOAD NEW CUSTOMER CSV
    # ------------------------------------------

    upload_key = (
        f"new_customer_csv_"
        f"{st.session_state.new_prediction_upload_version}"
    )

    uploaded_file = st.file_uploader(
        "Upload New Customer CSV",
        type=["csv"],
        key=upload_key
    )

    if uploaded_file is not None:

        try:

            new_df = pd.read_csv(uploaded_file)

            # ------------------------------------------
            # CSV DATA CLEANING
            # ------------------------------------------

            new_df.columns = new_df.columns.str.strip()

            for col in new_df.select_dtypes(include=["object"]).columns:
                new_df[col] = new_df[col].str.strip()

            # Keep actual churn separate from model prediction
            if "Churn" in new_df.columns:
                new_df.rename(
                    columns={"Churn": "Actual_Churn"},
                    inplace=True
                )

            validation_errors = []

            # ------------------------------------------
            # CHECK EMPTY DATA
            # ------------------------------------------

            if new_df.empty:
                validation_errors.append(
                    "The uploaded CSV contains no customer rows."
                )

            # ------------------------------------------
            # CHECK REQUIRED MODEL FEATURES
            # ------------------------------------------

            missing_features = [
                col for col in model_features
                if col not in new_df.columns
            ]

            if missing_features:
                validation_errors.append(
                    "Missing required model input columns: "
                    + ", ".join(missing_features)
                )

            # ------------------------------------------
            # CHECK CUSTOMER ID
            # ------------------------------------------

            if "customerID" in new_df.columns:

                if new_df["customerID"].isna().any() or (
                    new_df["customerID"].astype(str).str.strip() == ""
                ).any():

                    validation_errors.append(
                        "Customer ID contains missing values."
                    )

                if new_df["customerID"].duplicated().any():

                    duplicate_ids = new_df.loc[
                        new_df["customerID"].duplicated(),
                        "customerID"
                    ].astype(str).tolist()

                    validation_errors.append(
                        f"Duplicate Customer IDs found: {duplicate_ids[:10]}"
                    )

            # ------------------------------------------
            # CHECK NUMERIC FEATURES
            # ------------------------------------------

            numeric_features = [
                "tenure",
                "MonthlyCharges",
                "TotalCharges",
                "SeniorCitizen"
            ]

            for col in numeric_features:

                if col in new_df.columns:

                    original_values = new_df[col].copy()

                    converted = pd.to_numeric(
                        original_values,
                        errors="coerce"
                    )

                    invalid_mask = (
                        converted.isna() & original_values.notna()
                    )

                    if invalid_mask.any():

                        validation_errors.append(
                            f"{col} contains invalid numeric values."
                        )

                    if converted.isna().any():

                        validation_errors.append(
                            f"{col} contains missing or blank values."
                        )

                    if col != "SeniorCitizen" and (
                        converted.dropna() < 0
                    ).any():

                        validation_errors.append(
                            f"{col} cannot contain negative values."
                        )

                    if col == "SeniorCitizen" and not (
                        converted.dropna().isin([0, 1]).all()
                    ):

                        validation_errors.append(
                            "SeniorCitizen must contain only 0 or 1."
                        )

                    new_df[col] = converted

            # ------------------------------------------
            # CHECK CATEGORICAL FEATURES
            # ------------------------------------------

            allowed_categories = {

                "gender": ["Female", "Male"],

                "Partner": ["Yes", "No"],

                "Dependents": ["Yes", "No"],

                "PhoneService": ["Yes", "No"],

                "MultipleLines": [
                    "Yes", "No", "No phone service"
                ],

                "InternetService": [
                    "DSL", "Fiber optic", "No"
                ],

                "OnlineSecurity": [
                    "Yes", "No", "No internet service"
                ],

                "OnlineBackup": [
                    "Yes", "No", "No internet service"
                ],

                "DeviceProtection": [
                    "Yes", "No", "No internet service"
                ],

                "TechSupport": [
                    "Yes", "No", "No internet service"
                ],

                "StreamingTV": [
                    "Yes", "No", "No internet service"
                ],

                "StreamingMovies": [
                    "Yes", "No", "No internet service"
                ],

                "Contract": [
                    "Month-to-month", "One year", "Two year"
                ],

                "PaperlessBilling": ["Yes", "No"],

                "PaymentMethod": [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            }

            for col, allowed_values in allowed_categories.items():

                if col in new_df.columns:

                    if new_df[col].isna().any():

                        validation_errors.append(
                            f"{col} contains missing values."
                        )

                    invalid_values = new_df.loc[
                        new_df[col].notna()
                        & ~new_df[col].isin(allowed_values),
                        col
                    ].unique().tolist()

                    if invalid_values:

                        validation_errors.append(
                            f"{col} contains invalid values: "
                            f"{invalid_values[:10]}"
                        )

            # ------------------------------------------
            # UPLOADED DATA PREVIEW
            # ------------------------------------------

            st.markdown("### 📋 Uploaded Data Preview")

            st.dataframe(
                new_df.head(10),
                use_container_width=True
            )

            # ------------------------------------------
            # DISPLAY VALIDATION ERRORS
            # ------------------------------------------

            if validation_errors:

                st.error("CSV Validation Failed!")

                for error in validation_errors:
                    st.warning(error)

                st.info(
                    "Please correct the CSV data and upload again."
                )

            else:

                st.success(
                    "CSV validation completed successfully!"
                )

                # ------------------------------------------
                # PREDICTION BUTTON
                # ------------------------------------------

                if st.button(
                    "🚀 Predict Customer Churn",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Predicting customer churn..."
                    ):

                        prediction_input = (
                            new_df[model_features].copy()
                        )

                        if not hasattr(
                            model_pipeline,
                            "predict_proba"
                        ):

                            st.error(
                                "The loaded model does not support "
                                "probability prediction."
                            )

                        else:

                            probabilities = (
                                model_pipeline.predict_proba(
                                    prediction_input
                                )[:, 1]
                            )

                            result_df = new_df.copy()

                            result_df["Churn_Probability"] = (
                                probabilities * 100
                            )

                            result_df["Predicted_Churn"] = (
                                probabilities >= model_threshold
                            ).astype(int)

                            result_df["Churn_Risk"] = (
                                result_df["Predicted_Churn"]
                                .map({
                                    1: "High",
                                    0: "Low"
                                })
                            )

                            # ----------------------------------
                            # CUSTOMER SOURCE AND BATCH ID
                            # ----------------------------------

                            batch_id = (
                                f"BATCH_{int(time.time())}"
                            )

                            result_df["Customer_Source"] = (
                                "New Upload"
                            )

                            result_df["Batch_ID"] = batch_id

                            # ----------------------------------
                            # SAVE CURRENT PREDICTION
                            # ----------------------------------

                            st.session_state.new_prediction_result = (
                                result_df
                            )

                            st.session_state.new_prediction_source = (
                                uploaded_file.name
                            )
                            
                            batch_id = f"BATCH_{time.time_ns()}"
                            st.session_state.new_prediction_batch_id = batch_id
                          
                            # ----------------------------------
                            # SAVE BATCH PERMANENTLY
                            # ----------------------------------

                            save_prediction_batch(
                                batch_id,
                                uploaded_file.name,
                                result_df
                            )

                            # ----------------------------------
                            # UPDATE SESSION HISTORY
                            # ----------------------------------

                            st.session_state.new_prediction_history.insert(
                                0,
                                {
                                    "batch_id": batch_id,
                                    "file_name": uploaded_file.name,
                                    "created_at": datetime.now().strftime(
                                        "%Y-%m-%d %H:%M:%S"
                                    ),
                                    "data": result_df.copy()
                                }
                            )

                            st.success(
                                "Customer predictions generated successfully!"
                            )

        except Exception as exc:

            st.error(
                f"Unable to process CSV: {exc}"
            )

    # ------------------------------------------
    # SHOW CURRENT PREDICTION RESULTS
    # ------------------------------------------

    if "new_prediction_result" in st.session_state:

        result_df = st.session_state.new_prediction_result

        st.divider()

        st.markdown(
            "### 📊 New Customer Prediction Results"
        )

        total_new = len(result_df)

        predicted_high = int(
            (result_df["Churn_Risk"] == "High").sum()
        )

        predicted_low = int(
            (result_df["Churn_Risk"] == "Low").sum()
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("New Customers", f"{total_new:,}")
        c2.metric("High Risk", f"{predicted_high:,}")
        c3.metric("Low Risk", f"{predicted_low:,}")

        st.caption(
            f"Source: {st.session_state.new_prediction_source} | "
            f"Batch ID: {st.session_state.new_prediction_batch_id}"
        )

        result_columns = [
            col for col in [
                "customerID",
                "Churn_Probability",
                "Predicted_Churn",
                "Churn_Risk",
                "Customer_Source",
                "Batch_ID"
            ]
            if col in result_df.columns
        ]

        st.dataframe(
            result_df[result_columns],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Prediction Results",
            data=result_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="new_customer_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

        
    # ------------------------------------------
    # PREVIOUS UPLOAD BATCH HISTORY
    # ------------------------------------------
    st.divider()

    st.markdown(
        "### 📚 Previous Upload History"
    )

    history = st.session_state.new_prediction_history

    if history:

        for batch_index in range(len(history) - 1, -1, -1):

            batch = history[batch_index]

            with st.expander(
                f"📁 {batch['file_name']} | {batch['batch_id']}"
            ):

                batch_df = batch["data"]

                st.write(
                    f"Total Customers: {len(batch_df)}"
                )

                st.write(
                    f"High Risk: "
                    f"{(batch_df['Churn_Risk'] == 'High').sum()}"
                )

                st.write(
                    f"Low Risk: "
                    f"{(batch_df['Churn_Risk'] == 'Low').sum()}"
                )

                if st.button(
                    "🗑️ Delete This Batch",
                    key=f"delete_batch_{batch['batch_id']}",
                    use_container_width=True
                ):

                    deleted_batch_id = batch["batch_id"]

                    # Permanently delete saved CSV and JSON
                    delete_saved_prediction_batch(deleted_batch_id)

                    # Clear current prediction if same batch is active
                    if st.session_state.get("new_prediction_batch_id") == deleted_batch_id:

                        st.session_state.pop("new_prediction_result", None)
                        st.session_state.pop("new_prediction_source", None)
                        st.session_state.pop("new_prediction_batch_id", None)

                        st.session_state.new_prediction_upload_version += 1

                    st.success("Batch permanently deleted!")

                    st.rerun()

    else:

        st.info(
            "No previous upload batches available yet."
        )    
# =====================================================
# 14. FOOTER
# =====================================================

