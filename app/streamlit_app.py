import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

import streamlit as st
import numpy as np
from src.predict import predict

# ---------------- Page config ----------------
st.set_page_config(page_title="Smart Loan Approval System", layout="centered")

# ---------------- Load external CSS ----------------
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css(BASE_DIR / "app/style.css")

# ---------------- Hero Header ----------------
st.markdown("""
<div class="hero">
    <h1>🏦 Smart Loan Approval System</h1>
    <p>AI-powered credit decisioning using Support Vector Machines</p>
</div>
""", unsafe_allow_html=True)

# ---------------- Input Section ----------------
st.markdown("<div class='section-title'>Enter Applicant Details</div>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    gender = 1 if st.selectbox("Gender", ["Male", "Female"]) == "Male" else 0
    married = 1 if st.selectbox("Married", ["Yes", "No"]) == "Yes" else 0
    dependents = {"0":0, "1":1, "2":2, "3+":3}[st.selectbox("Dependents", ["0","1","2","3+"])]
    education = 1 if st.selectbox("Education", ["Graduate","Not Graduate"]) == "Graduate" else 0
    self_emp = 1 if st.selectbox("Self Employed", ["Yes","No"]) == "Yes" else 0

with col2:
    income = st.number_input("Applicant Income", min_value=0)
    co_income = st.number_input("Co-Applicant Income", min_value=0)
    loan_amount = st.number_input("Loan Amount", min_value=0)
    loan_term = st.number_input("Loan Term (months)", value=360)
    credit = 1 if st.selectbox("Credit History", ["Yes","No"]) == "Yes" else 0
    property_area = {"Urban":2,"Semiurban":1,"Rural":0}[st.selectbox("Property Area",["Urban","Semiurban","Rural"])]

# ---------------- Kernel ----------------
kernel = st.radio("Select SVM Kernel", ["Linear","Polynomial","RBF"], horizontal=True)

# ---------------- Prediction ----------------
if st.button("Check Loan Eligibility"):

    features = [
        gender, married, dependents, education, self_emp,
        income, co_income, loan_amount, loan_term, credit, property_area
    ]

    pred, confidence = predict(features, kernel)
    confidence = abs(confidence)

    st.markdown("<div class='section-title'>Loan Decision</div>", unsafe_allow_html=True)

    if pred == 1:
        st.markdown("<div class='approved'>✅ Loan Approved</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='rejected'>❌ Loan Rejected</div>", unsafe_allow_html=True)

    risk_score = min(max(confidence * 50, 0), 100)

    st.markdown(f"""
    <div class="risk-container">
        <div class="risk-label">Confidence Score: {round(confidence,2)}</div>
        <div class="risk-bar">
            <div class="risk-fill" style="width:{risk_score}%"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)
