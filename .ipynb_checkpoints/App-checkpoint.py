import streamlit as st
import numpy as np
import joblib

# -----------------------------
# LOAD FILES
# -----------------------------
try:
    model = joblib.load("loan_model_final_easy.pkl")
    scaler = joblib.load("scaler.pkl")

    le_gender = joblib.load("le1.pkl")
    le_home = joblib.load("le2.pkl")
    le_intent = joblib.load("le3.pkl")
    le_grade = joblib.load("le4.pkl")
    le_default = joblib.load("le5.pkl")

except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# -----------------------------
# UI
# -----------------------------
st.title("🏦 Loan Approval Prediction System")

col1, col2 = st.columns(2)

with col1:
    person_age = st.number_input("Age", 18, 100, 25)
    person_income = st.number_input("Annual Income", 0, 10000000, 50000)
    person_emp_exp = st.number_input("Employment Experience (years)", 0, 50, 2)
    loan_amnt = st.number_input("Loan Amount", 0, 1000000, 5000)

with col2:
    loan_int_rate = st.number_input("Interest Rate (%)", 0.0, 50.0, 11.0)
    loan_percent_income = st.number_input("Loan Percent Income", 0.0, 1.0, 0.2)  # ✅ NEW
    credit_score = st.number_input("Credit Score", 300, 900, 650)
    cb_person_cred_hist_length = st.number_input("Credit History Length", 0, 50, 5)  # ✅ NEW

# -----------------------------
# -----------------------------
# CATEGORICAL INPUTS
# -----------------------------
person_gender = st.selectbox("Gender", list(le_gender.classes_))

# Ensure these headings match the variables they are assigned to
person_home_ownership = st.selectbox("Education", list(le_home.classes_))
loan_intent = st.selectbox("Home Ownership", list(le_intent.classes_))

loan_grade = st.selectbox("Loan Purpose", list(le_grade.classes_))
cb_person_default_on_file = st.selectbox("Previous Default", list(le_default.classes_))

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Loan Status"):
    try:
        # Encode categorical variables using the correct variables from above
        gender_enc = le_gender.transform([person_gender])[0]
        home_enc = le_home.transform([person_home_ownership])[0]
        intent_enc = le_intent.transform([loan_intent])[0]
        grade_enc = le_grade.transform([loan_grade])[0]
        default_enc = le_default.transform([cb_person_default_on_file])[0]

        # -----------------------------
        # FINAL INPUT (13 FEATURES)
        # -----------------------------
        input_data = np.array([[
            person_age, person_income, person_emp_exp, loan_amnt, 
            loan_int_rate, loan_percent_income, credit_score, 
            cb_person_cred_hist_length, gender_enc, home_enc, 
            intent_enc, grade_enc, default_enc
        ]])

        # Scale and Predict
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        # Output
        if prediction == 1:
            st.success(f"✅ Loan Approved (Confidence: {probability:.2f})")
        else:
            st.error(f"❌ Loan Rejected (Confidence: {1 - probability:.2f})")

    except Exception as e:
        st.error(f"Prediction Error: {e}")