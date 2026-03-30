import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Page Configuration
st.set_page_config(page_title="Student Success Predictor", layout="wide")

# 2. Load Assets (Model and Scaler)
@st.cache_resource
def load_models():
    # Replace with your actual filenames
    with open('rf_student_model.pkl', 'rb') as m_file:
        model = joblib.load(m_file)
    with open('student_scaler.pkl', 'rb') as s_file:
        scaler = joblib.load(s_file)
    return model, scaler

try:
    model, scaler = load_models()
except FileNotFoundError:
    st.error("Model or Scaler files not found. Please ensure .pkl files are in the same directory.")
    st.stop()

# 3. App Header
st.title("🎓 Student Outcome Prediction")
st.markdown("Enter the student details below to predict the academic outcome.")
st.divider()

# 4. Input Form Grouping
with st.form("prediction_form"):
    # Grouping features into 3 columns for better UI
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📝 Application Details")
        app_mode = st.number_input("Application Mode", 1, 57, 1)
        app_order = st.number_input("Application Order", 0, 9, 1)
        course = st.number_input("Course Code", 33, 9991, 33)
        age = st.slider("Age at Enrollment", 17, 70, 20)
        
        st.subheader("💰 Financial Status")
        debtor = st.selectbox("Debtor", options=[0, 1], format_func=lambda x: "Yes" if x==1 else "No")
        tuition = st.selectbox("Tuition Fees Up-to-Date", options=[0, 1], format_func=lambda x: "Yes" if x==1 else "No")
        scholar = st.selectbox("Scholarship Holder", options=[0, 1], format_func=lambda x: "Yes" if x==1 else "No")

    with col2:
        st.subheader("👨‍👩‍👧 Family Background")
        m_qual = st.number_input("Mother's Qualification", 1, 44, 1)
        f_qual = st.number_input("Father's Qualification", 1, 44, 1)
        m_occ = st.number_input("Mother's Occupation", 0, 194, 0)
        f_occ = st.number_input("Father's Occupation", 0, 195, 0)
        
        st.subheader("📈 Macroeconomics")
        unemp = st.slider("Unemployment Rate", 7.6, 16.2, 11.0)
        infla = st.slider("Inflation Rate", -0.8, 3.7, 1.5)
        gdp = st.slider("GDP", -4.06, 3.51, 0.0)

    with col3:
        st.subheader("📚 Academic Record")
        prev_grade = st.number_input("Prev. Qualification Grade", 95.0, 190.0, 120.0)
        adm_grade = st.number_input("Admission Grade", 95.0, 190.0, 120.0)
        
        st.markdown("**1st Semester**")
        c1_app = st.number_input("Units Approved (1st)", 0, 26, 0)
        c1_grade = st.number_input("Grade (1st)", 0.0, 18.875, 10.0)
        
        st.markdown("**2nd Semester**")
        c2_app = st.number_input("Units Approved (2nd)", 0, 20, 0)
        c2_grade = st.number_input("Grade (2nd)", 0.0, 18.57, 10.0)

    # 5. Prediction Logic
    submit = st.form_submit_button("Predict Outcome", use_container_width=True)

if submit:
    # Organize features in the exact order the model expects
    features = np.array([[
        app_mode, app_order, course, prev_grade, m_qual, f_qual, 
        m_occ, f_occ, adm_grade, debtor, tuition, scholar, 
        age, unemp, infla, gdp, c1_app, c1_grade, c2_app, c2_grade
    ]])
    
    # Scale and Predict
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)
    
    # Fancy Output
    st.divider()
    result_col, info_col = st.columns([1, 2])
    
    with result_col:
        st.write("### Prediction Result:")
        # Adjust logic based on your model's classes (e.g., 0=Dropout, 1=Graduate)
        if prediction[0] == 2:
            st.success("✨ **SUCCESS/GRADUATE**")
        elif prediction[0] == 1:
            st.success("✨ **ENROLLED/IN PROGRESS**")
        else:
            st.error("⚠️ **DROPOUT/AT RISK**")
            
    with info_col:
        st.info("This prediction is based on the machine learning model's analysis of the 20 features provided.")