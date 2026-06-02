import streamlit as st
import joblib  # We use joblib instead of pickle now
import numpy as np
import pandas as pd

# 1. Page Configuration
st.set_page_config(
    page_title="Credit Wise Loan Prediction",
    page_icon="🏦",
    layout="wide"
)

# 2. Load Model and Scaler using joblib
model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")


# 3. App Title & Subtitle
st.title("🏦 Credit Wise Loan Prediction System")
st.markdown("Provide applicant details below to analyze loan approval probability.")
st.markdown("---")

# 4. UI Layout Columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("👤 Personal & Basic Details")
    # Setting defaults that align with known valid notebook distributions
    Applicant_ID = st.number_input("Applicant ID", value=5.0, step=1.0)
    Age = st.number_input("Age", min_value=18.0, max_value=100.0, value=31.0, step=1.0)
    Gender = st.selectbox("Gender", ["Male", "Female"])
    Marital_Status = st.selectbox("Marital Status", ["Single", "Married/Other"])
    Dependents = st.number_input("Dependents", min_value=0.0, max_value=20.0, value=2.0, step=1.0)
    Education_Level = st.selectbox("Education Level", ["Graduate", "Not Graduate"])

    st.subheader("📋 Employment & Purpose")
    Employment_Status = st.selectbox("Employment Status", ["Self-employed", "Salaried", "Unemployed"])
    Employer_Category = st.selectbox("Employer Category", ["Private", "Government", "MNC", "Unemployed", "Other"])
    Loan_Purpose = st.selectbox("Loan Purpose", ["Car", "Education", "Home", "Personal", "Other/Business"])

with col2:
    st.subheader("💰 Financial & Property Details")
    Applicant_Income = st.number_input("Applicant Income ($)", min_value=0.0, value=13284.0, step=500.0)
    Coapplicant_Income = st.number_input("Coapplicant Income ($)", min_value=0.0, value=4223.0, step=500.0)
    Savings = st.number_input("Savings ($)", min_value=0.0, value=9386.0, step=1000.0)
    Existing_Loans = st.number_input("Number of Existing Loans", min_value=0.0, value=1.0, step=1.0)
    Collateral_Value = st.number_input("Collateral Value ($)", min_value=0.0, value=37629.0, step=1000.0)
    Property_Area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    st.subheader("📊 Loan Specifications")
    Loan_Amount = st.number_input("Requested Loan Amount ($)", min_value=0.0, value=12741.0, step=1000.0)
    Loan_Term = st.number_input("Loan Term (Months)", min_value=0.0, value=72.0, step=12.0)
    Credit_Score = st.number_input("Credit Score", min_value=300.0, max_value=850.0, value=721.0, step=10.0)
    DTI_Ratio = st.number_input("Debt-to-Income (DTI) Ratio", min_value=0.0, max_value=2.0, value=0.29, step=0.01)

st.markdown("---")

# 5. Background Feature Engineering & Conversion Logic
# Employment Status
emp_salaried = 1.0 if Employment_Status == "Salaried" else 0.0
emp_self_employed = 1.0 if Employment_Status == "Self-employed" else 0.0
emp_unemployed = 1.0 if Employment_Status == "Unemployed" else 0.0

# Marital Status
marital_single = 1.0 if Marital_Status == "Single" else 0.0

# Loan Purpose
purpose_car = 1.0 if Loan_Purpose == "Car" else 0.0
purpose_edu = 1.0 if Loan_Purpose == "Education" else 0.0
purpose_home = 1.0 if Loan_Purpose == "Home" else 0.0
purpose_personal = 1.0 if Loan_Purpose == "Personal" else 0.0

# Property Area
property_semiurban = 1.0 if Property_Area == "Semiurban" else 0.0
property_urban = 1.0 if Property_Area == "Urban" else 0.0

# Gender
gender_male = 1.0 if Gender == "Male" else 0.0

# Employer Category
emp_cat_gov = 1.0 if Employer_Category == "Government" else 0.0
emp_cat_mnc = 1.0 if Employer_Category == "MNC" else 0.0
emp_cat_pvt = 1.0 if Employer_Category == "Private" else 0.0
emp_cat_unemp = 1.0 if Employer_Category == "Unemployed" else 0.0

# Education Level Binary
edu_val = 1.0 if Education_Level == "Graduate" else 0.0

# Squared features calculation
DTI_Ratio_sq = float(DTI_Ratio) ** 2
Credit_Score_sq = float(Credit_Score) ** 2

# 6. Prediction Button Action
if st.button("📊 Run Credit Assessment", use_container_width=True):
    
    # Pack input variables into a structured dictionary matching scaler data types exactly
    data_dict = {
        "Applicant_ID": [float(Applicant_ID)],
        "Applicant_Income": [float(Applicant_Income)],
        "Coapplicant_Income": [float(Coapplicant_Income)],
        "Age": [float(Age)],
        "Dependents": [float(Dependents)],
        "Existing_Loans": [float(Existing_Loans)],
        "Savings": [float(Savings)],
        "Collateral_Value": [float(Collateral_Value)],
        "Loan_Amount": [float(Loan_Amount)],
        "Loan_Term": [float(Loan_Term)],
        "Education_Level": [float(edu_val)],
        "Employment_Status_Salaried": [float(emp_salaried)],
        "Employment_Status_Self-employed": [float(emp_self_employed)],
        "Employment_Status_Unemployed": [float(emp_unemployed)],
        "Marital_Status_Single": [float(marital_single)],
        "Loan_Purpose_Car": [float(purpose_car)],
        "Loan_Purpose_Education": [float(purpose_edu)],
        "Loan_Purpose_Home": [float(purpose_home)],
        "Loan_Purpose_Personal": [float(purpose_personal)],
        "Property_Area_Semiurban": [float(property_semiurban)],
        "Property_Area_Urban": [float(property_urban)],
        "Gender_Male": [float(gender_male)],
        "Employer_Category_Government": [float(emp_cat_gov)],
        "Employer_Category_MNC": [float(emp_cat_mnc)],
        "Employer_Category_Private": [float(emp_cat_pvt)],
        "Employer_Category_Unemployed": [float(emp_cat_unemp)],
        "DTI_Ratio_sq": [float(DTI_Ratio_sq)],
        "Credit_Score_sq": [float(Credit_Score_sq)]
    }

    # Build DataFrame
    features_df = pd.DataFrame(data_dict)

    try:
        # Dynamically sort DataFrame features to match training data positions
        features_df = features_df[scaler.feature_names_in_]

        # Apply standard scaling transformation
        scaled_features = scaler.transform(features_df)

        # Execute prediction mapping using Naive Bayes Model
        prediction = model.predict(scaled_features)
        
        # Display evaluation outputs
        st.markdown("### Assessment Result")
        if prediction[0] == 1 or prediction[0] == 'Yes':
            st.success("🎉 **Loan Approved!** The applicant satisfies the requisite credit framework benchmarks.")
        else:
            st.error("❌ **Loan Rejected.** The applicant does not meet the minimum eligibility score criteria.")
            
    except Exception as e:
        st.error(f"An error occurred during prediction pipeline execution: {e}")