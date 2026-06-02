# 🏦 Credit Wise - Loan Approval Prediction System

Credit Wise is an end-to-end Machine Learning web application designed to automate the process of loan eligibility evaluation. By utilizing historical applicant data, the system predicts whether a loan application should be approved or rejected based on a combination of financial and demographic risk factors.

🚀 **[Click here to use the Live Web Application!](https://creditwiseloanproject-vseeturn8vgnieatkdnfqm.streamlit.app/)**

---

## 🛠️ Project Architecture & Tech Stack

This project is built using a complete, decoupled software architecture separating data science experimentation, model serialization, and interactive frontend presentation:

- **Frontend Interface:** Built with `Streamlit` to capture user financial details effortlessly via forms and sliders.
- **Machine Learning Core:** Modeled using `Scikit-Learn`'s Gaussian Naive Bayes classification algorithm.
- **Data Engineering:** Managed utilizing `Pandas` and `NumPy` for preprocessing, cleaning, and array formatting.
- **Model Deployment Pipeline:** Models and feature scaling vectors are serialized via `joblib` for optimized cloud performance and hosted on Streamlit Community Cloud.

---

## 📊 Dataset Features & Variables Evaluated

The Naive Bayes engine dynamically scores applications across key financial vectors:
* **Applicant & Co-Applicant Income:** Core metrics evaluating debt-to-income limits.
* **Loan Amount & Term:** Evaluating requested principal against repayment timelines.
* **Credit History:** The primary historical indicator of past repayment behaviors.
* **Demographics:** Formatted categorical inputs including Education status, Marital status, and Dependents.

---

## ⚙️ Local Installation & Setup

To run this repository locally on your computer, follow these simple steps:

1. Clone the repository:
   ```bash
   git clone [https://github.com/Aryan-Mayekar-05/CreditWiseLoanProject.git](https://github.com/Aryan-Mayekar-05/CreditWiseLoanProject.git)
