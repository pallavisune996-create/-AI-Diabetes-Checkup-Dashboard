# 🩺 AI-Powered Diabetes Checkup Dashboard (2026)

An interactive, medical-grade web application built to predict the risk of diabetes using Machine Learning. This dashboard features a modern "Glassmorphism" design and provides real-time diagnostic insights based on clinical parameters.

## 🚀 Project Overview
This project serves as a diagnostic assistant where users can input patient health metrics (such as Glucose levels, BMI, and Age) to receive an instant health assessment. The system uses a **Random Forest Classifier** trained on clinical data to distinguish between healthy individuals and those at high risk of diabetes.

## 🛠️ Tech Stack & Tools

### **Core Backend**
- **Python:** The primary programming language for logic and data processing.
- **Scikit-Learn:** Used for implementing the **Random Forest** machine learning model and calculating accuracy metrics.
- **Pandas:** Handles data manipulation, cleaning, and transformation of the clinical dataset.

### **Frontend & UI**
- **[Streamlit](streamlit.io):** The framework used to convert Python scripts into a high-performance interactive web dashboard.
- **Custom CSS:** Injected to create a **Glassmorphism UI**, featuring blurred backgrounds, grey gradients, and responsive "Result Cards."
- **HTML:** Used for custom layout structuring within the Streamlit environment.

### **Performance Optimization**
- **Streamlit Caching (`@st.cache_data`):** Optimizes the app by storing the trained model and dataset in memory, ensuring the UI remains fast and responsive during user input changes.

## 📊 Features
- **Real-time Prediction:** Adjust sliders in the sidebar to see immediate health status updates.
- **Model Transparency:** Displays the current confidence (accuracy) score of the AI model.
- **Data Explorer:** An expandable section to view clinical training statistics and data visualizations (Bar Charts).
- **Patient Parameter Tracking:** A transposed data view to monitor current inputs against clinical averages.

## 📂 Dataset
The model is trained on the **Pima Indians Diabetes Dataset**, which includes:
- Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, and Age.

## ⚙️ How to Run
1. Ensure you have Python installed.
2. Install dependencies:
   ```bash
   pip install streamlit pandas scikit-learn
