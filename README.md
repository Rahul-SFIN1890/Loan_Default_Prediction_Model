<div align="center">

# 🏦 Loan Default Prediction System

### Production-Ready Machine Learning Application for Loan Risk Assessment

Predict • Explain • Analyze • Deploy

---

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Machine%20Learning-success?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-purple?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blueviolet?style=for-the-badge)

</div>

---

# 📖 Overview

Loan Default Prediction System is a production-oriented Machine Learning application developed using **Python**, **FastAPI**, **Streamlit**, **Scikit-learn**, and **SHAP Explainability**.

The application predicts whether a customer is likely to default on a loan based on historical customer information.

The project demonstrates the complete Machine Learning lifecycle including:

- Data Validation
- Data Preprocessing
- Feature Engineering
- Model Training
- Model Evaluation
- Explainable AI
- FastAPI REST APIs
- Interactive Streamlit Dashboard

---

# 🎯 Objectives

The project aims to:

- Predict loan default probability.
- Build a production-ready ML application.
- Expose prediction APIs using FastAPI.
- Visualize predictions using Streamlit.
- Explain predictions using SHAP.
- Demonstrate an end-to-end deployment-ready ML workflow.

---

# ✨ Key Features

| Feature | Description |
|---------|-------------|
| 📂 Data Validation | Validate customer input before prediction |
| 🧹 Data Preprocessing | Handle missing values and transformations |
| ⚙️ Feature Engineering | Generate predictive features |
| 🤖 Model Prediction | Predict customer loan default |
| 🚀 FastAPI Backend | REST API for prediction |
| 🖥️ Streamlit Dashboard | Interactive prediction interface |
| 📈 SHAP Explainability | Explain prediction decisions |
| 📊 Feature Importance | Display most influential features |
| 📑 Prediction Reports | Generate prediction summaries |
| 📝 Logging | Centralized logging for debugging |

---

# 🏗️ System Architecture

```text
                         +----------------------+
                         |        User          |
                         +----------+-----------+
                                    │
                                    ▼
                        +------------------------+
                        | Streamlit Dashboard    |
                        +----------+-------------+
                                   │
                           HTTP Requests
                                   │
                                   ▼
                        +------------------------+
                        |     FastAPI Server     |
                        +----------+-------------+
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         ▼                         ▼                         ▼
 Data Validation        Feature Engineering         Model Loader
         │                         │                         │
         └─────────────────────────┼─────────────────────────┘
                                   ▼
                    Loan Default Prediction Model
                                   │
                                   ▼
                        SHAP Explainability Engine
                                   │
                                   ▼
                         Prediction Response API
```

---

# 🔄 End-to-End Workflow

```text
             Customer Input
                    │
                    ▼
           Data Validation
                    │
                    ▼
          Data Preprocessing
                    │
                    ▼
         Feature Engineering
                    │
                    ▼
          Feature Scaling
                    │
                    ▼
      Loan Default Prediction
                    │
                    ▼
       SHAP Explainability
                    │
                    ▼
      Streamlit Visualization
```

---

# 📊 Machine Learning Pipeline

The project follows a complete Machine Learning workflow:

```text
Dataset
   │
   ▼
Data Validation
   │
   ▼
Exploratory Data Analysis
   │
   ▼
Data Cleaning
   │
   ▼
Feature Engineering
   │
   ▼
Feature Scaling
   │
   ▼
Model Training
   │
   ▼
Model Evaluation
   │
   ▼
SHAP Explainability
   │
   ▼
FastAPI Prediction
   │
   ▼
Streamlit Dashboard
```
# 📦 Project Structure

```text
Loan_Default_Prediction_Model
│
├── README.md
├── requirements.txt
├── app/
│   ├── api.py
│   └── predict.py
│
├── dashboard/
│   ├── streamlit_app.py
│   └── test.ipynb
│
├── streamlit/
│   ├── app.py
│   └── shap_utils.py
│
├── src/
│   ├── data_validation/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── training/
│   ├── evaluation/
│   ├── explainability/
│   └── logger.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
└── logs/
```

---

# 🧩 Module Dependency Diagram

```text
                     Streamlit Dashboard
                              │
                       HTTP Requests
                              │
                              ▼
                       FastAPI (api.py)
                              │
                              ▼
                         predict.py
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
 Data Validation      Feature Engineering     Model Loading
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              ▼
                   Loan Default ML Model
                              │
                              ▼
                  SHAP Explainability Engine
                              │
                              ▼
                   Prediction API Response
                              │
                              ▼
                  Streamlit Dashboard Display
```

---

# 📂 Module Description

| Module | Responsibility |
|---------|----------------|
| **app/api.py** | Defines REST API routes for prediction requests. |
| **app/predict.py** | Loads trained models and generates loan default predictions. |
| **dashboard/** | Contains the Streamlit dashboard for interactive user predictions. |
| **streamlit/app.py** | User interface for interacting with the prediction API. |
| **streamlit/shap_utils.py** | Generates SHAP visualizations and explainability outputs. |
| **src/data_validation/** | Validates incoming datasets before processing. |
| **src/preprocessing/** | Cleans and transforms raw customer data. |
| **src/feature_engineering/** | Creates predictive features for model training and inference. |
| **src/training/** | Trains machine learning models using processed data. |
| **src/evaluation/** | Evaluates model performance using multiple metrics. |
| **src/explainability/** | Generates feature importance and SHAP explanations. |
| **src/logger.py** | Centralized logging for application events and debugging. |

---

# 🏛️ Project Architecture

The Loan Default Prediction System follows a layered architecture that separates the presentation layer, API layer, machine learning pipeline, and explainability components.

The Streamlit dashboard serves as the user interface and communicates with the FastAPI backend through HTTP requests. The backend preprocesses user inputs, performs feature engineering, loads the trained machine learning model, generates predictions, and computes SHAP explanations before returning the results to the dashboard.

This architecture ensures clear separation of responsibilities, making the application easier to maintain, test, and extend.

---

# ⚙️ Core Components

| Component | Purpose |
|-----------|---------|
| Data Validation | Ensures customer inputs are complete and valid. |
| Data Preprocessing | Cleans and transforms input data. |
| Feature Engineering | Creates derived features used by the model. |
| Machine Learning Model | Predicts loan default probability. |
| FastAPI Backend | Serves prediction requests through REST APIs. |
| Streamlit Dashboard | Provides an interactive user interface. |
| SHAP Explainability | Explains individual predictions using feature contributions. |
| Logging | Records application activity for debugging and monitoring. |

---

# 📊 Prediction Flow

```text
Customer Information
          │
          ▼
Input Validation
          │
          ▼
Feature Engineering
          │
          ▼
Feature Scaling
          │
          ▼
Machine Learning Model
          │
          ▼
Loan Default Prediction
          │
          ▼
SHAP Explainability
          │
          ▼
FastAPI Response
          │
          ▼
Streamlit Dashboard
```

---

# 📈 Model Explainability

The application integrates **SHAP (SHapley Additive exPlanations)** to improve model transparency.

SHAP provides:

- Feature contribution scores
- Global feature importance
- Local prediction explanations
- Customer-specific prediction insights

These explanations help users understand why the model predicted a customer as high or low risk.

# 💻 Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python 3.12 |
| Backend Framework | FastAPI |
| Frontend Framework | Streamlit |
| Machine Learning | Scikit-learn, LightGBM |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Plotly |
| Model Serialization | Pickle |
| Version Control | Git & GitHub |

---

# ⚙️ Installation

## Clone the Repository

```bash
git clone https://github.com/Rahul-SFIN1890/Loan_Default_Prediction_Model.git
```

Navigate to the project directory.

```bash
cd Loan_Default_Prediction_Model
```

---

## Create a Virtual Environment

### macOS / Linux

```bash
python3 -m venv venv

source venv/bin/activate
```

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the FastAPI Backend

```bash
uvicorn app.api:app --reload
```

The API will start at:

```
http://127.0.0.1:8000
```

Swagger Documentation:

```
http://127.0.0.1:8000/docs
```

---

## Run the Streamlit Dashboard

Open another terminal.

```bash
streamlit run streamlit/app.py
```

---

# 🚀 Usage Guide

### Step 1

Start the FastAPI backend.

---

### Step 2

Launch the Streamlit dashboard.

---

### Step 3

Enter customer loan information.

Examples include:

- Income
- Loan Amount
- Credit History
- Employment Status
- Age
- Existing Loans

---

### Step 4

Submit the prediction request.

The dashboard sends the request to the FastAPI backend.

---

### Step 5

The backend performs:

- Input Validation
- Feature Engineering
- Feature Scaling
- Loan Default Prediction
- SHAP Explainability

---

### Step 6

The dashboard displays:

- Prediction Result
- Default Probability
- SHAP Explanation
- Feature Importance

---

# 🌐 API Endpoints

| Method | Endpoint | Description |
|---------|----------|-------------|
| **POST** | `/predict` | Predict loan default risk |
| **GET** | `/docs` | Interactive Swagger API documentation |
| **GET** | `/openapi.json` | OpenAPI specification |

---

# 📈 Output

The application provides:

- Loan Default Prediction
- Risk Classification
- Prediction Probability
- SHAP Explainability
- Feature Importance
- API Response
- Interactive Dashboard

---

# 🌟 Project Highlights

- Production-ready FastAPI backend
- Interactive Streamlit dashboard
- End-to-end Machine Learning pipeline
- Modular architecture
- SHAP Explainability
- Feature Engineering
- Logging support
- REST API architecture
- Clean project structure

---

# 🔮 Future Enhancements

Potential improvements include:

- User authentication
- Batch prediction support
- Docker deployment
- CI/CD pipeline
- MLflow model tracking
- Model versioning
- Cloud deployment (AWS/Azure/GCP)
- Database integration
- Real-time monitoring
- Automated model retraining

---

# 📂 Sample Data

A sample input file (`sample_input_new.csv`) is included to help users test the prediction workflow.

> **Note:** The original training dataset is intentionally excluded from the repository because of its size. Use your own dataset if you wish to retrain the model.

---

# 📬 Contact

**Rahul Jha**

AI/ML Engineer

GitHub:
https://github.com/Rahul-SFIN1890

---

<div align="center">

### ⭐ Thank you for visiting this repository!

This project demonstrates a production-oriented Machine Learning application with FastAPI, Streamlit, and Explainable AI for loan default prediction.

</div>