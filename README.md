# AI-Powered Customer Churn Prediction & Retention Analytics

## Project Overview

This project is an AI-powered customer churn prediction and retention analytics application built using Python, Machine Learning, Streamlit, and Google Gemini AI.

The system analyzes customer data, predicts the likelihood of customer churn, classifies customers into risk categories, and provides AI-generated retention strategies to help businesses improve customer retention.

The project uses the IBM Telco Customer Churn dataset to perform data analysis, visualization, machine learning model development, and customer risk prediction.

## Key Features

- **Customer Churn Prediction:** Predicts customer churn using a Machine Learning model.
- **Customer Risk Classification:** Classifies customers into High Risk and Low Risk categories.
- **Interactive Dashboard:** Displays customer insights and business analytics using interactive visualizations.
- **Gemini AI Assistant:** Generates customer-specific churn insights and retention recommendations.
- **Retention Analytics:** Helps identify customers who may require retention-focused actions.
- **New Customer Prediction:** Allows users to upload new customer CSV files and generate churn predictions.
- **Upload History:** Maintains records of previous prediction batches.
- **PDF Reports:** Generates downloadable customer analysis reports.

## Machine Learning Model

The project uses a Random Forest Classifier with a Scikit-learn Pipeline.

**Model Configuration:**
- Algorithm: Random Forest Classifier
- Number of Estimators: 100
- Maximum Depth: 10
- Random State: 42
- Train-Test Split: 80:20
- Selected Prediction Threshold: 0.4

### Model Evaluation

The model was evaluated using the following performance metrics:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 78.28% |
| Precision | 58.21% |
| Recall | 64.44% |
| F1 Score | 61.17% |
| ROC-AUC Score | 83.94% |
| PR-AUC Score | 65.26% |

## Exploratory Data Analysis

The project includes Exploratory Data Analysis (EDA) to understand customer behavior and identify churn patterns.

Key analysis areas include:
- Customer demographics
- Contract types
- Payment methods
- Internet services
- Monthly and total charges
- Customer tenure
- Churn distribution
- Feature importance

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Plotly |
| Dashboard | Streamlit |
| Generative AI | Google Gemini API |
| Database Query Language | SQL |
| Model Persistence | Joblib |
| PDF Generation | ReportLab |
| Environment Management | Python Virtual Environment |

## Project Structure

```text
Customer_Churn_Prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── assets/
│   └── gemini_robot.png
│
├── dataset/
│   ├── Telco-Customer-Churn.csv
│   └── cleaned_telco_churn.csv
│
├── models/
│   └── customer_churn_model.joblib
│
├── outputs/
│   └── customer_risk_predictions.csv
│
├── notebooks/
│   ├── 01_Data_Understanding_and_Cleaning.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_ML_Data_Understanding_and_Preparation.ipynb
│   └── 04_Generative_AI_Learning.ipynb
│
└── sql/
    ├── 01_Data_Validation.sql
    ├── 02_Basic_Analysis.sql
    ├── 03_Aggregations.sql
    ├── 04_Customer_Segmentation.sql
    ├── 05_Advanced_SQL.sql
    └── 06_Business_Analysis.sql
```

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/KajalBamane/AI-Powered-Customer-Churn-Prediction-Retention-Analytics.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Powered-Customer-Churn-Prediction-Retention-Analytics
```

### 3. Create and Activate Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Gemini API Key

Create a `.env` file in the project root directory and add your Google Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Keep your API key private. Do not upload the `.env` file to GitHub.

### 6. Run the Application

```bash
streamlit run app.py
```

## Future Enhancements

- Model performance optimization.
- Advanced customer segmentation.
- Improved retention strategy recommendations.
- Additional business intelligence features.

## Author

**Kajal Bamane**

Master of Computer Applications (MCA)

**Skills:** Python | SQL | Machine Learning | Data Analytics | Power BI | Tableau | Generative AI

GitHub: [KajalBamane](https://github.com/KajalBamane)

---

*This project demonstrates the practical application of Machine Learning, Data Analytics, and Generative AI to solve a real-world business problem.*