
# FinEligibility – Loan Eligibility Prediction System

FinEligibility is a machine learning-based web application that predicts loan eligibility based on an applicant's personal, financial and employment information.

The application analyses factors such as income, credit score, savings, employment status and debt-to-income ratio to estimate loan eligibility.

## Live Application

[Access FinEligibility](https://loan-approval-system-pree.streamlit.app/)

## Features

- Real-time loan eligibility prediction.
- Estimated loan approval score.
- Automatic selection of the best-performing ML model.
- Machine learning model performance comparison.
- Automated data preprocessing.
- Simple and user-friendly interface.

## Machine Learning Models

Three classification algorithms were trained and evaluated:

- **Logistic Regression:** Predicts loan eligibility using the probability of binary classification.
- **K-Nearest Neighbors (KNN):** Predicts eligibility by comparing applicants with similar profiles.
- **Gaussian Naive Bayes:** Uses probabilistic classification to estimate loan eligibility based on applicant features.

The model with the highest recorded test accuracy is automatically selected for prediction.

## Project Workflow

1. Data collection and exploratory data analysis.
2. Missing value handling and data preprocessing.
3. Categorical encoding and numerical feature scaling.
4. Model training using an 80:20 train-test split.
5. Model evaluation using accuracy and F1 score.
6. Saving trained models using Joblib.
7. Streamlit application development and cloud deployment.

## How It Works

The user enters their personal, financial, employment and loan details through the application.

The input data is transformed using the saved preprocessing pipeline and passed to the selected machine learning model. The application then displays the predicted eligibility status and estimated approval score.

## Tech Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Google Colab
- GitHub
- Streamlit Community Cloud

## Project Structure

    FinEligibility/
    ├── .streamlit/
    │   └── config.toml
    ├── app.py
    ├── models.pkl
    ├── requirements.txt
    └── README.md

## Run Locally

Clone the repository:

    git clone https://github.com/Preetham-Bharadwaj/Loan-Approval-system.git

Navigate to the project directory:

    cd Loan-Approval-system

Install the dependencies:

    pip install -r requirements.txt

Run the application:

    streamlit run app.py

## Future Enhancements

- Explainable AI using SHAP.
- Advanced credit risk assessment.
- Hyperparameter optimization.
- EMI and loan affordability calculator.
- Model fairness and bias analysis.

## Disclaimer

The application provides a machine learning-based eligibility estimate. Final loan approval depends on the lender's verification and lending criteria.
