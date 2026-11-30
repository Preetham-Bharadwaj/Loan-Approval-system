
# FinEligibility – Loan Eligibility Prediction System

FinEligibility is a machine learning-based web application designed to assess loan eligibility using an applicant's personal, financial and employment information.

The application analyses factors such as income, credit score, savings, employment status, existing loans and debt-to-income ratio to estimate loan eligibility.

Three machine learning algorithms are trained and evaluated, and the best-performing model is automatically selected to generate predictions through a user-friendly Streamlit interface.

## Features

- Real-time loan eligibility prediction.
- Model-estimated loan approval score.
- Automatic selection of the best-performing ML model.
- Comparison of machine learning model performance.
- Automated data preprocessing.
- Interactive and user-friendly application form.
- Predictions using pre-trained machine learning models.
- Responsive interface with a consistent light theme.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Model serialization |
| Streamlit | Web application development |
| Google Colab | Model training and evaluation |
| GitHub | Version control |

## Machine Learning Models

Three supervised machine learning classification algorithms are used to predict loan eligibility.

### Logistic Regression

Logistic Regression is a binary classification algorithm that estimates the probability of an applicant receiving loan approval.

The algorithm uses a sigmoid function to convert a weighted combination of input features into a probability between 0 and 1.

It is suitable for binary classification problems and helps identify relationships between applicant characteristics and loan approval.

### K-Nearest Neighbors (KNN)

KNN predicts loan eligibility by comparing an applicant's characteristics with similar applicants in the training dataset.

The model identifies the five nearest data points and determines the predicted class through majority voting.

Feature scaling is applied to prevent variables with larger numerical values from dominating distance calculations.

### Gaussian Naive Bayes

Gaussian Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem.

It estimates the likelihood of loan approval based on applicant features, assuming conditional independence between features and Gaussian feature distributions within each class.

It provides a computationally efficient approach to classification.

## Project Methodology

### 1. Exploratory Data Analysis

Exploratory data analysis was performed to understand the dataset and identify relationships between applicant characteristics and loan approval.

The analysis includes:

- Target class distribution.
- Applicant and co-applicant income analysis.
- Categorical feature distribution.
- Credit score analysis.
- Outlier detection using box plots.
- Correlation analysis.
- Financial characteristics and loan approval patterns.

### 2. Data Preprocessing

The dataset is prepared for machine learning using the following preprocessing techniques:

- Mean imputation for missing numerical values.
- Mode imputation for missing categorical values.
- Removal of irrelevant identifiers.
- One-Hot Encoding for categorical features.
- StandardScaler for numerical features.
- Separation of independent features and target variable.
- An 80:20 training and testing split.

Scikit-learn pipelines ensure consistent preprocessing during model training and prediction.

### 3. Model Training and Evaluation

Logistic Regression, K-Nearest Neighbors and Gaussian Naive Bayes are trained using the training dataset.

Model performance is assessed using classification metrics such as accuracy and F1 score.

The application compares the saved evaluation metrics and automatically selects the model with the highest recorded accuracy.

### 4. Model Serialization

The trained models, preprocessing pipelines, feature information and evaluation metrics are stored in a single models.pkl file using Joblib.

This allows the application to load the trained models and generate predictions without retraining them.

### 5. Application Development

The user interface is developed using Streamlit.

Applicant information is organized into four main sections:

- Personal information
- Employment and income
- Financial information
- Loan details

The submitted information is processed through the saved preprocessing pipeline and passed to the selected machine learning model.

The application displays the predicted eligibility status and model-estimated approval score.

## System Workflow

    Loan Dataset
         |
    Exploratory Data Analysis
         |
    Train-Test Split
         |
    Preprocessing and Model Training
         |
    Model Evaluation
         |
    Best Model Selection
         |
    Model Serialization (models.pkl)
         |
    Streamlit Application
         |
    Applicant Information
         |
    Loan Eligibility Prediction

## Project Structure

    FinEligibility/
    |
    |-- .streamlit/
    |   |-- config.toml
    |
    |-- app.py
    |-- models.pkl
    |-- requirements.txt
    |-- README.md

- app.py: User interface and prediction logic.
- models.pkl: Trained ML models and preprocessing pipelines.
- requirements.txt: Required Python libraries.
- config.toml: Streamlit theme configuration.
- README.md: Project documentation.

## Installation and Setup

Clone the repository:

    git clone <repository-url>

Navigate to the project directory:

    cd FinEligibility

Install the required dependencies:

    pip install -r requirements.txt

Run the Streamlit application:

    streamlit run app.py

The application will be available at:

    http://localhost:8501

## How It Works

1. The applicant enters personal, employment, financial and loan-related information.
2. The application converts the submitted information into a Pandas DataFrame.
3. The saved preprocessing pipeline transforms the input features.
4. The best-performing machine learning model processes the transformed data.
5. The model generates an eligibility prediction and approval score.
6. The application displays the results through the Streamlit interface.

## Future Enhancements

- Explainable AI using SHAP.
- Hyperparameter tuning and cross-validation.
- Credit risk classification.
- EMI and loan affordability calculator.
- Additional machine learning algorithms.
- Model fairness and bias analysis.
- Probability calibration.
- Downloadable eligibility assessment reports.

## Conclusion

FinEligibility integrates data analysis, machine learning and web application development to provide a data-driven approach to loan eligibility assessment.

By comparing multiple classification algorithms and integrating the selected model into a user-friendly application, the project implements an end-to-end machine learning workflow for a financial technology use case.

The predicted eligibility status and approval score are estimates based on the trained model. Final loan approval depends on the lender's verification and lending criteria.
