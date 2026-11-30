
from pathlib import Path
import math
import joblib
import pandas as pd
import streamlit as st


# Page configuration
st.set_page_config(
    page_title="FinEligibility | Loan Eligibility",
    layout="wide"
)


# UI styling
st.markdown("""
<style>

.block-container {
    max-width: 1080px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stForm"] {
    border-radius: 12px;
    padding: 1.25rem;
}

[data-testid="stWidgetLabel"] p {
    font-weight: 600;
    font-size: 0.96rem;
    opacity: 1;
}

[data-testid="stCaptionContainer"] p {
    opacity: 1;
    color: inherit;
}

.stFormSubmitButton button {
    min-height: 3rem;
    font-weight: 650;
}

</style>
""", unsafe_allow_html=True)


# Load trained models
@st.cache_resource
def load_bundle():
    return joblib.load(
        Path(__file__).resolve().parent / "models.pkl"
    )


# Application heading
st.title("FinEligibility")

st.write(
    "Loan Eligibility Prediction System"
)

st.caption(
    "Enter your applicant and loan details "
    "to check your estimated loan eligibility."
)


# Load model bundle
try:
    bundle = load_bundle()

except Exception as exc:
    st.error(f"Unable to load the saved models: {exc}")

    st.info(
        "Check models.pkl and the installed requirements, "
        "including scikit-learn 1.6.1."
    )

    st.stop()


# Extract saved model information
models = bundle["models"]
features = bundle["feature_columns"]
options = bundle["category_options"]
defaults = bundle["defaults"]

metrics = pd.DataFrame(bundle["metrics"]).T


# Select the best-performing model
best = metrics["Accuracy"].idxmax()

model = models[best]


# Organize input fields
sections = {

    "Personal information": [
        "Age",
        "Gender",
        "Marital_Status",
        "Dependents",
        "Education_Level"
    ],

    "Employment and income": [
        "Employment_Status",
        "Employer_Category",
        "Applicant_Income",
        "Coapplicant_Income"
    ],

    "Financial information": [
        "Credit_Score",
        "Existing_Loans",
        "DTI_Ratio",
        "Savings",
        "Collateral_Value"
    ],

    "Loan details": [
        "Loan_Amount",
        "Loan_Term",
        "Loan_Purpose",
        "Property_Area"
    ]
}


# Include additional model features if required
assigned = {
    field
    for fields in sections.values()
    for field in fields
}

extra = [
    field
    for field in features
    if field not in assigned
]

if extra:
    sections["Additional information"] = extra


# User-friendly field labels
labels = {

    "DTI_Ratio": "Debt-to-income ratio (DTI)",

    "Coapplicant_Income": "Co-applicant income",

    "Applicant_Income": "Applicant income",

    "Employer_Category": "Employer category",

    "Existing_Loans": "Existing loans",

    "Loan_Term": "Loan term",

    "Collateral_Value": "Collateral value"
}


# Integer input fields
integers = {
    "Age",
    "Dependents",
    "Credit_Score",
    "Existing_Loans",
    "Loan_Term"
}


values = {}




# Applicant information form
with st.form(
    "eligibility",
    clear_on_submit=False
):

    for section, fields in sections.items():

        fields = [
            field
            for field in fields
            if field in features
        ]

        if not fields:
            continue

        st.subheader(section)

        cols = st.columns(
            2,
            gap="medium"
        )

        for i, field in enumerate(fields):

            with cols[i % 2]:

                label = labels.get(
                    field,
                    field.replace("_", " ").capitalize()
                )

                # Categorical inputs
                if field in options:

                    values[field] = st.selectbox(
                        label,
                        options[field],
                        key=field
                    )

                # Numerical inputs
                else:

                    default = float(
                        defaults.get(field, 0)
                    )

                    default = (
                        max(0.0, default)
                        if math.isfinite(default)
                        else 0.0
                    )

                    if field in integers:

                        values[field] = st.number_input(
                            label,
                            min_value=0,
                            value=int(default),
                            step=1,
                            key=field
                        )

                    else:

                        values[field] = st.number_input(
                            label,
                            min_value=0.0,
                            value=default,
                            step=(
                                0.01
                                if field == "DTI_Ratio"
                                else 100.0
                            ),
                            format="%.2f",
                            key=field
                        )

        st.divider()


    submitted = st.form_submit_button(
        "Check Loan Eligibility",
        type="primary",
        use_container_width=True
    )


# Generate prediction
if submitted:

    st.session_state.pop(
        "assessment",
        None
    )

    # Validate loan amount and term
    if any(
        values.get(field, 1) <= 0
        for field in ("Loan_Amount", "Loan_Term")
    ):

        st.error(
            "Enter a loan amount and loan term "
            "greater than zero."
        )

    else:

        try:

            input_df = pd.DataFrame(
                [values],
                columns=features
            )

            prediction = model.predict(
                input_df
            )[0]

            score = float(
                model.predict_proba(input_df)[0][
                    list(model.classes_).index("Yes")
                ]
            )

            st.session_state["assessment"] = (
                prediction,
                score
            )

        except Exception as exc:

            st.error(
                f"Unable to calculate eligibility: {exc}"
            )


# Display eligibility results
if "assessment" in st.session_state:

    prediction, score = st.session_state["assessment"]

    st.subheader("Eligibility Assessment")

    with st.container(border=True):

        if prediction == "Yes":

            st.success(
                "Your profile is predicted to be "
                "eligible for the loan."
            )

        else:

            st.warning(
                "Your profile is predicted to be "
                "less likely to qualify for the loan."
            )

        st.metric(
            "Model-Estimated Approval Score",
            f"{score:.1%}"
        )

        st.progress(score)

        st.caption(
            "This score is an estimate based on your "
            "last submitted details and is not a calibrated "
            "probability. Final loan approval is subject "
            "to the lender's verification and lending criteria."
        )


# Machine learning model analytics
with st.expander(
    "Model Performance and Methodology"
):

    st.write(
        f"**Selected Model:** {best}"
    )

    st.caption(
        "The model is automatically selected based "
        "on the highest recorded test accuracy."
    )

    st.dataframe(
        metrics.style.format("{:.2%}"),
        use_container_width=True
    )

    st.bar_chart(metrics)

    st.markdown("#### Machine Learning Models")

    st.markdown("""
    - **Logistic Regression:** Predicts loan eligibility
      using a probabilistic classification approach.

    - **K-Nearest Neighbors:** Classifies applicants
      based on similar applicant profiles.

    - **Gaussian Naive Bayes:** Estimates eligibility
      using probabilistic feature distributions.
    """)

    st.markdown("#### Preprocessing Pipeline")

    st.write(
        "The trained models use automated missing value "
        "imputation, categorical encoding and numerical "
        "feature scaling."
    )

    st.write(
        "Predictions are generated using pre-trained "
        "models without retraining."
    )

    st.caption(
        "The models have not been independently validated "
        "for lending fairness or production lending decisions."
    )


# Footer
st.divider()

st.caption(
    "FinEligibility | Machine Learning-Based "
)
