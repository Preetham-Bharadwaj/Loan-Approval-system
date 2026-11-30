from pathlib import Path
import math
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LoanSense | Loan Eligibility", layout="wide")

# Native widgets retain their keyboard support and use the configured theme.
st.markdown("""<style>
.block-container {max-width: 1080px; padding-top: 2rem; padding-bottom: 2rem;}
[data-testid="stForm"] {border-radius: 12px; padding: 1.25rem;}
[data-testid="stWidgetLabel"] p {font-weight: 600; font-size: 0.96rem; opacity: 1;}
[data-testid="stCaptionContainer"] p {opacity: 1; color: inherit;}
.stFormSubmitButton button {min-height: 3rem; font-weight: 650;}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).resolve().parent / "models.pkl")

st.title("LoanSense | Loan Eligibility")
st.write("Enter your applicant and loan details to receive an estimated eligibility assessment.")

try:
    bundle = load_bundle()
except Exception as exc:
    st.error(f"Unable to load the saved models: {exc}")
    st.info("Check models.pkl and the installed requirements, including scikit-learn 1.6.1.")
    st.stop()

models = bundle["models"]
features = bundle["feature_columns"]
options = bundle["category_options"]
defaults = bundle["defaults"]
metrics = pd.DataFrame(bundle["metrics"]).T
best = metrics["Accuracy"].idxmax()
model = models[best]

sections = {
    "Personal information": ["Age", "Gender", "Marital_Status", "Dependents", "Education_Level"],
    "Employment and income": ["Employment_Status", "Employer_Category", "Applicant_Income", "Coapplicant_Income"],
    "Financial information": ["Credit_Score", "Existing_Loans", "DTI_Ratio", "Savings", "Collateral_Value"],
    "Loan details": ["Loan_Amount", "Loan_Term", "Loan_Purpose", "Property_Area"],
}
assigned = {field for fields in sections.values() for field in fields}
extra = [field for field in features if field not in assigned]
if extra:
    sections["Additional information"] = extra

labels = {"DTI_Ratio": "Debt-to-income ratio (DTI)", "Coapplicant_Income": "Co-applicant income", "Applicant_Income": "Applicant income", "Employer_Category": "Employer category", "Existing_Loans": "Existing loans", "Loan_Term": "Loan term", "Collateral_Value": "Collateral value"}
integers = {"Age", "Dependents", "Credit_Score", "Existing_Loans", "Loan_Term"}
values = {}



with st.form("eligibility", clear_on_submit=False):
    for section, fields in sections.items():
        fields = [field for field in fields if field in features]
        if not fields:
            continue
        st.subheader(section)
        cols = st.columns(2, gap="medium")
        for i, field in enumerate(fields):
            with cols[i % 2]:
                label = labels.get(field, field.replace("_", " ").capitalize())
                if field in options:
                    values[field] = st.selectbox(label, options[field], key=field)
                else:
                    default = float(defaults.get(field, 0))
                    default = max(0.0, default) if math.isfinite(default) else 0.0
                    if field in integers:
                        values[field] = st.number_input(label, min_value=0, value=int(default), step=1, key=field)
                    else:
                        values[field] = st.number_input(label, min_value=0.0, value=default, step=0.01 if field == "DTI_Ratio" else 100.0, format="%.2f", key=field)
        st.divider()
    submitted = st.form_submit_button("Check eligibility", type="primary", use_container_width=True)

if submitted:
    st.session_state.pop("assessment", None)
    if any(values.get(field, 1) <= 0 for field in ("Loan_Amount", "Loan_Term")):
        st.error("Enter a loan amount and loan term greater than zero.")
    else:
        try:
            row = pd.DataFrame([values], columns=features)
            prediction = model.predict(row)[0]
            score = float(model.predict_proba(row)[0][list(model.classes_).index("Yes")])
            st.session_state["assessment"] = (prediction, score)
        except Exception as exc:
            st.error(f"Unable to calculate eligibility: {exc}")

if "assessment" in st.session_state:
    prediction, score = st.session_state["assessment"]
    st.subheader("Eligibility assessment")
    with st.container(border=True):
        if prediction == "Yes":
            st.success("Your profile is predicted to be eligible.")
        else:
            st.warning("Your profile is predicted to be less likely to qualify.")
        st.metric("Model-estimated approval score", f"{score:.1%}")
        st.progress(score)
        st.write("This is an estimate for your last submitted details, not a calibrated probability or a lender's decision.")

with st.expander("Model performance and methodology"):
    st.write(f"**Selected model:** {best} (highest saved test accuracy)")
    st.dataframe(metrics.style.format("{:.2%}"), use_container_width=True)
    st.bar_chart(metrics)
    st.write("The three saved classifiers use preprocessing pipelines for imputation, encoding and scaling. No retraining takes place in this app.")
    st.write("The saved model requires demographic inputs and has not been validated for lending fairness. Independent validation is needed before real-world use.")

st.divider()

