import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# -----------------------------
# LOAD DATASET
# -----------------------------
loan_record = pd.read_csv("loan_approval.csv")

# -----------------------------
# HANDLE MISSING VALUES
# -----------------------------
loan_record["Income_Lakhs"] = loan_record["Income_Lakhs"].fillna(
    loan_record["Income_Lakhs"].mean()
)

loan_record["Credit_Score"] = loan_record["Credit_Score"].fillna(
    loan_record["Credit_Score"].mean()
)

loan_record["Existing_Loan"] = loan_record["Existing_Loan"].fillna(
    loan_record["Existing_Loan"].mode()[0]
)

loan_record["Loan_Amount_Lakhs"] = loan_record["Loan_Amount_Lakhs"].fillna(
    loan_record["Loan_Amount_Lakhs"].mean()
)

loan_record["Debt_to_Income_Pct"] = loan_record["Debt_to_Income_Pct"].fillna(
    loan_record["Debt_to_Income_Pct"].mean()
)

loan_record["Employment_Years"] = loan_record["Employment_Years"].fillna(
    loan_record["Employment_Years"].mean()
)

loan_record["Age"] = loan_record["Age"].fillna(
    loan_record["Age"].mean()
)

loan_record["Loan_Purpose"] = loan_record["Loan_Purpose"].fillna(
    loan_record["Loan_Purpose"].mode()[0]
)

loan_record["Approved"] = loan_record["Approved"].fillna(
    loan_record["Approved"].mode()[0]
)

# -----------------------------
# SAVE DROPDOWN VALUES
# -----------------------------
loan_purpose_options = sorted(
    loan_record["Loan_Purpose"].unique()
)

# -----------------------------
# ENCODE CATEGORICAL DATA
# -----------------------------
existing_loan_encoder = LabelEncoder()
purpose_encoder = LabelEncoder()

loan_record["Existing_Loan"] = existing_loan_encoder.fit_transform(
    loan_record["Existing_Loan"]
)

loan_record["Loan_Purpose"] = purpose_encoder.fit_transform(
    loan_record["Loan_Purpose"]
)

# -----------------------------
# FEATURES & TARGET
# -----------------------------
X = loan_record[
    [
        "Income_Lakhs",
        "Credit_Score",
        "Existing_Loan",
        "Loan_Amount_Lakhs",
        "Debt_to_Income_Pct",
        "Employment_Years",
        "Age",
        "Loan_Purpose",
    ]
]

y = loan_record["Approved"]

# -----------------------------
# TRAIN MODEL
# -----------------------------
model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)

model.fit(X, y)

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("🏦 Loan Approval Predictor")

st.write("Enter customer details below")

name = st.text_input("Enter Your Name")

income = st.number_input(
    "Income (Lakhs)",
    min_value=0.0,
    step=0.1
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900
)

existing_loan = st.radio(
    "Existing Loan",
    ["Yes", "No"]
)

loan_amount = st.number_input(
    "Loan Amount (Lakhs)",
    min_value=0.0,
    step=0.1
)

debt_income = st.number_input(
    "Debt To Income (%)",
    min_value=0.0,
    max_value=100.0
)

employment_years = st.number_input(
    "Employment Years",
    min_value=0.0,
    step=0.1
)

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100
)

loan_purpose = st.selectbox(
    "Loan Purpose",
    loan_purpose_options
)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Loan Status"):

    if name == "":
        st.warning("Please enter your name.")
    else:

        encoded_existing_loan = existing_loan_encoder.transform(
            [existing_loan]
        )[0]

        encoded_loan_purpose = purpose_encoder.transform(
            [loan_purpose]
        )[0]

        customer_data = pd.DataFrame(
            {
                "Income_Lakhs": [income],
                "Credit_Score": [credit_score],
                "Existing_Loan": [encoded_existing_loan],
                "Loan_Amount_Lakhs": [loan_amount],
                "Debt_to_Income_Pct": [debt_income],
                "Employment_Years": [employment_years],
                "Age": [age],
                "Loan_Purpose": [encoded_loan_purpose],
            }
        )

        prediction = model.predict(customer_data)[0]

        st.success(
            f"Thank You {name}!\n\n"
            f"Predicted Loan Status: {prediction}"
        )