
import streamlit as st
import pandas as pd
import joblib

#load model and processing
best_model, scaler, feature_columns, label_encoders = joblib.load("xgb_model.pkl")
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

st.title("Telco Customer Churn Prediction")
st.write("Fill in the customer details below to predict churn probability.")

# user input
tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=840.0)

gender = st.selectbox("Gender", ["Male", "Female"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])


user_input_dict = dict.fromkeys(feature_columns, 0)

user_input_dict['tenure'] = tenure
user_input_dict['MonthlyCharges'] = monthly_charges
user_input_dict['TotalCharges'] = total_charges


if f"gender_{gender}" in feature_columns:
    user_input_dict[f"gender_{gender}"] = 1


if f"InternetService_{internet_service}" in feature_columns:
    user_input_dict[f"InternetService_{internet_service}"] = 1


if f"Contract_{contract}" in feature_columns:
    user_input_dict[f"Contract_{contract}"] = 1


if f"PaymentMethod_{payment_method}" in feature_columns:
    user_input_dict[f"PaymentMethod_{payment_method}"] = 1


if f"PaperlessBilling_{paperless_billing}" in feature_columns:
    user_input_dict[f"PaperlessBilling_{paperless_billing}"] = 1


user_input_df = pd.DataFrame([user_input_dict])


user_input_df[numeric_cols] = scaler.transform(user_input_df[numeric_cols])


if st.button("Predict Churn"):
    pred_class = best_model.predict(user_input_df)[0]
    pred_prob = best_model.predict_proba(user_input_df)[0][1]

    if pred_class == 1:
        st.error(f"⚠️ Customer is likely to Leave! (Probability: {pred_prob:.2f})")
    else:
        st.success(f"✅ Customer is unlikely to Stay. (Probability: {pred_prob:.2f})")
