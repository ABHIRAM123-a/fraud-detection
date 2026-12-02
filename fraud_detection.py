import streamlit as st
import pandas as pd
import joblib
model = joblib.load("fraud_detection_model.pkl")
st.title("Fraud Detection")
st.markdown("please enter the transaction details to predict whether it is fraud or not")
st.divider()
transaction_type = st.selectbox("Transaction Type", ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"])
amount = st.number_input("Amount", min_value=0.0, value=1000.0)
oldbalanceOrg = st.number_input("Old Balance Org", min_value=0.0, value=10000.0)
newbalanceOrig = st.number_input("New Balance Org", min_value=0.0, value=9000.0)
oldbalanceDest = st.number_input("Old Balance Dest", min_value=0.0, value = 0.0)
newbalanceDest = st.number_input("New Balance Dest", min_value=0.0, value = 0.0)

if st.button("Predict"):
    input_data = pd.DataFrame({
        "type": [transaction_type],
        "amount": [amount],
        "oldbalanceOrg": [oldbalanceOrg],
        "newbalanceOrig": [newbalanceOrig],
        "oldbalanceDest": [oldbalanceDest],
        "newbalanceDest": [newbalanceDest]
    })
    prediction = model.predict(input_data)
    st.subheader(f"prediction: {int(prediction)}")
    if prediction == 1:
        st.error("The transaction is predicted to be FRAUDULENT.")
    else:
        st.success("The transaction is predicted to be LEGITIMATE.")