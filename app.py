import streamlit as st
import joblib
import numpy as np
st.set_page_config(page_title="Salary Prediction",layout="centered")
model=joblib.load("Salary_Training_Model.pkl")
st.title("Salary Prediction App")
st.write("Predict Salary based on years of professional experiance")
st.sidebar.header("Employee Information")
exp=st.sidebar.number_input("Years of Experiance",min_value=20,max_value=60,step=1)
if st.button("Predict Salary"):
    input=np.array([[exp]])
    pred=model.predict(input)
    # to display the result
    st.success(f"predicted salary={pred}")
