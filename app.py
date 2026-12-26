import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.joblib")

st.title("Titanic Survival Prediction")
st.write("Predict passenger survival using Machine Learning.")

pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.selectbox("Gender", ["Female", "Male"])
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare", 0, 500, 30)

if st.button("Predict"):
    gender = 1 if sex == "Female" else 0
    data = pd.DataFrame(
        [[pclass, gender, age, fare]],
        columns=["pclass", "sex", "age", "fare"]
    )
    prediction = model.predict(data)[0]

    if prediction == 1:
        st.success("Prediction: Survived")
    else:
        st.error("Prediction: Not Survived")
