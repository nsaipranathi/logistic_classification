import streamlit as st
import pandas as pd
import pickle
import sys
import importlib

# Import sklearn modules (use importlib to avoid static analysis issues)
try:
    _sk_model_selection = importlib.import_module("sklearn.model_selection")
    train_test_split = _sk_model_selection.train_test_split
    _sk_linear_model = importlib.import_module("sklearn.linear_model")
    LogisticRegression = _sk_linear_model.LogisticRegression
except Exception as e:
    print(f"Error: {e}")
    print("scikit-learn is not available. Please install it with: pip install scikit-learn")
    sys.exit(1)

# LOAD DATASET
df = pd.read_csv("data.csv")

# REMOVE UNNECESSARY COLUMNS
df.drop(["id", "Unnamed: 32"], axis=1, inplace=True)

# CONVERT TARGET VALUES
df["diagnosis"] = df["diagnosis"].map({
    "M": 1,
    "B": 0
})

# INPUT AND OUTPUT
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# TRAIN TEST SPLIT
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# TRAIN MODEL
model = LogisticRegression(max_iter=10000)

model.fit(x_train, y_train)

# CREATE PKL FILE
pickle.dump(model, open("logistic_model.pkl", "wb"))

# LOAD PKL FILE
loaded_model = pickle.load(open("logistic_model.pkl", "rb"))

# TITLE
st.title("Breast Cancer Prediction App")

st.write("Enter the values below:")

# USER INPUTS
inputs = []

for column in X.columns:
    value = st.number_input(f"Enter {column}")
    inputs.append(value)

# PREDICT BUTTON
if st.button("Predict"):

    prediction = loaded_model.predict([inputs])

    if prediction[0] == 1:
        st.error("Malignant Cancer")
    else:
        st.success("Benign Cancer")