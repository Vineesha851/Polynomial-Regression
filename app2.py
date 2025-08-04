import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Title
st.title("K-NN Classifier - Social Network Ads Prediction")

# Load dataset
dataset = pd.read_csv("Social_Network_Ads.csv")

# Features and target
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Train model
classifier = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)
classifier.fit(X_train, y_train)

# Input fields
st.subheader("Enter User Info")
age = st.slider("Age", 18, 60, 30)
salary = st.slider("Estimated Salary", 15000, 150000, 50000)

# Predict
if st.button("Predict"):
    input_data = sc.transform([[age, salary]])
    prediction = classifier.predict(input_data)[0]
    result = "Will Purchase" if prediction == 1 else "Won't Purchase"
    st.success(f"Prediction: {result}")

# Display Data (optional)
with st.expander("View Raw Dataset"):
    st.dataframe(dataset)
