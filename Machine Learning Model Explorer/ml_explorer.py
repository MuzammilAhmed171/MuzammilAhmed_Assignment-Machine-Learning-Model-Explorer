import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

st.title("Simple ML Model Explorer")

st.write("Upload a CSV file to train models.")

file = st.file_uploader("Choose CSV", type="csv")

if file:
    df = pd.read_csv(file)
    st.write("First 5 rows:", df.head())
    st.write("Shape:", df.shape)

    target_col = st.selectbox("Select Target Variable", df.columns)
    algo = st.selectbox("Which Model?", ["Logistic Regression", "Random Forest", "SVM"])

    est = 50
    if algo == "Random Forest":
        est = st.slider("Trees", 10, 100, 50)
    
    if st.button("Run Training"):
        X = df.drop(target_col, axis=1)
        y = df[target_col]

        # handling text columns
        for col in X.columns:
            if X[col].dtype == 'object':
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col])
        
        if y.dtype == 'object':
             le_y = LabelEncoder()
             y = le_y.fit_transform(y)

        xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)

        model = None
        if algo == "Logistic Regression":
            model = LogisticRegression()
        elif algo == "Random Forest":
            model = RandomForestClassifier(n_estimators=est)
        else:
            model = SVC()
        
        model.fit(xtrain, ytrain)
        predictions = model.predict(xtest)

        acc = accuracy_score(ytest, predictions)
        st.write(f"Accuracy achieved: {acc}")
        
        st.write("Confusion Matrix:")
        cm = confusion_matrix(ytest, predictions)
        st.write(cm)

        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', ax=ax)
        st.pyplot(fig)
