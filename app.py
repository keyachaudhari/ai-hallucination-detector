import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.title("AI Hallucination Detector")

# --- Load dataset ---
df = pd.read_json("dataset/response.jsonl", lines=True)
st.write("Dataset preview:", df.head())

# --- Add hallucination column ---
df["has_hallucination"] = df["labels"].apply(lambda x: len(x) > 0)

# --- Plot hallucinations by model ---
hallucinations = df.groupby("model")["has_hallucination"].sum().sort_values(ascending=False)
fig, ax = plt.subplots()
hallucinations.plot(kind="bar", ax=ax)
plt.title("Number of Hallucinated Responses by Model")
plt.xlabel("Model")
plt.ylabel("Hallucinated Responses")
plt.xticks(rotation=45, ha="right")
st.pyplot(fig)

# --- Train/test split ---
X = df["response"]
y = df["has_hallucination"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(stop_words="english")
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# --- Logistic Regression ---
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)

st.subheader("Logistic Regression Results")
st.write("Accuracy:", accuracy_score(y_test, lr_predictions))
st.text(classification_report(y_test, lr_predictions))
st.write("Confusion Matrix:", confusion_matrix(y_test, lr_predictions))

# --- Decision Tree ---
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_predictions = dt_model.predict(X_test)

st.subheader("Decision Tree Results")
st.write("Accuracy:", accuracy_score(y_test, dt_predictions))
st.text(classification_report(y_test, dt_predictions))
st.write("Confusion Matrix:", confusion_matrix(y_test, dt_predictions))

# --- Interactive classifier ---
st.subheader("Try it yourself")
user_input = st.text_input("Enter a claim:")
if st.button("Classify with Logistic Regression"):
    user_vec = vectorizer.transform([user_input])
    prediction = lr_model.predict(user_vec)
    st.write("Prediction:", "Hallucination" if prediction[0] else "Faithful")

if st.button("Classify with Decision Tree"):
    user_vec = vectorizer.transform([user_input])
    prediction = dt_model.predict(user_vec)
    st.write("Prediction:", "Hallucination" if prediction[0] else "Faithful")

