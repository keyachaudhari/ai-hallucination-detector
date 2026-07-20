import joblib
import streamlit as st

# Page setup
st.set_page_config(
    page_title="AI Hallucination Detector",
    page_icon="🔎",
    layout="centered",
)

# Load the trained Logistic Regression model and TF-IDF vectorizer
@st.cache_resource
def load_files():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer


try:
    model, vectorizer = load_files()
except FileNotFoundError:
    st.error("The model or vectorizer file could not be found.")
    st.stop()

st.title("AI Hallucination Detector")

st.write(
    "Paste an AI-generated response below. Our Logistic Regression model "
    "will estimate whether it is faithful or potentially hallucinated."
)

user_input = st.text_area(
    "AI-generated response",
    height=200,
    placeholder="Paste the response here...",
)

if st.button("Analyze response", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a response before analyzing it.")
    else:
        text_vector = vectorizer.transform([user_input])
        prediction = model.predict(text_vector)[0]
        probabilities = model.predict_proba(text_vector)[0]
        confidence = float(max(probabilities))

        if prediction:
            st.error("Prediction: Potentially Hallucinated")
        else:
            st.success("Prediction: Faithful")

        st.metric("Model confidence", f"{confidence:.1%}")

        st.caption(
            "This prediction is produced by a machine-learning model and "
            "should not replace fact-checking or human review."
        )

st.divider()

st.subheader("About the model")
st.write(
    "The application uses a Logistic Regression classifier trained on "
    "TF-IDF text features from the RAGTruth dataset. During evaluation, "
    "the model achieved approximately 74% accuracy."
)
