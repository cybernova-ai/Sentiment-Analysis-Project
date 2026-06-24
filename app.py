import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------
st.set_page_config(
    page_title="AI-Powered Sentiment Analysis",
    page_icon="🤖",
    layout="centered"
)

# -----------------------------------
# TITLE
# -----------------------------------
st.title("🤖 AI-Powered Sentiment Analysis System")

st.markdown("""
### Project Description

This application uses **Machine Learning** and **Natural Language Processing (NLP)**
to analyze text and predict whether the sentiment is:

- 😊 Positive
- 😞 Negative

### Technologies Used
- Python
- Pandas
- Scikit-Learn
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
""")

# -----------------------------------
# LOAD DATASET
# -----------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/train_data.csv")
    df = df.sample(20000, random_state=42)
    return df

df = load_data()

# -----------------------------------
# DATA PREPARATION
# -----------------------------------
X = df["sentence"]
y = df["sentiment"]

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# MODEL TRAINING
# -----------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -----------------------------------
# MODEL EVALUATION
# -----------------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

st.subheader("📊 Model Evaluation Metrics")

st.write(f"Accuracy : {accuracy * 100:.2f}%")
st.write(f"Precision: {precision * 100:.2f}%")
st.write(f"Recall   : {recall * 100:.2f}%")
st.write(f"F1 Score : {f1 * 100:.2f}%")

# -----------------------------------
# CONFUSION MATRIX
# -----------------------------------
st.subheader("📈 Confusion Matrix")

cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots(figsize=(5, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"],
    ax=ax
)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

st.pyplot(fig)

# -----------------------------------
# SENTIMENT PREDICTION
# -----------------------------------
st.subheader("📝 Sentiment Prediction")

user_text = st.text_area(
    "Enter a sentence:",
    placeholder="Example: I love this movie"
)

if st.button("Predict Sentiment"):

    if user_text.strip() == "":
        st.warning("Please enter some text.")

    else:

        user_vector = vectorizer.transform([user_text])

        prediction = model.predict(user_vector)

        probabilities = model.predict_proba(user_vector)

        confidence = max(probabilities[0]) * 100

        st.markdown("### Prediction Result")

        if prediction[0] == 1:
            st.success("😊 Positive Sentiment")
        else:
            st.error("😞 Negative Sentiment")

        st.info(f"🎯 Confidence Score: {confidence:.2f}%")

# -----------------------------------
# FOOTER
# -----------------------------------
st.markdown("---")
st.markdown(
    "Developed using Machine Learning, NLP, TF-IDF, Logistic Regression and Streamlit."
)