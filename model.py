import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("Loading dataset...")

df = pd.read_csv("data/train_data.csv")

df = df.sample(20000, random_state=42)

X = df["sentence"]
y = df["sentiment"]

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Test your own sentence
user_text = input("\nEnter a sentence: ")

user_vector = vectorizer.transform([user_text])

prediction = model.predict(user_vector)

if prediction[0] == 1:
    print("Sentiment: POSITIVE 😊")
else:
    print("Sentiment: NEGATIVE 😞")