# AI-Powered Sentiment Analysis System

## Project Overview

This project is a **Sentiment Analysis System** built using **Machine Learning** and **Natural Language Processing (NLP)**.
It predicts whether a given text expresses **Positive** or **Negative** sentiment.

## Technologies Used

* Python
* Pandas
* Scikit-learn
* TF-IDF Vectorization
* Logistic Regression
* Streamlit
* Matplotlib
* Seaborn

## Features

* Predicts sentiment of user-entered text
* Shows model evaluation metrics:

  * Accuracy
  * Precision
  * Recall
  * F1 Score
* Displays Confusion Matrix
* Shows confidence score for predictions

## Dataset

The project uses a sentiment dataset with two labels:

* `0` = Negative
* `1` = Positive

## Model Workflow

1. Load dataset
2. Preprocess text data
3. Convert text into numerical features using TF-IDF
4. Split data into training and testing sets
5. Train Logistic Regression model
6. Evaluate model performance
7. Deploy the model using Streamlit

## Model Performance

* Accuracy: 74.55%
* Precision: 74.58%
* Recall: 74.80%
* F1 Score: 74.69%

## How to Run the Project

1. Install required libraries:

   ```bash
   pip install pandas scikit-learn streamlit matplotlib seaborn
   ```

2. Run the Streamlit app:

   ```bash
   python -m streamlit run app.py
   ```

## Output

The application allows users to enter text and predicts whether the sentiment is Positive or Negative along with a confidence score.
