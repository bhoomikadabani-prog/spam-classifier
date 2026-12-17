
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Dataset path
DATA_PATH = "data/spam.csv"

# 2. Load dataset
# Original SMS Spam Collection is tab-separated
df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="latin-1"
)

# 3. Clean dataset
df = df[["label", "message"]].dropna()

df["label"] = df["label"].astype(str).str.strip().str.lower()

df = df[df["label"].isin(["ham", "spam"])]

# Convert labels into numbers
# ham = 0, spam = 1
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

X = df["message"].astype(str)
y = df["label"]

print("Dataset loaded successfully!")
print("Total messages:", len(df))

print("\nClass Distribution:")
print(y.value_counts())

# 4. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Create TF-IDF and Naive Bayes pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000
    )),
    ("classifier", MultinomialNB())
])

# 6. Train the model
print("\nTraining model...")

model.fit(X_train, y_train)

# 7. Evaluate the model
y_pred = model.predict(X_test)

print("\nModel Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Save the trained model
os.makedirs("artifacts", exist_ok=True)

joblib.dump(model, "artifacts/spam_model.joblib")

print("\nModel saved successfully!")
print("Saved at: artifacts/spam_model.joblib")
