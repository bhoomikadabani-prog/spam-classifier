
import joblib
import sys

# Load trained model
model = joblib.load("artifacts/spam_model.joblib")

print("Spam Classifier Ready!")

# Read message from command line
if len(sys.argv) > 1:
    message = " ".join(sys.argv[1:])
else:
    message = input("Enter a message: ")

# Make prediction
prediction = model.predict([message])[0]

# Get prediction probability
probability = model.predict_proba([message])[0]

if prediction == 1:
    print("\nResult: SPAM")
    print("Spam Probability:", round(probability[1] * 100, 2), "%")
else:
    print("\nResult: HAM (Not Spam)")
    print("Ham Probability:", round(probability[0] * 100, 2), "%")
