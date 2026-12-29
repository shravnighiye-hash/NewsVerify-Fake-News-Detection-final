
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load TF-IDF data
X_train, X_test, y_train, y_test = joblib.load(
    "Models/tfidf_data.pkl"
)

print("TF-IDF data loaded successfully!")

# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train model
print("\nTraining Logistic Regression Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation Results")
print("------------------------")

print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model
os.makedirs("Models", exist_ok=True)

joblib.dump(model, "Models/logistic_regression.pkl")

print("\nModel saved successfully!")
