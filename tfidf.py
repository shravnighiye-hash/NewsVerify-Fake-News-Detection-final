
import pandas as pd
import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Load preprocessed dataset
df = pd.read_csv("Dataset/preprocessed_news.csv")

print("Dataset Loaded Successfully!")

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values
df = df.dropna(subset=["label"])
df["content"] = df["content"].fillna("").astype(str)

# Remove empty text records
df = df[df["content"].str.strip() != ""]

# Reset index
df = df.reset_index(drop=True)

print("\nMissing values handled!")
print("Updated Dataset Shape:", df.shape)

# Separate features and target
X = df["content"]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDataset Split Completed!")

# Apply TF-IDF
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Create Models folder
os.makedirs("Models", exist_ok=True)

# Save vectorizer
joblib.dump(tfidf, "Models/tfidf_vectorizer.pkl")

# Save TF-IDF data
joblib.dump(
    (X_train_tfidf, X_test_tfidf, y_train, y_test),
    "Models/tfidf_data.pkl"
)

print("\nTF-IDF Vectorization Completed!")
print("Training Shape:", X_train_tfidf.shape)
print("Testing Shape:", X_test_tfidf.shape)
print("Files saved successfully in Models folder!")