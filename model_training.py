from sklearn.ensemble import RandomForestClassifier
import joblib

# Suppose you have features like eye aspect ratio, head angle, etc.
# These are placeholder feature values
X = [[0.9, 0.1], [0.3, 0.7], [0.0, 0.0]]
y = ['focused', 'distracted', 'away']

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save the trained model
joblib.dump(model, "focus_model.pkl")

print("✅ Model trained and saved as focus_model.pkl")
