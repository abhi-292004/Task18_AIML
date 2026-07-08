import joblib

model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

message = input("Enter Message: ")

message_vector = vectorizer.transform([message])

prediction = model.predict(message_vector)

print("\nPrediction:", prediction[0])