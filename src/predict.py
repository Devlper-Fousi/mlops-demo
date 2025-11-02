import joblib
model = joblib.load("model/model.pkl")
print("Prediction for 6:", model.predict([[6]])[0])
