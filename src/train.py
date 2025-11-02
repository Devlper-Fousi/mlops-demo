# simple training script
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

df = pd.read_csv("data/data.csv")
X = df[["x"]]
y = df["y"]

model = LinearRegression()
model.fit(X, y)

preds = model.predict(X)
mse = mean_squared_error(y, preds)
print("mse:", mse)

joblib.dump(model, "model/model.pkl")
print("Model saved -> model/model.pkl")
