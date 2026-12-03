import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# Create project folders
Path("dataset").mkdir(exist_ok=True)
Path("model").mkdir(exist_ok=True)

# Generate sample room booking dataset
np.random.seed(42)

data_size = 1500

data = pd.DataFrame({
    "members": np.random.randint(1, 7, data_size),
    "room_size": np.random.randint(100, 601, data_size),
    "days": np.random.randint(1, 11, data_size),
    "room_type": np.random.choice(
        ["Standard", "Deluxe", "Premium"], data_size
    )
})

# Generate sample prices
room_rates = {
    "Standard": 500,
    "Deluxe": 1000,
    "Premium": 1800
}

data["price"] = (
    data["days"] * (
        300
        + data["room_size"] * 2
        + data["members"] * 150
        + data["room_type"].map(room_rates)
    )
    + np.random.normal(0, 250, data_size)
)

data["price"] = data["price"].clip(lower=500).round(2)

# Save dataset locally
data.to_csv("dataset/room_prices.csv", index=False)

# Separate inputs and target
X = data[["members", "room_size", "days", "room_type"]]
y = data["price"]

# Preprocess room type
preprocessor = ColumnTransformer([
    ("room_type_encoder",
     OneHotEncoder(handle_unknown="ignore"),
     ["room_type"])
], remainder="passthrough")

# Create ML pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("Model Training Completed!")
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Save trained model
joblib.dump(model, "model/room_price_model.pkl")

print("Model saved successfully!")
print("Location: model/room_price_model.pkl")