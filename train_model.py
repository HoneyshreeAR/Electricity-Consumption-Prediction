import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load tab-separated dataset
data = pd.read_csv("electricity.csv", sep="\t")

# Display dataset information
print("Dataset Columns:")
print(data.columns.tolist())

print("\nFirst 5 Rows:")
print(data.head())

# Select input features
X = data[["previous_usage", "appliance_power", "usage_hours"]]

# Select target output
y = data["consumption"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict test results
y_pred = model.predict(X_test)

# Evaluate the model on the held-out test set
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Training Completed!")
print("Test set size:", len(y_test))
print("Mean Absolute Error:", round(mae, 4))
print("Root Mean Squared Error:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Largest misses: absolute difference between actual and predicted kWh
results = X_test.reset_index(drop=True).copy()
results["actual"] = y_test.to_numpy()
results["predicted"] = y_pred
results["error"] = (results["actual"] - results["predicted"]).abs()
worst = results.nlargest(20, "error")

print("\n20 Worst Predictions (by absolute error):")
print(
    worst.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

# Same rows as the split above. energy is kWh from power (W) times hours.
X_train_energy = X_train.copy()
X_test_energy = X_test.copy()
X_train_energy["energy"] = (
    X_train_energy["appliance_power"] * X_train_energy["usage_hours"] / 1000
)
X_test_energy["energy"] = (
    X_test_energy["appliance_power"] * X_test_energy["usage_hours"] / 1000
)

# Column order must match the DataFrame built in app.py.
feature_columns = [
    "previous_usage",
    "appliance_power",
    "usage_hours",
    "energy",
]
linear_with_energy = LinearRegression()
linear_with_energy.fit(X_train_energy[feature_columns], y_train)

forest = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
forest.fit(X_train_energy, y_train)


def score_predictions(name, predicted):
    return {
        "model": name,
        "MAE": mean_absolute_error(y_test, predicted),
        "RMSE": mean_squared_error(y_test, predicted) ** 0.5,
        "R2": r2_score(y_test, predicted),
        "negative_predictions": int((predicted < 0).sum()),
    }


comparison = pd.DataFrame(
    [
        score_predictions("Linear regression", y_pred),
        score_predictions(
            "Linear regression + energy",
            linear_with_energy.predict(X_test_energy[feature_columns]),
        ),
        score_predictions("Random forest", forest.predict(X_test_energy)),
    ]
)

print("\nModel comparison on the same test split (10,000 rows):")
print("Linear regression uses previous_usage, appliance_power, usage_hours.")
print("The other two also use energy = appliance_power * usage_hours / 1000.")
print(
    comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

joblib.dump(linear_with_energy, "model.pkl")
print("\nSaved Linear Regression + energy model to model.pkl")
print("Feature order:", feature_columns)