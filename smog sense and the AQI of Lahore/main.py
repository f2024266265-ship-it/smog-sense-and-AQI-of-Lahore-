
import pandas as pd

# Load the dataset
df = pd.read_excel("lahore_aqi_daily.xlsx")

# Display first five records
print("FIRST FIVE RECORDS")
print(df.head())

# Display dataset information
print("\nDATASET INFORMATION")
df.info()

# Display number of rows and columns
print("\nDATASET SHAPE")
print(df.shape)

# Display column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())
# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Check data types
print("\nDATA TYPES")
print(df.dtypes)
import matplotlib.pyplot as plt

# AQI trend over time
plt.figure(figsize=(12, 5))

plt.plot(df["date"].dt.strftime("%Y-%m-%d"), df["aqi_tomorrow"])

plt.title("Next Day AQI Trend in Lahore")
plt.xlabel("Date")
plt.ylabel("AQI")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
# PM2.5 vs Next-Day AQI

plt.figure(figsize=(8, 5))

plt.scatter(df["pm2_5"], df["aqi_tomorrow"])

plt.title("PM2.5 vs Next-Day AQI")
plt.xlabel("PM2.5")
plt.ylabel("Next-Day AQI")

plt.tight_layout()
plt.show()
# Separate Features and Target

X = df.drop(columns=["date", "aqi_tomorrow"])
y = df["aqi_tomorrow"]

print("\nFEATURES SHAPE")
print(X.shape)

print("\nTARGET SHAPE")
print(y.shape)
# Train-Test Split

split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTRAINING DATA SHAPE")
print(X_train.shape)

print("\nTESTING DATA SHAPE")
print(X_test.shape)
# KNN Regression Model

from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

knn_model = KNeighborsRegressor(n_neighbors=5)

knn_model.fit(X_train, y_train)

knn_predictions = knn_model.predict(X_test)

print("\nKNN MODEL RESULTS")
print("MAE:", mean_absolute_error(y_test, knn_predictions))
print("MSE:", mean_squared_error(y_test, knn_predictions))
print("R2 Score:", r2_score(y_test, knn_predictions))
# Decision Tree Regression Model

from sklearn.tree import DecisionTreeRegressor

dt_model = DecisionTreeRegressor(random_state=42)

dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)

print("\nDECISION TREE MODEL RESULTS")
print("MAE:", mean_absolute_error(y_test, dt_predictions))
print("MSE:", mean_squared_error(y_test, dt_predictions))
print("R2 Score:", r2_score(y_test, dt_predictions))
# Random Forest Regression Model

from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("\nRANDOM FOREST MODEL RESULTS")
print("MAE:", mean_absolute_error(y_test, rf_predictions))
print("MSE:", mean_squared_error(y_test, rf_predictions))
print("R2 Score:", r2_score(y_test, rf_predictions))
# Model Comparison

results = pd.DataFrame({
    "Model": ["KNN", "Decision Tree", "Random Forest"],
    "MAE": [
        mean_absolute_error(y_test, knn_predictions),
        mean_absolute_error(y_test, dt_predictions),
        mean_absolute_error(y_test, rf_predictions)
    ],
    "MSE": [
        mean_squared_error(y_test, knn_predictions),
        mean_squared_error(y_test, dt_predictions),
        mean_squared_error(y_test, rf_predictions)
    ],
    "R2 Score": [
        r2_score(y_test, knn_predictions),
        r2_score(y_test, dt_predictions),
        r2_score(y_test, rf_predictions)
    ]
})

print("\nFINAL MODEL COMPARISON")
print(results)

best_model = rf_model

print("\nBEST MODEL: RANDOM FOREST")
# Actual vs Predicted AQI Graph

plt.figure(figsize=(10, 5))

plt.plot(y_test.values, label="Actual AQI")
plt.plot(rf_predictions, label="Predicted AQI")

plt.title("Actual vs Predicted AQI - Random Forest")
plt.xlabel("Test Records")
plt.ylabel("AQI")
plt.legend()

plt.tight_layout()
plt.show()
# Save Best Model

import joblib

joblib.dump(rf_model, "best_aqi_model.pkl")

print("\nBEST MODEL SAVED SUCCESSFULLY")
# Load Saved Model and Test Prediction

loaded_model = joblib.load("best_aqi_model.pkl")

sample_prediction = loaded_model.predict(X_test.iloc[[0]])

print("\nSAMPLE AQI PREDICTION")
print("Predicted AQI:", sample_prediction[0])
print("Actual AQI:", y_test.iloc[0])

