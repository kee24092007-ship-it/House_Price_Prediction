import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. LOAD DATASET
# ============================================================

print("Loading dataset...")

df = pd.read_csv("data(1).csv")

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 2. BASIC DATA INFORMATION
# ============================================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# ============================================================
# 3. REMOVE DUPLICATES
# ============================================================

df = df.drop_duplicates()


# ============================================================
# 4. REMOVE INVALID TARGET VALUES
# ============================================================

# House price cannot be zero or negative
df = df[df["price"] > 0]

print("\nShape after cleaning:")
print(df.shape)


# ============================================================
# 5. SELECT FEATURES
# ============================================================

features = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "city",
    "statezip"
]

target = "price"


X = df[features]
y = df[target]


# ============================================================
# 6. DEFINE NUMERICAL AND CATEGORICAL FEATURES
# ============================================================

numerical_features = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated"
]

categorical_features = [
    "city",
    "statezip"
]


# ============================================================
# 7. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),

        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)


# ============================================================
# 8. CREATE LINEAR REGRESSION PIPELINE
# ============================================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)


# ============================================================
# 9. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 10. TRAIN MODEL
# ============================================================

print("\nTraining Linear Regression model...")

model.fit(X_train, y_train)

print("Training completed!")


# ============================================================
# 11. PREDICTION
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# 12. MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"MAE  : ${mae:,.2f}")

print(f"MSE  : ${mse:,.2f}")

print(f"RMSE : ${rmse:,.2f}")

print(f"R²   : {r2:.4f}")

print(f"R² % : {r2 * 100:.2f}%")


# ============================================================
# 13. SAVE MODEL
# ============================================================

joblib.dump(
    model,
    "house_price_model.pkl"
)

print("\nModel saved successfully!")

print("File: house_price_model.pkl")


# ============================================================
# 14. SAMPLE PREDICTIONS
# ============================================================

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nSample Predictions:")
print(results.head(10))


# ============================================================
# 15. SAVE PREDICTIONS
# ============================================================

results.to_csv(
    "predictions.csv",
    index=False
)

print("\nPredictions saved to predictions.csv")
