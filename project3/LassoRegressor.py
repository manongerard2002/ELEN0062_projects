from joblib import dump
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.multioutput import MultiOutputRegressor
import numpy as np

from metrics import haversine

# Load the CSV file
file_path = "encoded_label_encoding.csv"
df = pd.read_csv(file_path)

# Extract features (X) and target variables (y)
X_columns = ["CALL_TYPE", "MONTH", "DAY", "HOUR", "MINUTE", "WEEKDAY",
             "FIRST_POINT_LAT", "FIRST_POINT_LONG", "MIDDLE_POINT_LAT", "MIDDLE_POINT_LONG"]
y_columns = ["LAST_POINT_LAT", "LAST_POINT_LONG"]

X = df[X_columns]
y = df[y_columns]

# Create a Linear Regressor
base_regressor = Lasso(alpha=8.289999999999997e-06)

# Fit the model to the training data
base_regressor.fit(X, y)

dump(base_regressor, "lassoRegressor.joblib")