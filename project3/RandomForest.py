import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from joblib import dump

# Load the CSV file
file_path = "encoded_label_encoding.csv"
df = pd.read_csv(file_path)

# Extract features (X) and target variables (y)
X_columns = ["CALL_TYPE", "MONTH", "DAY", "HOUR", "MINUTE", "WEEKDAY",
             "FIRST_POINT_LAT", "FIRST_POINT_LONG", "MIDDLE_POINT_LAT", "MIDDLE_POINT_LONG"]
y_columns = ["LAST_POINT_LAT", "LAST_POINT_LONG"]

X = df[X_columns]
y = df[y_columns]

# Create a RandomForestRegressor
base_regressor = RandomForestRegressor(random_state=42, n_estimators=1200, max_depth=12, n_jobs=-1)

# Fit the model to the training data
base_regressor.fit(X, y)

dump(base_regressor, "randomForest5.joblib")
