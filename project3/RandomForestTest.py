import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
import numpy as np

from metrics import haversine

# Load the CSV file
file_path = "encoded_label_encoding.csv"
df = pd.read_csv(file_path, nrows=100000)
# Shuffling
df = df.sample(frac=1)

# Extract features (X) and target variables (y)
X_columns = ["CALL_TYPE", "MONTH", "DAY", "HOUR", "MINUTE", "WEEKDAY",
             "FIRST_POINT_LAT", "FIRST_POINT_LONG", "MIDDLE_POINT_LAT", "MIDDLE_POINT_LONG"]
y_columns = ["LAST_POINT_LAT", "LAST_POINT_LONG"]

X = df[X_columns]
y = df[y_columns]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a RandomForestRegressor
base_regressor = RandomForestRegressor(random_state=42, n_jobs=-1)

# Define the parameter grid for hyperparameter tuning
param_grid = {
    'n_estimators': [100],
    'max_depth': [11, 12, 13, 14],
}

# Create the GridSearchCV object
grid_search = GridSearchCV(base_regressor, param_grid, cv=5, scoring='neg_mean_squared_error')

# Fit the model to the training data
grid_search.fit(X_train, y_train)

# Get the best parameters and best model
best_params = grid_search.best_params_
print(best_params)
best_model = grid_search.best_estimator_


# Make predictions on the test data using the best model
predictions = best_model.predict(X_test)

# Evaluate the model using mean squared error
meanHaversine = np.mean(haversine(np.array(predictions), np.array(y_test.values.tolist())))
print(f"Mean of haversine distance: {meanHaversine}")