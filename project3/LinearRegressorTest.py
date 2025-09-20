import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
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

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a Linear Regressor
base_regressor = LinearRegression()

# Fit the model to the training data
base_regressor.fit(X_train, y_train)

# Make predictions on the test data using the best model
predictions = base_regressor.predict(X_test)

# Evaluate the model using mean squared error
meanHaversine = np.mean(haversine(np.array(predictions), np.array(y_test.values.tolist())))
print(f"Mean of haversine distance: {meanHaversine}")
