"""
Instead of training a new model, we used all the predicts from our model to get a mean of the predictions
"""
from joblib import load
import pandas as pd
import numpy as np

from metrics import haversine

# Load the CSV file
df = pd.read_csv("encoded_label_encoding.csv")

X_columns = ["CALL_TYPE", "MONTH", "DAY", "HOUR", "MINUTE", "WEEKDAY",
             "FIRST_POINT_LAT", "FIRST_POINT_LONG", "MIDDLE_POINT_LAT", "MIDDLE_POINT_LONG"]
y_columns = ["LAST_POINT_LAT", "LAST_POINT_LONG"]

X = df[X_columns]
y = df[y_columns]

# Load all regressors
regressors = []
names = []
regressors.append(load("gradientBoostingRegressor.joblib"))
names.append("gradientBoostingRegressor")
regressors.append(load("lassoRegressor.joblib"))
names.append("lassoRegressor")
regressors.append(load("linearRegressor.joblib"))
names.append("linearRegressor")
regressors.append(load("randomForest4.joblib"))
names.append("randomForest2")
regressors.append(load("ridgeRegressor.joblib"))
names.append("ridgeRegressor")


# Make predictions on the test data using the different model
predictions = []
for regressor, name in zip(regressors, names):
    prediction = regressor.predict(X)
    predictions.append(prediction)
    meanHaversine = np.mean(haversine(np.array(prediction), np.array(y.values.tolist())))
    print(f"Mean of haversine distance over {name}: {meanHaversine}")

mean_predictions = np.mean(predictions, axis=0)

# Evaluate the model using haversine distance
meanHaversine = np.mean(haversine(np.array(mean_predictions), np.array(y.values.tolist())))
print(f"Mean of haversine distance over all methods: {meanHaversine}")
