from joblib import load
import pandas as pd
import numpy as np

from metrics import haversine

from testSetTranslation import test_preprocessing
import pandas as pd

# Load the CSV files
ground_truth = pd.read_csv('solutions.csv')#, index_col = 'TRIP_ID')
del ground_truth['TRIP_ID']
gt_public = ground_truth[ground_truth['PUBLIC'] == True]
gt_private = ground_truth[ground_truth['PUBLIC'] == False]
index_public = gt_public.index
index_private = gt_private.index
df = pd.read_csv("encoded_label_encoding.csv")
test = pd.read_csv("test.csv")

# Extract features (X) and target variables (y)
X_columns = ["CALL_TYPE", "MONTH", "DAY", "HOUR", "MINUTE", "WEEKDAY",
             "FIRST_POINT_LAT", "FIRST_POINT_LONG", "MIDDLE_POINT_LAT", "MIDDLE_POINT_LONG"]
y_columns = ["LAST_POINT_LAT", "LAST_POINT_LONG"]

X = df[X_columns]
y = df[y_columns]
X_test = test_preprocessing(test)
del ground_truth['PUBLIC']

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
names.append("randomForest")
regressors.append(load("ridgeRegressor.joblib"))
names.append("ridgeRegressor")
regressors.append(load("knnRegressor.joblib"))
names.append("knnRegressor")
regressors.append(load("MLPRegressor.joblib"))
names.append("MLPRegressor")

predictions_X_test = []
for regressor, name in zip(regressors, names):
    print(name)

    # Test set
    # Make predictions on the test data using the best model
    prediction = regressor.predict(X_test)
    predictions_X_test.append(prediction)
    sub_public = prediction[index_public]
    sub_private = prediction[index_private]
    # Evaluate the model using haversine distance
    hvpublic = np.mean(haversine(np.array(sub_public), np.array(gt_public[['LATITUDE','LONGITUDE']])))
    hvprivate = np.mean(haversine(np.array(sub_private), np.array(gt_private[['LATITUDE','LONGITUDE']])))
    meanHaversine = np.mean(haversine(np.array(prediction), np.array(ground_truth.values.tolist())))
    print(f"Mean of haversine distance testing - public: {hvpublic}")
    print(f"Mean of haversine distance testing - private: {hvprivate}")
    print(f"Mean of haversine distance testing - all: {meanHaversine}")

# MEAN MODEL
print("Mean model")
# Make predictions on the test data using the different model
mean_predictions_X_test = np.mean(predictions_X_test[0:5], axis=0)



sub_public = mean_predictions_X_test[index_public]
sub_private = mean_predictions_X_test[index_private]
# Evaluate the model using haversine distance
hvpublic = np.mean(haversine(np.array(sub_public), np.array(gt_public[['LATITUDE','LONGITUDE']])))
hvprivate = np.mean(haversine(np.array(sub_private), np.array(gt_private[['LATITUDE','LONGITUDE']])))
meanHaversine = np.mean(haversine(np.array(mean_predictions_X_test), np.array(ground_truth.values.tolist())))
print(f"Mean of haversine distance testing - public: {hvpublic}")
print(f"Mean of haversine distance testing - private: {hvprivate}")
print(f"Mean of haversine distance testing - all: {meanHaversine}")