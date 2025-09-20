To try the whole project, you may need to get the "train.csv" and "test.csv" files in this current directory.

/!\ The different execution times might be very large ! /!\

************************************************************************

From there, you have first to filter the training data:
    python filter_data.py

************************************************************************

Once the filtering is done, you can encode the CALL_TYPE in the training data:
    python encoding_of_call_type.py

************************************************************************

To get the testing set in the correct format, a function test_preprocessing was provided:
    python testSetTranslation.py

************************************************************************

Now you can need to create a model FOR EACH METHOD we decided to use:
    python GradientBoostingRegressor.py
    python LassoRegressor.py
    python LinearRegressor.py
    python RandomForest.py
    python RidgeRegressor.py
    python KNNRegressor.py
    python MLPRegressor.py

************************************************************************

 --- OPTIONAL ---
As mentioned in the report, we had to find the best parameters for each model.
If you want to execute the code responsible for getting the best parameters for each model:
    python GradientBoostingRegressorTest.py
    python LassoRegressorTest.py
    python LinearRegressorTest.py
    python RandomForestTest.py
    python RidgeRegressorTest.py
    python KNNRegressorTest.py
    python MLPRegressorTest.py
 --- OPTIONAL ---

************************************************************************

Now you can get the mean model from GradientBoostingRegressor LassoRegressor, LinearRegressor, RandomForest and RidgeRegressor:
    python mean_prediction.py

************************************************************************

You can get the mean Haversine distance for the test set:
    python test_solution.py

************************************************************************

You can get an analyse of some features, a correlation matrix and some distribution plots of the duration in relation to the features derived from timestamp:
    python analyse.py
