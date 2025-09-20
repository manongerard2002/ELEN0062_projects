import json

import pandas as pd

def test_preprocessing(test_data):
    # We convert the polyline into a list of coordinates.
    test_data["POLYLINE"] = test_data["POLYLINE"].apply(json.loads)

    # We just add the first step of the polyline to the metadata to help with the prediction of the length of the polyline.
    test_data["FIRST_POINT_LONG"] = [polyline[0][0] for polyline in test_data["POLYLINE"]]
    test_data["FIRST_POINT_LAT"] = [polyline[0][1] for polyline in test_data["POLYLINE"]]
    test_data["MIDDLE_POINT_LONG"] = [polyline[-1][0] for polyline in test_data["POLYLINE"]]
    test_data["MIDDLE_POINT_LAT"] = [polyline[-1][1] for polyline in test_data["POLYLINE"]]

    # We develop the TIMESTAMP data.
    test_data["MONTH"] = pd.to_datetime(test_data["TIMESTAMP"], unit='s').dt.month
    test_data["DAY"] = pd.to_datetime(test_data["TIMESTAMP"], unit='s').dt.day
    test_data["HOUR"] = pd.to_datetime(test_data["TIMESTAMP"], unit='s').dt.hour
    test_data["MINUTE"] = pd.to_datetime(test_data["TIMESTAMP"], unit='s').dt.minute
    test_data["WEEKDAY"] = pd.to_datetime(test_data["TIMESTAMP"], unit='s').dt.weekday

    # We convert the lexical letters into integers.
    test_data["CALL_TYPE"] = test_data["CALL_TYPE"].replace(['A', 'B', 'C'], [0, 1, 2])

    return test_data[["CALL_TYPE", "MONTH", "DAY", "HOUR", "MINUTE", "WEEKDAY", "FIRST_POINT_LAT", "FIRST_POINT_LONG", "MIDDLE_POINT_LAT", "MIDDLE_POINT_LONG"]]