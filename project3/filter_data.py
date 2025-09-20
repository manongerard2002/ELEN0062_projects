import pandas as pd
import json
import numpy as np

"""
After inspection, there are no:
    - incoherent origin call meaning that: if CALL_TYPE is A, then ORIGIN_CALL is not NaN and that if
                                           CALL_TYPE is not A, then ORIGIN_CALL is NaN
"""

# filepath: path to the input csv file
# output_filepath: path to the output csv file
# remove_duplicate_id: Remove all the rows with duplicate id. If multiple rows have the same id A, there will be no
#                      row with the id A after this step
# remove_origin_call_column: Remove column ORIGIN_CALL
# remove_missing_data_row: Remove row if MISSING_DATA is True
# remove_missing_data_column: Remove column MISSING_DATA
# minimal_length_of_polyline: Remove all row with polyline length smaller than minimal_length_of_polyline.
#                             minimal_length_of_polyline equal to None mean that we don"t remove any polyline
# remove_incoherent_origin_stand_row: Ensuring that if CALL_TYPE is B, then ORIGIN_STAND is not NaN and that if
#                                     CALL_TYPE is not B, then ORIGIN_STAND is NaN
# remove_incoherent_day_type_row: Ensuring that the DAY_TYPE is coherent with the timestamp day, month and year
# remove_day_type_column: Removing DAY_TYPE column
# remove_taxi_id_column: Removing the TAXI_ID column
# remove_trip_id_column: Removing the TRIP_ID column
# remove_call_type_column: Removing the CALL_TYPE column
# remove_origin_stand_column: Removing the ORIGIN_STAND column
def filter_data(filepath,
                output_filepath,
                remove_duplicate_id,
                remove_origin_call_column,
                remove_missing_data_row,
                remove_missing_data_column,
                minimal_length_of_polyline,
                remove_incoherent_origin_stand_row,
                remove_incoherent_day_type_row,
                remove_simultaneous_trip_by_same_driver,
                remove_day_type_column,
                remove_taxi_id_column,
                remove_trip_id_column,
                remove_call_type_column,
                remove_origin_stand_column,
                type_of_analysis):
    
    holidays = set([
        (1, 1, 2013),
        
        (29, 3, 2013),
        (31, 3, 2013),
        
        (25, 4, 2013),
        
        (1, 5, 2013),
        (30, 5, 2013),
        
        (10, 6, 2013),
        (24, 6, 2013),
        
        (15, 8, 2013),
        
        (5, 10, 2013),
        
        (1, 11, 2013),
        
        (1, 12, 2013),
        (8, 12, 2013),
        (25, 12, 2013),
        
        
        
        (1, 1, 2014),
        
        (18, 4, 2014),
        (20, 4, 2014),
        (25, 4, 2014),
        
        (1, 5, 2014),
        
        (10, 6, 2014),
        (19, 6, 2014),
        (24, 6, 2014),
        
        (15, 8, 2014),
        
        (5, 10, 2014),
        
        (1, 11, 2014),
        
        (1, 12, 2014),
        (8, 12, 2014),
        (25, 12, 2014) 
    ])
    
    
    # Loading data
    print("Starting loading training dataset")
    train_data = pd.read_csv(filepath, index_col="TRIP_ID")
    print(len(train_data))
    print("Finished loading training dataset")
    
    print("Removing TIMESTAMP column and adding YEAR, MONTH, DAY, HOUR, MINUTE, WEEKDAY")
    # impossible to use that way, can distinguish the days, weeks, months,...
    train_data["TIMESTAMP"] = pd.to_datetime(train_data["TIMESTAMP"], unit="s")
    # Time data preparation
    train_data["YEAR"] = train_data["TIMESTAMP"].dt.year
    train_data["MONTH"] = train_data["TIMESTAMP"].dt.month
    train_data["DAY"] = train_data["TIMESTAMP"].dt.day
    train_data["HOUR"] = train_data["TIMESTAMP"].dt.hour
    train_data["MINUTE"] = train_data["TIMESTAMP"].dt.minute
    train_data["WEEKDAY"] = train_data["TIMESTAMP"].dt.weekday
    
    if remove_duplicate_id is True:
        print("Removing row having the same trip id")
        train_data = train_data[~train_data.index.duplicated(keep=False)]
     
    """    
    if remove_incoherent_origin_call_row is True:
        print("Removing incoherent origin call row")
        train_data = train_data[((train_data["CALL_TYPE"] == "A") & ~train_data["ORIGIN_CALL"].isna())
                                | ((train_data["CALL_TYPE"] != "A") & train_data["ORIGIN_CALL"].isna())]
    """
        
    if remove_incoherent_origin_stand_row is True:
        print("Removing incoherent origin stand row")
        train_data = train_data[((train_data["CALL_TYPE"] == "B") & ~train_data["ORIGIN_STAND"].isna())
                                | ((train_data["CALL_TYPE"] != "B") & train_data["ORIGIN_STAND"].isna())]
  
    # Work only because there are only type A day
    if remove_incoherent_day_type_row is True:
        print("Removing incoherent day type with timestamp row")
        train_data = train_data[train_data.apply(lambda row: (row["DAY"], row["MONTH"], row["YEAR"]) not in holidays, axis=1)]
  
    if remove_missing_data_row is True:
        print("Removing missing data row")
        train_data = train_data[train_data["MISSING_DATA"] == False]
        
    if remove_simultaneous_trip_by_same_driver is True:
        print("Removing simultaneous trip made by the same driver")
        train_data["LENGTH"] = train_data["POLYLINE"].apply(lambda polyline: len(json.loads(polyline)))
        train_data = train_data.sort_values(by=["TAXI_ID", "TIMESTAMP"])
        train_data_list = train_data.reset_index().to_dict(orient="records")
        index_to_drop = []
        
        i = 0
        currentID = None
        while i < len(train_data) - 1:
            ithElement = train_data_list[i]
            if ithElement["LENGTH"] < 2:
                i += 1
            else:
                currentID = ithElement["TAXI_ID"]
                currentTime = ithElement["TIMESTAMP"]
                currentAllowedDuration = (ithElement["LENGTH"] - 2) * 15
                
                j = i + 1
                while j < len(train_data):
                    jthElement = train_data_list[j]
                    if currentID != jthElement["TAXI_ID"]:
                        i = j
                        break
                    elif jthElement["TIMESTAMP"] <= currentTime + pd.to_timedelta(currentAllowedDuration, unit="S"):
                        index_to_drop.append(j)
                        j += 1
                    else:
                        if j == i + 1:
                            i = j
                            break
                        else:
                            i = j - 1
                            break
          
        for i in sorted(index_to_drop, reverse=True):
            del train_data_list[i]
        train_data = pd.DataFrame(train_data_list)
        train_data = train_data.set_index("TRIP_ID")
        train_data = train_data.drop("LENGTH", axis=1)     
    
    if remove_origin_call_column is True:
        print("Removing origin call column")
        train_data = train_data.drop("ORIGIN_CALL", axis=1)
        
    if remove_missing_data_column is True:
        print("Removing missing data column")
        train_data = train_data.drop("MISSING_DATA", axis=1)
    
    if minimal_length_of_polyline is not None:
        if not isinstance(minimal_length_of_polyline, int) or minimal_length_of_polyline < 2:
            raise ValueError("Incorrect value for minimal_length_of_polyline. It should be an integer greater than or equal to 2")
        print("Removing too short polyline")
        train_data = train_data[train_data["POLYLINE"].apply(lambda polyline: len(json.loads(polyline)) >= minimal_length_of_polyline)]
    
    if remove_day_type_column is True:
        print("Removing day type column")
        train_data = train_data.drop("DAY_TYPE", axis=1)
        
    if remove_taxi_id_column is True:
        print("Removing taxi id column")
        train_data = train_data.drop("TAXI_ID", axis=1)
        
    if remove_call_type_column is True:
        print("Removing call type column")
        train_data = train_data.drop("CALL_TYPE", axis=1)
        
    if remove_origin_stand_column is True:
        print("Removing origin stand column")
        train_data = train_data.drop("ORIGIN_STAND", axis=1)
        
    if type_of_analysis == "geodesic":
        print("Geodesic analysis")
        def random_points(polyline):
            random_number = np.random.randint(len(polyline))
            
            return {
                'FIRST_POINT_LONG': polyline[0][0],
                'FIRST_POINT_LAT': polyline[0][1],
                'MIDDLE_POINT_LONG': polyline[random_number][0],
                'MIDDLE_POINT_LAT': polyline[random_number][1],
                'LAST_POINT_LONG': polyline[-1][0],
                'LAST_POINT_LAT': polyline[-1][1]
            }
        
        if minimal_length_of_polyline is None:
            raise ValueError("minimal_length_of_polyline = None incompatible with type_of_analysis = geodesic")
        train_data["POLYLINE"] = train_data["POLYLINE"].apply(lambda polyline: json.loads(polyline))
        train_data = pd.concat([train_data, train_data['POLYLINE'].apply(random_points).apply(pd.Series)], axis=1)
        train_data = train_data.drop("POLYLINE", axis=1)   
    
    train_data = train_data.drop("TIMESTAMP", axis=1)
    
    print(len(train_data))
    
    if remove_trip_id_column is True:
        train_data.to_csv(output_filepath, index=False)
    else:
        train_data.to_csv(output_filepath)
    
if __name__ == "__main__":
    filter_data(filepath="train.csv",
                output_filepath="filtered.csv",
                remove_duplicate_id=False,
                remove_origin_call_column=True,
                remove_missing_data_row=True,
                remove_missing_data_column=True,
                minimal_length_of_polyline=4,
                remove_incoherent_origin_stand_row=False,
                remove_incoherent_day_type_row=False,
                remove_simultaneous_trip_by_same_driver=False,
                remove_day_type_column=True,
                remove_taxi_id_column=True,
                remove_trip_id_column=True,
                remove_call_type_column=False,
                remove_origin_stand_column=True,
                type_of_analysis="geodesic")