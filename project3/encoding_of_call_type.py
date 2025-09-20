from example_script import load_data
import pandas as pd

def encoding_of_call_type(filepath,
                          output_filepath,
                          encoding_method):
    
    train_data, _ = load_data(filepath)
    
    if encoding_method == "one-hot":
        train_data = pd.get_dummies(train_data, columns=["CALL_TYPE"], prefix="CALL_TYPE")
    elif encoding_method == "label_encoding":
        train_data["CALL_TYPE"] = train_data["CALL_TYPE"].replace(['A', 'B', 'C'], [0, 1, 2])
        
    train_data.to_csv(output_filepath, index=False)
    
if __name__ == "__main__":
    encoding_of_call_type("filtered.csv", "encoded_one_hot.csv", "one-hot")