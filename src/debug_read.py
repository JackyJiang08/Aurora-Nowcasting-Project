import glob
import json
import pandas as pd
import pathlib

RAW = pathlib.Path("data/raw")

def test_read(pattern):
    files = sorted(glob.glob(str(RAW / pattern)))
    print(f"Pattern: {pattern}")
    print(f"Files found: {len(files)}")
    if files:
        print(f"First file: {files[0]}")
        try:
            with open(files[0]) as f:
                data = json.load(f)
            print(f"Type of data: {type(data)}")
            if isinstance(data, list):
                print(f"Length of list: {len(data)}")
                if len(data) > 0:
                    print(f"First element: {data[0]}")
                    
            # Try to replicate align_features logic
            if isinstance(data, list) and len(data) > 1:
                if isinstance(data[0], list):
                    headers = data[0]
                    rows = data[1:]
                    df = pd.DataFrame(rows, columns=headers)
                    print("DataFrame created successfully")
                    print(df.head())
                    print(df.columns)
        except Exception as e:
            print(f"Error reading: {e}")

test_read("kp_*.json")
test_read("rtsw_mag_*.json")
test_read("rtsw_wind_*.json")

