import pandas as pd
from pathlib import Path

def load_raw(path=None):
    if path is None:
        path = Path(r"C:\Users\SIMBY\Documents\OCD Patient Dataset_ Demographics & Clinical Data.csv")
    return pd.read_csv(path)

def save_processed(df, path=None):
    if path is None:
        path = Path(r"C:\Users\SIMBY\Documents\ocd_patient_dataset_processed.csv")
    df.to_csv(path, index=False)
    print("Processed dataset saved to:", path)
