import pandas as pd
from sklearn.preprocessing import LabelEncoder

def encode_categoricals(df):
    le = LabelEncoder()
    for col in df.select_dtypes(include="object"):
        df[col] = le.fit_transform(df[col].astype(str))
    return df

def convert_dates(df):
    for col in df.columns:
        if "date" in col.lower():
            df[col] = pd.to_datetime(df[col], errors="coerce")
            df[col] = df[col].map(lambda d: d.toordinal() if pd.notnull(d) else 0)
    return df
