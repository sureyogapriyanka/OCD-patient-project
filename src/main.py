from data import load_raw, save_processed
from features import encode_categoricals, convert_dates
from models import train_random_forest
import pandas as pd

def main():
    print("Starting OCD Patient Dataset Analysis...")
    
    print("1. Loading raw data...")
    df = load_raw()
    print(f"   Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")
    
    print("2. Performing feature engineering...")
    
    for col in df.select_dtypes(include="object"):
        df[col] = df[col].fillna(df[col].mode().iloc[0])
    
    df = encode_categoricals(df)
    
    df = convert_dates(df)
    
    print("   Feature engineering completed")
    
    print("3. Saving processed data...")
    save_processed(df)
    
    print("4. Training machine learning model...")
    
    if "Medications" in df.columns:
        y = df["Medications"]
        X = df.drop(columns=["Medications"])
    else:
        y = df.iloc[:, -1]
        X = df.drop(columns=[df.columns[-1]])
    
    model, report, matrix = train_random_forest(X, y)
    
    print("   Model training completed")
    print(f"   Model accuracy: {report.loc['accuracy', 'precision']:.4f}")
    
    print("5. Saving results...")
    
    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances.to_csv("../outputs/feature_importance.csv")
    print("   Feature importance saved to outputs/feature_importance.csv")
    
    print("Analysis complete!")

if __name__ == "__main__":
    main()