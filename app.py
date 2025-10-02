from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data import load_raw, save_processed
from features import encode_categoricals, convert_dates
from models import train_random_forest

app = Flask(__name__)

# Global variables to store data and model
df = None
model = None
report = None
matrix = None

@app.route('/')
def home():
    """
    Home page with options to run analysis
    """
    return render_template('index.html')

@app.route('/load_data', methods=['POST'])
def load_data():
    """
    Load the raw data
    """
    global df
    try:
        df = load_raw()
        return jsonify({
            'status': 'success', 
            'message': f'Data loaded successfully with {len(df)} rows and {len(df.columns)} columns',
            'shape': df.shape
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/process_data', methods=['POST'])
def process_data():
    """
    Process the data (feature engineering)
    """
    global df
    if df is None:
        return jsonify({'status': 'error', 'message': 'Please load data first'})
    
    try:
        # Handle missing values
        for col in df.select_dtypes(include="object"):
            df[col] = df[col].fillna(df[col].mode().iloc[0])
        
        # Encode categorical variables
        df = encode_categoricals(df)
        
        # Convert dates
        df = convert_dates(df)
        
        return jsonify({
            'status': 'success', 
            'message': 'Data processed successfully',
            'shape': df.shape
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/train_model', methods=['POST'])
def train_model():
    """
    Train the machine learning model
    """
    global df, model, report, matrix
    if df is None:
        return jsonify({'status': 'error', 'message': 'Please load and process data first'})
    
    try:
        # Prepare features and target
        if "Medications" in df.columns:
            y = df["Medications"]
            X = df.drop(columns=["Medications"])
        else:
            y = df.iloc[:, -1]
            X = df.drop(columns=[df.columns[-1]])
        
        # Train model
        model, report, matrix = train_random_forest(X, y)
        
        accuracy = report.loc['accuracy', 'precision'] if 'accuracy' in report.index else 'N/A'
        
        return jsonify({
            'status': 'success', 
            'message': 'Model trained successfully',
            'accuracy': accuracy
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/get_results')
def get_results():
    """
    Get analysis results
    """
    global df, model, report
    if df is None:
        return jsonify({'status': 'error', 'message': 'No data available'})
    
    # Basic statistics
    stats = {
        'total_patients': len(df),
        'columns': len(df.columns),
        'missing_values': int(df.isnull().sum().sum())
    }
    
    # Model results if available
    model_results = {}
    if report is not None:
        model_results['accuracy'] = report.loc['accuracy', 'precision'] if 'accuracy' in report.index else 'N/A'
    
    return jsonify({
        'status': 'success',
        'stats': stats,
        'model_results': model_results
    })

@app.route('/export_results')
def export_results():
    """
    Export results to CSV
    """
    global df
    if df is None:
        return jsonify({'status': 'error', 'message': 'No data to export'})
    
    try:
        # Save processed data
        output_path = 'outputs/processed_data.csv'
        os.makedirs('outputs', exist_ok=True)
        df.to_csv(output_path, index=False)
        
        return send_file(output_path, as_attachment=True)
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)