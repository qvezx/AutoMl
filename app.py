from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import os
from flaml import AutoML
import json
from sklearn.model_selection import train_test_split

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    
    try:
        df = pd.read_csv(filepath)
        return jsonify({
            'message': 'File uploaded successfully',
            'shape': df.shape,
            'columns': list(df.columns),
            'preview': df.head().to_dict()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train', methods=['POST'])
def train_model():
    data = request.json
    filename = data['filename']
    target = data['target']
    time_limit = data.get('time_limit', 30)
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    df = pd.read_csv(filepath)
    
    if target not in df.columns:
        return jsonify({'error': 'Target column not found'}), 400
    
    X = df.drop(columns=[target])
    y = df[target]
    
    # Определяем тип задачи
    if y.nunique() < 10:
        task = 'classification'
        metric = 'accuracy'
    else:
        task = 'regression'
        metric = 'mse'
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    automl = AutoML()
    automl.fit(
        X_train, y_train,
        task=task,
        metric=metric,
        time_budget=time_limit,
        verbose=0
    )
    
    return jsonify({
        'best_model': automl.best_estimator,
        'best_config': automl.best_config,
        'best_score': automl.best_loss,
        'test_score': automl.score(X_test, y_test)
    })

if __name__ == '__main__':
    app.run(debug=True)