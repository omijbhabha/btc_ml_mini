from flask import Flask, request, jsonify, send_from_directory
import numpy as np
from tensorflow.keras.models import load_model
import os
import webbrowser

app = Flask(__name__, static_folder='../frontend', static_url_path='')
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../model/bitcoin_model.h5'))

model = load_model(MODEL_PATH)

# Load historical prices for sequence input
import pandas as pd
import yfinance as yf
SEQ_LEN = 10
def get_recent_sequence(day):
    # Download enough data to get the sequence ending at the requested day
    df = yf.download('BTC-USD', period='3y', interval='1d')
    df = df.dropna().reset_index()
    prices = df['Close'].values
    # Map 'day' to index (assume day 0 is the first row)
    idx = int(day)
    if idx < SEQ_LEN:
        return None
    seq = prices[idx-SEQ_LEN:idx]
    if len(seq) < SEQ_LEN:
        return None
    return seq.reshape((1, SEQ_LEN, 1))

@app.route('/predict', methods=['POST'])
def predict():
    # Accept a date string in the POST body and predict for that date (within 1 year from today)
    data = request.get_json()
    date_str = data.get('date')
    if not date_str:
        return jsonify({'error': 'Missing date'}), 400
    try:
        from datetime import datetime, timedelta
        target_date = datetime.strptime(date_str, '%Y-%m-%d')
        today = datetime.utcnow().date()
        if not (today <= target_date.date() <= today + timedelta(days=365)):
            return jsonify({'error': 'Date must be within 1 week from today'}), 400
    except Exception:
        return jsonify({'error': 'Invalid date format, use YYYY-MM-DD'}), 400

    # Download up to the target date (or as much as available)
    df = yf.download('BTC-USD', period='3y', interval='1d')
    df = df.dropna().reset_index()
    df['Date'] = pd.to_datetime(df['Date']).dt.date
    # Find the index of the target date
    close_prices = df['Close'].values
    date_list = list(df['Date'])
    if target_date.date() in date_list:
        idx = date_list.index(target_date.date()) + 1
        if idx < SEQ_LEN:
            return jsonify({'error': 'Not enough data for prediction'}), 400
        seq = close_prices[idx-SEQ_LEN:idx]
        seq = np.array(seq).reshape((1, SEQ_LEN, 1))
        price = model.predict(seq)[0][0]
        return jsonify({'predicted_price': float(price)})
    else:
        # Recursive forecasting for future dates
        # Start from last available sequence
        seq = [float(x) for x in close_prices[-SEQ_LEN:]]
        last_date = date_list[-1]
        from datetime import timedelta
        steps = (target_date.date() - last_date).days
        if steps <= 0:
            return jsonify({'error': 'Date not found and not in the future'}), 400
        for _ in range(steps):
            arr = np.array([float(x) for x in seq[-SEQ_LEN:]]).reshape((1, SEQ_LEN, 1))
            next_pred = float(model.predict(arr)[0][0])
            seq.append(next_pred)
        price = seq[-1]
        return jsonify({'predicted_price': float(price)})

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

if __name__ == '__main__':
    url = 'http://localhost:5000/'
    webbrowser.open(url)
    app.run(debug=True)
