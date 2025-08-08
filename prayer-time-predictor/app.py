from flask import Flask, render_template, request, jsonify
import requests
import pandas as pd
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import io
import base64
import os

app = Flask(__name__)

# Global variables to store models and data
models = {}
df = None
prayers = ['Fajr', 'Dhuhr', 'Asr', 'Maghrib', 'Isha']

def initialize_app():
    global df, models
    
    # Load or create prayer times data
    try:
        df = pd.read_csv("lahore_100_days_prayer_times.csv")
        print("Loaded existing prayer times data")
    except:
        print("Downloading new prayer times data...")
        df = download_prayer_times()
    
    # Preprocess data
    preprocess_data()
    
    # Train models for all prayers
    train_models()

def download_prayer_times():
    # Lahore coordinates and prayer method
    lat = 31.5204
    lon = 74.3587
    method = 2  # ISNA

    # Start from May 1, 2025 for 100 days
    start_date = datetime(2025, 5, 1)
    days = 100
    data = []

    for i in range(days):
        date = start_date + timedelta(days=i)
        date_str = date.strftime('%Y-%m-%d')
        day_of_year = date.timetuple().tm_yday

        url = f"https://api.aladhan.com/v1/timings/{date_str}"
        params = {"latitude": lat, "longitude": lon, "method": method}
        r = requests.get(url, params=params)

        if r.status_code == 200:
            timings = r.json()['data']['timings']
            data.append({
                "Date": date_str,
                "DayOfYear": day_of_year,
                "Fajr": timings['Fajr'],
                "Dhuhr": timings['Dhuhr'],
                "Asr": timings['Asr'],
                "Maghrib": timings['Maghrib'],
                "Isha": timings['Isha']
            })

    df = pd.DataFrame(data)
    df.to_csv("lahore_100_days_prayer_times.csv", index=False)
    return df

def preprocess_data():
    global df
    
    # Helper to convert time strings to minutes
    def time_to_minutes(t):
        h, m = map(int, t.split(":"))
        return h * 60 + m

    # Apply to each prayer
    for prayer in prayers:
        df[f"{prayer}_min"] = df[prayer].apply(time_to_minutes)

def train_models():
    global models, df
    
    # Features
    X = df[["DayOfYear"]]
    
    # Train a model for each prayer
    for prayer in prayers:
        y = df[f"{prayer}_min"]
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        
        # Model
        model = XGBRegressor()
        model.fit(X_train, y_train)
        
        # Evaluate
        predictions = model.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        print(f"Model trained for {prayer} with MAE: {mae:.2f} minutes")
        
        models[prayer] = model

def predict_prayer(prayer, day_of_year):
    minutes = models[prayer].predict([[day_of_year]])[0]
    hours = int(minutes // 60)
    mins = int(minutes % 60)
    return f"{hours}:{mins:02d}"

def create_plots():
    plot_data = {}
    X = df[["DayOfYear"]]
    
    for prayer in prayers:
        y = df[f"{prayer}_min"]
        
        plt.figure(figsize=(10, 6))
        plt.scatter(X, y, label="Actual")
        
        # Predict for all days for smooth line
        X_pred = pd.DataFrame({"DayOfYear": range(1, 366)})
        y_pred = models[prayer].predict(X_pred)
        plt.plot(X_pred, y_pred, color='red', label="Predicted", linewidth=2)
        
        plt.xlabel("Day of Year")
        plt.ylabel(f"{prayer} Time (minutes from midnight)")
        plt.legend()
        plt.title(f"{prayer} Prayer Time Prediction")
        plt.grid()
        
        # Save plot to a bytes buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        plot_data[prayer] = base64.b64encode(buf.read()).decode('ascii')
        plt.close()
    
    return plot_data

@app.route('/')
def home():
    plot_data = create_plots()
    return render_template('index.html', plot_data=plot_data, prayers=prayers)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        day = int(request.form['day'])
        prayer = request.form['prayer']
        
        if day < 1 or day > 365:
            return jsonify({"error": "Day must be between 1 and 365"}), 400
        if prayer not in prayers:
            return jsonify({"error": "Invalid prayer name"}), 400
            
        prediction = predict_prayer(prayer, day)
        return jsonify({
            "day": day,
            "prayer": prayer,
            "prediction": prediction
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    initialize_app()
    app.run(debug=True)