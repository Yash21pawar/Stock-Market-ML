import os
import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# Load model (portable path)
# -----------------------------
model_path = os.path.join(os.getcwd(), 'Stock Predictions Model.keras')
if not os.path.exists(model_path):
    st.error("❌ Model file not found. Please make sure 'Stock Predictions Model.keras' is in the same folder as app.py.")
else:
    model = load_model(model_path)

# -----------------------------
# Streamlit UI
# -----------------------------
st.header('📈 Stock Market Prediction App')

# Input Section
stock = st.text_input('Enter Stock Symbol (e.g., AAPL, GOOG, TSLA)', 'GOOG')
start = '2015-01-01'
end = '2025-08-30'

# Download stock data
try:
    data = yf.download(stock, start=start, end=end)
    if data.empty:
        st.warning("⚠️ No data found for this symbol. Please try another.")
    else:
        st.subheader('Stock Data')
        st.write(data)

        # -----------------------------
        # Data preparation
        # -----------------------------
        data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
        data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

        scaler = MinMaxScaler(feature_range=(0, 1))
        pas_100_days = data_train.tail(100)
        data_test = pd.concat([pas_100_days, data_test], ignore_index=True)
        data_test_scale = scaler.fit_transform(data_test)

        # -----------------------------
        # Visualization 1 – MA50
        # -----------------------------
        st.subheader('Price vs MA50')
        ma_50 = data.Close.rolling(50).mean()
        fig1 = plt.figure(figsize=(8,6))
        plt.plot(ma_50, 'r', label='MA50')
        plt.plot(data.Close, 'g', label='Closing Price')
        plt.legend()
        st.pyplot(fig1)

        # -----------------------------
        # Visualization 2 – MA50 vs MA100
        # -----------------------------
        st.subheader('Price vs MA50 vs MA100')
        ma_100 = data.Close.rolling(100).mean()
        fig2 = plt.figure(figsize=(8,6))
        plt.plot(ma_50, 'r', label='MA50')
        plt.plot(ma_100, 'b', label='MA100')
        plt.plot(data.Close, 'g', label='Closing Price')
        plt.legend()
        st.pyplot(fig2)

        # -----------------------------
        # Visualization 3 – MA50 vs MA100 vs MA200
        # -----------------------------
        st.subheader('Price vs MA50 vs MA100 vs MA200')
        ma_200 = data.Close.rolling(200).mean()
        fig3 = plt.figure(figsize=(8,6))
        plt.plot(ma_50, 'r', label='MA50')
        plt.plot(ma_100, 'b', label='MA100')
        plt.plot(ma_200, 'orange', label='MA200')
        plt.plot(data.Close, 'g', label='Closing Price')
        plt.legend()
        st.pyplot(fig3)

        # -----------------------------
        # Prediction Section
        # -----------------------------
        x, y = [], []
        for i in range(100, data_test_scale.shape[0]):
            x.append(data_test_scale[i-100:i])
            y.append(data_test_scale[i, 0])

        x, y = np.array(x), np.array(y)

        predict = model.predict(x)
        scale_factor = 1 / scaler.scale_
        predict = predict * scale_factor
        y = y * scale_factor

        # -----------------------------
        # Visualization 4 – Actual vs Predicted
        # -----------------------------
        st.subheader('Price vs Predicted Price')
        fig4 = plt.figure(figsize=(8,6))
        plt.plot(predict, 'r', label='Predicted Price')
        plt.plot(y, 'g', label='Actual Price')
        plt.xlabel('Time')
        plt.ylabel('Price')
        plt.legend()
        st.pyplot(fig4)

        # -----------------------------
        # Future Forecast Section
        # -----------------------------
        st.subheader('Future Stock Price Prediction')

        future_days = st.slider('Select number of future days to predict', min_value=10, max_value=200, value=50, step=10)

        last_100_days = data_test_scale[-100:]
        future_predictions = []
        current_input = last_100_days.reshape(1, -1, 1)

        for _ in range(future_days):
            next_pred = model.predict(current_input, verbose=0)[0, 0]
            future_predictions.append(next_pred)
            current_input = np.append(current_input[:, 1:, :], [[[next_pred]]], axis=1)

        # Inverse transform predictions
        future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1)).flatten()

        # Generate future dates
        last_date = data.index[-1]
        future_dates = pd.date_range(last_date, periods=future_days+1, freq='B')[1:]

        historical = data['Close']
        forecast_series = pd.Series(future_predictions, index=future_dates)
        last_price = historical.iloc[-1]
        forecast_series = pd.concat([pd.Series([last_price], index=[historical.index[-1]]), forecast_series])

        # Visualization 5 – Forecast
        fig5 = plt.figure(figsize=(10,6))
        plt.plot(historical.index, historical, label="Historical Price", color='g')
        plt.plot(forecast_series.index, forecast_series, label=f"Predicted Price (Next {future_days} Days)", color='r')
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        st.pyplot(fig5)

        # Summary stats
        mean_price = future_predictions.mean()
        min_price = future_predictions.min()
        max_price = future_predictions.max()

        st.subheader("Expected Future Price Summary")
        st.write(f"📊 Over the next **{future_days} days**:")
        st.write(f"- 📈 **Expected Average Price:** ${mean_price:.2f}")
        st.write(f"- 🔻 **Lowest Predicted Price:** ${min_price:.2f}")
        st.write(f"- 🔺 **Highest Predicted Price:** ${max_price:.2f}")

except Exception as e:
    st.error(f"⚠️ Error loading data or model: {e}")
