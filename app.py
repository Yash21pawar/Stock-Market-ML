import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt

model = load_model('D:\Stock\Stock Predictions Model.keras')

st.header('Stock Market Prediction')

stock = st.text_input('Enter Stock Symbol','GOOG')
start = '2015-01-01'
end   = '2025-10-1'

data = yf.download(stock,start,end)

st.subheader('Stock Data')
st.write(data)


data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0,1))

pas_100_days = data_train.tail(100)
data_test = pd.concat([pas_100_days,data_test],ignore_index=True)
data_test_scale = scaler.fit_transform(data_test)

st.subheader('Price vs MA50 ')
ma_50_days = data.Close.rolling(50).mean()
fig1 = plt.figure(figsize=(8,6))
plt.plot(ma_50_days,'r')
plt.plot(data.Close,'g')
plt.show()
st.pyplot(fig1)

st.subheader('Price vs MA50 vs MA100')
ma_100_days = data.Close.rolling(100).mean()
fig2 = plt.figure(figsize=(8,6))
plt.plot(ma_50_days,'r')
plt.plot(ma_100_days,'b')
plt.plot(data.Close,'g')
plt.show()
st.pyplot(fig2) 

st.subheader('Price vs MA50 vs MA100 vs MA200')
ma_200_days = data.Close.rolling(200).mean()
fig3 = plt.figure(figsize=(8,6))
plt.plot(ma_50_days,'r')
plt.plot(ma_200_days,'b')
plt.plot(data.Close,'g')
plt.show()
st.pyplot(fig3)

x = []
y = []

for i in range(100, data_test_scale.shape[0]):
    x.append(data_test_scale[i-100:i])
    y.append(data_test_scale[i,0])
    
x,y = np.array(x),np.array(y)

predict = model.predict(x)

scale = 1/scaler.scale_

predict = predict * scale
y = y * scale

st.subheader('Price vs Predicted Price')
fig4 = plt.figure(figsize=(8,6))
plt.plot(predict,'r',label = 'Original Price')
plt.plot(y,'g',label = 'Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.show()
st.pyplot(fig4)

# ---- Future Forecast Section ----
st.subheader('Future Stock Price Prediction')

# Slider to choose number of days
future_days = st.slider('Select number of future days to predict', min_value=10, max_value=200, value=50, step=10)

last_100_days = data_test_scale[-100:]  # last 100 days scaled data
future_predictions = []

current_input = last_100_days.reshape(1, -1, 1)

for _ in range(future_days):
    next_pred = model.predict(current_input, verbose=0)[0,0]
    future_predictions.append(next_pred)

    # update sliding window
    current_input = np.append(current_input[:,1:,:], [[[next_pred]]], axis=1)

# ---- Proper inverse scaling ----
future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1,1)).flatten()

# Create future date index
last_date = data.index[-1]
future_dates = pd.date_range(last_date, periods=future_days+1, freq='B')[1:]  # business days

# Combine actual + predicted series
historical = data['Close']
forecast_series = pd.Series(future_predictions, index=future_dates)

# ---- Ensure smooth connection ----
last_price = historical.iloc[-1]
forecast_series = pd.concat([pd.Series([last_price], index=[historical.index[-1]]), forecast_series])

# Plot
fig5 = plt.figure(figsize=(10,6))
plt.plot(historical.index, historical, label="Historical Price", color='g')
plt.plot(forecast_series.index, forecast_series, label=f"Predicted Price (Next {future_days} Days)", color='r')
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
st.pyplot(fig5)

# ---- New Section: Mean Predicted Price ----
mean_price = future_predictions.mean()
min_price = future_predictions.min()
max_price = future_predictions.max()


st.subheader("Expected Future Price Summary")
st.write(f"📊 Over the next **{future_days} days**:")
st.write(f"- 📈 **Expected Average Price:** ${mean_price:.2f}")
st.write(f"- 🔻 **Lowest Predicted Price:** ${min_price:.2f}")
st.write(f"- 🔺 **Highest Predicted Price:** ${max_price:.2f}")
