import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Set page configuration
st.set_page_config(
    page_title="Stock Analyzer & Predictor",
    page_icon="📈",
    layout="wide"
)

# Main title
st.title("📊 Stock Analysis & Future Price Prediction")

# Popular Symbols Reference Table
with st.expander("📋 Popular Trading Symbols Reference"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("🏢 Major ETFs")
        etf_data = {
            "Symbol": ["SPY", "QQQ", "IWM", "VTI", "VOO"],
            "Name": ["S&P 500 ETF", "Nasdaq 100 ETF", "Russell 2000 ETF", "Total Stock Market ETF", "S&P 500 Index Fund"]
        }
        st.dataframe(pd.DataFrame(etf_data), hide_index=True)
    
    with col2:
        st.subheader("⚡ Energy & Oil")
        energy_data = {
            "Symbol": ["CL=F", "BZ=F", "XOM", "CVX", "XLE"],
            "Name": ["Crude Oil Futures", "Brent Oil Futures", "ExxonMobil", "Chevron", "Energy Select ETF"]
        }
        st.dataframe(pd.DataFrame(energy_data), hide_index=True)
    
    with col3:
        st.subheader("🥇 Metals & Commodities")
        metals_data = {
            "Symbol": ["GC=F", "SI=F", "HG=F", "PL=F", "PA=F"],
            "Name": ["Gold Futures", "Silver Futures", "Copper Futures", "Platinum Futures", "Palladium Futures"]
        }
        st.dataframe(pd.DataFrame(metals_data), hide_index=True)

st.markdown("---")

# Sidebar for settings
with st.sidebar:
    st.header("Analysis & Prediction Settings")
    
    # Input ticker symbol
    ticker_symbol = st.text_input("Ticker Symbol (e.g., AAPL, MSFT, GC=F for Gold)", value="GC=F")
    
    # Start date
    start_date = st.date_input("Data Start Date", value=date(2000, 1, 1))
    
    # Model settings
    st.subheader("Model Settings")
    seq_len = st.slider("Time Sequence Length", min_value=10, max_value=120, value=60, step=10)
    epochs = st.slider("Training Epochs", min_value=10, max_value=200, value=50, step=10)
    batch_size = st.slider("Batch Size", min_value=16, max_value=128, value=64, step=16)
    hidden_size = st.slider("Hidden Layer Size", min_value=16, max_value=256, value=64, step=16)
    num_layers = st.slider("LSTM Layers", min_value=1, max_value=3, value=1)
    learning_rate = st.select_slider("Learning Rate", options=[0.0001, 0.0005, 0.001, 0.005, 0.01], value=0.001)
    
    # Forecast period
    forecast_days = st.slider("Future Forecast Days", min_value=7, max_value=365, value=30)
    
    # Analysis button
    analyze_button = st.button("Analyze & Predict", type="primary")

# Define LSTM model
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward pass through LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Get output from last time step
        out = self.fc(out[:, -1, :])
        return out

# Technical Indicators Functions
def calculate_rsi(prices, window=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).fillna(0)
    loss = -delta.where(delta < 0, 0).fillna(0)
    
    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def money_flow_index(df, period=14):
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    money_flow = typical_price * df['Volume']
    
    positive_flow = money_flow.where(typical_price > typical_price.shift(1), 0)
    negative_flow = money_flow.where(typical_price < typical_price.shift(1), 0)
    
    positive_mf = positive_flow.rolling(period).sum()
    negative_mf = negative_flow.rolling(period).sum()
    
    money_ratio = positive_mf / negative_mf
    mfi = 100 - (100 / (1 + money_ratio))
    
    return mfi

def calculate_adx(df, period=14):
    # True Range
    df['TR'] = np.maximum(
        df['High'] - df['Low'],
        np.maximum(
            abs(df['High'] - df['Close'].shift(1)),
            abs(df['Low'] - df['Close'].shift(1))
        )
    )
    
    # Directional Movement
    df['Plus_DM'] = np.where(
        (df['High'] - df['High'].shift(1)) > (df['Low'].shift(1) - df['Low']),
        np.maximum(df['High'] - df['High'].shift(1), 0),
        0
    )
    
    df['Minus_DM'] = np.where(
        (df['Low'].shift(1) - df['Low']) > (df['High'] - df['High'].shift(1)),
        np.maximum(df['Low'].shift(1) - df['Low'], 0),
        0
    )
    
    # Smoothed TR and DM
    df['ATR'] = df['TR'].rolling(period).mean()
    df['Plus_DI'] = 100 * (df['Plus_DM'].rolling(period).mean() / df['ATR'])
    df['Minus_DI'] = 100 * (df['Minus_DM'].rolling(period).mean() / df['ATR'])
    
    # Directional Index
    df['DX'] = 100 * abs(df['Plus_DI'] - df['Minus_DI']) / (df['Plus_DI'] + df['Minus_DI'])
    
    # Average Directional Index
    adx = df['DX'].rolling(period).mean()
    
    return adx

# Function to add technical indicators
def add_technical_indicators(df):
    try:
        # Ensure we have the required columns
        required_cols = {'Date', 'Close', 'Open', 'High', 'Low', 'Volume'}
        if not required_cols.issubset(df.columns):
            # Try to map common column names
            column_mapping = {}
            for col in df.columns:
                if 'date' in col.lower():
                    column_mapping[col] = 'Date'
                elif 'close' in col.lower() or 'price' in col.lower():
                    column_mapping[col] = 'Close'
                elif 'open' in col.lower():
                    column_mapping[col] = 'Open'
                elif 'high' in col.lower():
                    column_mapping[col] = 'High'
                elif 'low' in col.lower():
                    column_mapping[col] = 'Low'
                elif 'volume' in col.lower():
                    column_mapping[col] = 'Volume'
            
            if column_mapping:
                df = df.rename(columns=column_mapping)
        
        # Check again if we have the required columns
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            st.warning(f"Cannot calculate all technical indicators due to missing columns: {missing_cols}")
            return df
        
        # Ensure we have enough data
        if len(df) < 30:
            st.warning(f"Insufficient data for technical indicators calculation (have {len(df)} rows, need at least 30)")
            return df
    
        df = df.copy()
        df = df.sort_values('Date').reset_index(drop=True)

        # Basic indicators
        df['Next_Close'] = df['Close'].shift(-1)
        df['O-C'] = df['Open'] - df['Close']
        df['H-L'] = df['High'] - df['Low']
        df['Oscillation'] = df[['Close', 'Open', 'High', 'Low']].std(axis=1)
        df['Oscillation_MA5'] = df['Oscillation'].rolling(5).mean()
        df['Change_MA5'] = df['Close'].pct_change().rolling(5).mean()

        # RSI
        df['RSI_14'] = calculate_rsi(df['Close'])

        # MACD
        df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
        df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

        # Bollinger Bands
        df['Middle_Band'] = df['Close'].rolling(20).mean()
        std_20 = df['Close'].rolling(20).std()
        df['Upper_Band'] = df['Middle_Band'] + (2 * std_20)
        df['Lower_Band'] = df['Middle_Band'] - (2 * std_20)
        df['BB_Width'] = (df['Upper_Band'] - df['Lower_Band']) / df['Middle_Band']

        # Z-Score
        df['Z_Score_20'] = (df['Close'] - df['Middle_Band']) / std_20

        # CCI
        typical_price = (df['Close'] + df['High'] + df['Low']) / 3
        mean_dev = lambda x: np.mean(np.abs(x - np.mean(x)))
        df['CCI_20'] = (typical_price - typical_price.rolling(20).mean()) / (0.015 * typical_price.rolling(20).apply(mean_dev))

        # Stochastic
        low_min_14 = df['Low'].rolling(14).min()
        high_max_14 = df['High'].rolling(14).max()
        df['Stoch_%K'] = 100 * ((df['Close'] - low_min_14) / (high_max_14 - low_min_14))
        df['Stoch_%D'] = df['Stoch_%K'].rolling(3).mean()

        # ATR
        df['Prev_Close'] = df['Close'].shift(1)
        df['TR'] = np.maximum(df['High'] - df['Low'],
                               np.maximum(abs(df['High'] - df['Prev_Close']),
                                         abs(df['Low'] - df['Prev_Close'])))
        df['ATR_14'] = df['TR'].rolling(14).mean()

        # OBV
        df['OBV'] = (df['Volume'] * np.sign(df['Close'].diff())).cumsum()

        # MFI
        df['MFI_14'] = money_flow_index(df)

        # ADX
        df['ADX_14'] = calculate_adx(df)

        # VWAP
        df['VWAP'] = (df['Close'] * df['Volume']).cumsum() / df['Volume'].cumsum()

        # Volatility
        df['Volatility_20'] = df['Close'].pct_change().rolling(20).std()

        # Volatility Direction
        df['Volatility_Direction'] = np.where(df['Close'].pct_change() > 0, 1, -1)

        # Beta
        df['Beta_20'] = df['Close'].pct_change() / df['Volatility_20']

        return df
    
    except Exception as e:
        st.error(f"Error calculating technical indicators: {str(e)}")
        return df

# Function to fetch stock data
@st.cache_data(ttl=3600)  # Cache data for one hour
def get_stock_data(ticker, start_date, end_date=None):
    if end_date is None:
        end_date = date.today()
    
    try:
        data = yf.download(ticker, start=start_date, end=end_date)
        if data.empty:
            return None
        
        data = data.reset_index()
        
        # Handle multi-level columns if they exist
        if isinstance(data.columns, pd.MultiIndex):
            # Flatten multi-level columns
            data.columns = [col[0] if isinstance(col, tuple) else col for col in data.columns]
        
        # Standardize column names
        column_mapping = {}
        for col in data.columns:
            col_lower = str(col).lower()
            if 'date' in col_lower or col_lower == 'date':
                column_mapping[col] = 'Date'
            elif 'open' in col_lower:
                column_mapping[col] = 'Open'
            elif 'high' in col_lower:
                column_mapping[col] = 'High'
            elif 'low' in col_lower:
                column_mapping[col] = 'Low'
            elif 'close' in col_lower and 'adj' not in col_lower:
                column_mapping[col] = 'Close'
            elif 'adj' in col_lower and 'close' in col_lower:
                column_mapping[col] = 'Adj Close'
            elif 'volume' in col_lower:
                column_mapping[col] = 'Volume'
        
        if column_mapping:
            data = data.rename(columns=column_mapping)
        
        return data
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None

# Function to create time sequences
def create_sequences(data, seq_len=60):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

# Function for training and prediction
def train_and_predict(X_train, y_train, X_test, y_test, hidden_size, num_layers, epochs, batch_size, learning_rate):
    # Convert data to PyTorch tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)
    
    # Determine device (CPU or GPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = LSTMModel(
        input_size=1, 
        hidden_size=hidden_size, 
        num_layers=num_layers, 
        output_size=1
    ).to(device)
    
    # Define loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Create progress bar
    progress_bar = st.progress(0)
    loss_container = st.empty()
    
    # Lists to store loss values
    train_losses = []
    val_losses = []
    
    # Training
    for epoch in range(1, epochs+1):
        model.train()
        train_loss = 0
        
        for i in range(0, len(X_train_t), batch_size):
            xb = X_train_t[i:i+batch_size].to(device)
            yb = y_train_t[i:i+batch_size].to(device)
            
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Calculate average loss for current epoch
        avg_train_loss = train_loss / (len(X_train_t) / batch_size)
        train_losses.append(avg_train_loss)
        
        # Evaluate model on test data
        model.eval()
        with torch.no_grad():
            val_preds = model(X_test_t.to(device))
            val_loss = criterion(val_preds, y_test_t.to(device)).item()
            val_losses.append(val_loss)
        
        # Update progress bar
        progress_bar.progress(epoch / epochs)
        loss_container.text(f"Epoch {epoch}/{epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss:.6f}")
    
    # Remove progress bar after completion
    progress_bar.empty()
    
    # Predict using trained model
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t.to(device)).cpu().numpy()
    
    return model, y_pred, train_losses, val_losses

# Function for future forecasting
def forecast_future(model, last_sequence, scaler, days=30, device="cpu"):
    # Copy of last sequence
    curr_seq = last_sequence.copy()
    predictions = []
    
    # Predict for each future day
    for _ in range(days):
        # Convert current sequence to tensor
        seq_tensor = torch.tensor(curr_seq.reshape(1, curr_seq.shape[0], 1), dtype=torch.float32).to(device)
        
        # Predict next value
        with torch.no_grad():
            next_pred = model(seq_tensor).cpu().numpy()[0, 0]
        
        # Add prediction to list
        predictions.append(next_pred)
        
        # Update sequence (remove first value and add new prediction)
        curr_seq = np.append(curr_seq[1:], next_pred)
    
    # Inverse transform predictions to original scale
    predictions_array = np.array(predictions).reshape(-1, 1)
    predictions_rescaled = scaler.inverse_transform(predictions_array).flatten()
    
    return predictions_rescaled

# Main application function
def main():
    if analyze_button:
        # Display loading message
        with st.spinner(f"Analyzing {ticker_symbol} data..."):
            # Fetch data
            data = get_stock_data(ticker_symbol, start_date)
            
            if data is None or data.empty:
                st.error(f"No data found for ticker {ticker_symbol}. Please check the symbol and try again.")
                return
            
            # Add technical indicators
            data_with_indicators = add_technical_indicators(data)
            
            # Display basic data
            st.subheader("📋 Basic Data")
            col1, col2 = st.columns([1, 3])
            
            with col1:
                st.dataframe(data.head())
                
                # Descriptive statistics
                st.subheader("📊 Descriptive Statistics")
                st.dataframe(data[['Close']].describe())
                
                # Stock information
                try:
                    ticker_info = yf.Ticker(ticker_symbol).info
                    if 'longName' in ticker_info:
                        st.subheader("ℹ️ Stock Information")
                        st.write(f"Name: {ticker_info.get('longName', ticker_symbol)}")
                        st.write(f"Sector: {ticker_info.get('sector', 'Not available')}")
                        st.write(f"Industry: {ticker_info.get('industry', 'Not available')}")
                except:
                    pass
            
            with col2:
                # Historical price chart
                st.subheader("📈 Historical Price")
                fig = px.line(data, x='Date', y='Close', title=f"Historical Price for {ticker_symbol}")
                fig.update_layout(xaxis_title="Date", yaxis_title="Close Price")
                st.plotly_chart(fig, use_container_width=True)
                
                # Daily returns chart
                data['Daily Return'] = data['Close'].pct_change() * 100
                fig = px.line(data, x='Date', y='Daily Return', title=f"Daily Returns for {ticker_symbol}")
                fig.update_layout(xaxis_title="Date", yaxis_title="Daily Return (%)")
                st.plotly_chart(fig, use_container_width=True)
            
            # Additional analysis
            st.subheader("📊 Additional Analysis")
            col1, col2 = st.columns(2)
            
            with col1:
                # Returns distribution
                fig = px.histogram(data, x='Daily Return', nbins=50, title="Daily Returns Distribution")
                fig.update_layout(xaxis_title="Daily Return (%)", yaxis_title="Frequency")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Candlestick chart for last 90 days
                recent_data = data.tail(90)
                fig = go.Figure(data=[go.Candlestick(
                    x=recent_data['Date'],
                    open=recent_data['Open'],
                    high=recent_data['High'],
                    low=recent_data['Low'],
                    close=recent_data['Close']
                )])
                fig.update_layout(title="Candlestick Chart (Last 90 Days)", xaxis_title="Date", yaxis_title="Price")
                st.plotly_chart(fig, use_container_width=True)
            
            # Technical Indicators
            st.subheader("📊 Technical Indicators")
            
            # Check if technical indicators were successfully calculated
            if 'RSI_14' in data_with_indicators.columns and 'MACD' in data_with_indicators.columns:
                # Select indicators to display
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    # RSI Chart
                    fig = px.line(data_with_indicators, x='Date', y='RSI_14', title="Relative Strength Index (RSI)")
                    fig.add_hline(y=70, line_dash="dash", line_color="red")
                    fig.add_hline(y=30, line_dash="dash", line_color="green")
                    fig.update_layout(xaxis_title="Date", yaxis_title="RSI")
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # MACD Chart
                    macd_df = data_with_indicators[['Date', 'MACD', 'Signal_Line']].dropna()
                    fig = px.line(macd_df, x='Date', y=['MACD', 'Signal_Line'], title="MACD")
                    fig.update_layout(xaxis_title="Date", yaxis_title="Value")
                    st.plotly_chart(fig, use_container_width=True)
                
                with col3:
                    # Bollinger Bands
                    if all(col in data_with_indicators.columns for col in ['Upper_Band', 'Middle_Band', 'Lower_Band']):
                        bb_df = data_with_indicators[['Date', 'Close', 'Upper_Band', 'Middle_Band', 'Lower_Band']].dropna()
                        fig = px.line(bb_df, x='Date', y=['Close', 'Upper_Band', 'Middle_Band', 'Lower_Band'], 
                                    title="Bollinger Bands")
                        fig.update_layout(xaxis_title="Date", yaxis_title="Price")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                         st.info("Bollinger Bands data not available for this ticker")
            else:
                 st.warning("Technical indicators could not be calculated for this ticker. This may be due to insufficient data or missing required columns.")
            
            # Build prediction model
            st.subheader("🧠 Building Prediction Model")
            
            # Prepare data for model
            prices = data[['Close']].values
            
            # Apply scaling
            scaler = MinMaxScaler()
            prices_scaled = scaler.fit_transform(prices)
            
            # Create sequences
            X, y = create_sequences(prices_scaled, seq_len)
            
            # Split data
            split = int(len(X) * 0.8)
            X_train, y_train = X[:split], y[:split]
            X_test, y_test = X[split:], y[split:]
            
            st.write(f"Training data size: {X_train.shape[0]} sequences")
            st.write(f"Testing data size: {X_test.shape[0]} sequences")
            
            # Train model
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            st.write(f"Training device: {device}")
            
            model, y_pred, train_losses, val_losses = train_and_predict(
                X_train, y_train, X_test, y_test, 
                hidden_size, num_layers, epochs, batch_size, learning_rate
            )
            
            # Inverse transform to get original values
            y_pred_inv = scaler.inverse_transform(y_pred)
            y_test_inv = scaler.inverse_transform(y_test)
            
            # Calculate performance metrics
            rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
            r2 = r2_score(y_test_inv, y_pred_inv)
            mape = np.mean(np.abs((y_test_inv - y_pred_inv) / y_test_inv)) * 100
            
            # Display performance metrics
            st.subheader("📏 Model Performance Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("RMSE", f"{rmse:.2f}")
            col2.metric("R² Score", f"{r2:.4f}")
            col3.metric("MAPE", f"{mape:.2f}%")
            
            # Loss curve plot
            st.subheader("📉 Loss Curve")
            loss_df = pd.DataFrame({
                'Epoch': range(1, epochs+1),
                'Training Loss': train_losses,
                'Validation Loss': val_losses
            })
            fig = px.line(loss_df, x='Epoch', y=['Training Loss', 'Validation Loss'], 
                          title="Loss Curve During Training")
            st.plotly_chart(fig, use_container_width=True)
            
            # Actual vs Predicted plot
            st.subheader("📊 Actual vs Predicted Values")
            
            # Create dates for plotting
            test_dates = data['Date'].iloc[split+seq_len:split+seq_len+len(y_test)]
            
            # Create DataFrame for plotting
            pred_df = pd.DataFrame({
                'Date': test_dates,
                'Actual': y_test_inv.flatten(),
                'Predicted': y_pred_inv.flatten()
            })
            
            # Comparison plot
            fig = px.line(pred_df, x='Date', y=['Actual', 'Predicted'], 
                          title="Actual vs Predicted Values Comparison")
            st.plotly_chart(fig, use_container_width=True)
            
            # Scatter plot
            fig = px.scatter(x=y_test_inv.flatten(), y=y_pred_inv.flatten(), 
                             title="Scatter Plot: Actual vs Predicted")
            fig.update_layout(xaxis_title="Actual Values", yaxis_title="Predicted Values")
            
            # Add 45-degree line
            max_val = max(np.max(y_test_inv), np.max(y_pred_inv))
            min_val = min(np.min(y_test_inv), np.min(y_pred_inv))
            fig.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val], 
                                     mode='lines', name='Perfect Match Line', 
                                     line=dict(color='red', dash='dash')))
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Future prediction
            st.subheader(f"🔮 Future Forecast for {forecast_days} Days")
            
            # Last known sequence
            last_sequence = X_test[-1]
            
            # Future prediction
            future_pred = forecast_future(model, last_sequence, scaler, forecast_days, device)
            
            # Create future dates
            last_date = data['Date'].iloc[-1]
            future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_days, freq='B')
            
            # Create DataFrame for future predictions
            future_df = pd.DataFrame({
                'Date': future_dates,
                'Predicted': future_pred
            })
            
            # Display future predictions
            st.dataframe(future_df)
            
            # Plot future predictions
            # Combine historical data with future predictions
            historical = data[['Date', 'Close']].rename(columns={'Close': 'Historical Price'})
            historical['Date'] = pd.to_datetime(historical['Date'])
            
            future_df['Date'] = pd.to_datetime(future_df['Date'])
            
            # Plot historical data and future predictions
            fig = go.Figure()
            
            # Add historical data
            fig.add_trace(go.Scatter(
                x=historical['Date'], 
                y=historical['Historical Price'],
                mode='lines',
                name='Historical Data',
                line=dict(color='blue')
            ))
            
            # Add future predictions
            fig.add_trace(go.Scatter(
                x=future_df['Date'], 
                y=future_df['Predicted'],
                mode='lines',
                name='Future Predictions',
                line=dict(color='red', dash='dash')
            ))
            
            # Add vertical line to separate historical data from predictions
            # Add a visual separator between historical and predicted data
            # Note: Using shapes instead of vline to avoid date format issues
            fig.add_shape(
                type="line",
                x0=last_date, x1=last_date,
                y0=0, y1=1,
                yref="paper",
                line=dict(color="green", width=2, dash="dash"),
            )
            
            # Add annotation for the separator
            fig.add_annotation(
                x=last_date,
                y=0.95,
                yref="paper",
                text="Last Known Date",
                showarrow=True,
                arrowhead=2,
                arrowcolor="green",
                bgcolor="white",
                bordercolor="green"
            )
            
            fig.update_layout(
                title=f"Future Forecast for {ticker_symbol} ({forecast_days} days)",
                xaxis_title="Date",
                yaxis_title="Price",
                legend_title="Data"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display last price and first predicted price
            last_price = data['Close'].iloc[-1]
            first_pred = future_pred[0]
            change = ((first_pred - last_price) / last_price) * 100
            
            st.subheader("📌 Prediction Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Last Known Price", f"{last_price:.2f}")
            col2.metric("Next Day Prediction", f"{first_pred:.2f}", f"{change:.2f}%")
            col3.metric(f"Prediction after {forecast_days} days", f"{future_pred[-1]:.2f}")
            
            # Download data
            st.subheader("📥 Download Data")
            
            # Convert data to CSV
            csv_historical = historical.to_csv(index=False).encode('utf-8')
            csv_predictions = future_df.to_csv(index=False).encode('utf-8')
            
            col1, col2 = st.columns(2)
            col1.download_button(
                label="Download Historical Data",
                data=csv_historical,
                file_name=f'{ticker_symbol}_historical_data.csv',
                mime='text/csv',
            )
            
            col2.download_button(
                label="Download Future Predictions",
                data=csv_predictions,
                file_name=f'{ticker_symbol}_future_predictions.csv',
                mime='text/csv',
            )

if __name__ == "__main__":
    main()