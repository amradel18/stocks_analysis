# 📊 Stock Analysis & Future Price Prediction

A comprehensive application for stock analysis and future price prediction using artificial intelligence and deep learning techniques.

## ✨ Key Features

### 📈 Financial Data Analysis
- Real-time financial data fetching from Yahoo Finance
- Interactive charts for historical prices
- Daily returns analysis and distribution
- Japanese candlestick charts for technical analysis

### 🔧 Technical Indicators (35 Indicators)
- **Momentum Indicators**: RSI, Stochastic, CCI
- **Trend Indicators**: MACD, ADX, EMA
- **Volatility Indicators**: Bollinger Bands, ATR
- **Volume Indicators**: OBV, MFI, VWAP
- **Volatility Measures**: Volatility, Beta, Z-Score

### 🤖 AI-Powered Prediction
- LSTM (Long Short-Term Memory) model for forecasting
- Customizable model settings
- Future price predictions for different periods
- Model accuracy evaluation using multiple metrics

### 📋 Symbol Reference Table
- Major Exchange-Traded Funds (ETFs)
- Energy and Oil stocks
- Metals and Commodities

## 🚀 Installation and Setup

### System Requirements
- Python 3.8 or higher
- 4GB RAM minimum
- Internet connection for data fetching

### Installation Steps

1. **Clone the Project**
```bash
git clone <repository-url>
cd stocks_analysis
```

2. **Create Virtual Environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac
```

3. **Install Requirements**
```bash
pip install -r requirements.txt
```

4. **Run the Application**
```bash
streamlit run stock_predictor_app.py
```

5. **Open the Application**
Open your browser and navigate to: `http://localhost:8501`

## 📖 User Guide

### 1. Analysis Setup
- Enter stock symbol (e.g., AAPL, MSFT, GC=F for Gold)
- Choose start date for data fetching
- Set model parameters as needed

### 2. Model Settings
- **Time Sequence Length**: Number of days used for prediction (10-120)
- **Training Epochs**: Training cycles (10-200)
- **Batch Size**: Number of samples per batch (16-128)
- **Hidden Layer Size**: Number of neurons (16-256)
- **LSTM Layers**: Model depth (1-3)
- **Learning Rate**: Model update speed

### 3. Forecast Period
- Choose number of days for future prediction (7-365 days)

### 4. Run Analysis
Click "Analyze & Predict" button to start the analysis

## 📊 Supported Technical Indicators

### Basic Price Indicators
- **Next_Close**: Expected next day closing price
- **O-C**: Open-Close price difference
- **H-L**: High-Low price difference
- **Oscillation**: Price oscillation measure

### Momentum Indicators
- **RSI_14**: Relative Strength Index (14-day)
- **Stoch_%K, %D**: Stochastic Oscillator
- **CCI_20**: Commodity Channel Index

### Trend Indicators
- **MACD**: Moving Average Convergence Divergence
- **EMA_12, EMA_26**: Exponential Moving Averages
- **ADX_14**: Average Directional Index

### Volatility Indicators
- **Bollinger Bands**: Upper, Lower, and Middle bands
- **ATR_14**: Average True Range
- **Volatility_20**: 20-day volatility

### Volume Indicators
- **OBV**: On-Balance Volume
- **MFI_14**: Money Flow Index
- **VWAP**: Volume Weighted Average Price

### Additional Indicators
- **Z_Score_20**: Z-Score standardization
- **Beta_20**: Beta coefficient
- **BB_Width**: Bollinger Bands width

## 🏗️ Project Structure

```
stocks_analysis/
├── stock_predictor_app.py    # Main application
├── requirements.txt         # Project dependencies
└── README.md               # This file
```

## 🔧 Main Files

### stock_predictor_app.py
Main application file containing:
- Interactive Streamlit interface
- Yahoo Finance data fetching functions
- Technical indicators calculations
- LSTM model for prediction
- Interactive charts and visualizations


### GOLD_Pdc.ipynb
Jupyter notebook specifically for gold analysis

## 🎯 Usage Examples

### US Stock Analysis
```
Stock Symbol: AAPL
Start Date: 2020-01-01
Forecast Period: 30 days
```

### Gold Analysis
```
Stock Symbol: GC=F
Start Date: 2015-01-01
Forecast Period: 60 days
```

### Cryptocurrency Analysis
```
Stock Symbol: BTC-USD
Start Date: 2018-01-01
Forecast Period: 14 days
```

## ⚙️ Advanced Settings

### Performance Optimization
- Use GPU if available for faster training
- Reduce data size for quick testing
- Adjust model parameters based on stock type

### Tips for Best Results
- Use sufficient data (at least one year)
- Test different model settings
- Monitor performance metrics during training

## 🚨 Important Warnings

⚠️ **This application is for educational and research purposes only**

- Not considered investment advice
- Financial markets involve risks
- Consult a financial expert before making investment decisions
- Past performance does not guarantee future results

## 🐛 Troubleshooting

### Common Issues and Solutions

**Data Fetching Error:**
- Verify stock symbol correctness
- Check internet connection
- Try a different stock symbol

**Slow Training:**
- Reduce number of epochs
- Reduce data size
- Use GPU if available

**Memory Issues:**
- Reduce batch size
- Reduce hidden layer size
- Use less data

## 🤝 Contributing

Contributions are welcome! You can:
- Report bugs
- Suggest new features
- Improve code
- Add new technical indicators

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

