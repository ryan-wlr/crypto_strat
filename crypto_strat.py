import os
from dotenv import load_dotenv
import time
import krakenex
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import signal
import sys
import socket
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import requests
import warnings
warnings.filterwarnings('ignore')

# Load .env for Kraken keys
DOTENV_PATH = r"C:\Users\ryan_\Documents\crypto\b\lumibot\.env"
print(f"Checking .env file at: {DOTENV_PATH}")
if os.path.isfile(DOTENV_PATH):
    load_dotenv(DOTENV_PATH)
    print(f".env file loaded from {DOTENV_PATH}")
else:
    print(f".env file not found at {DOTENV_PATH}")
    print("The bot will not be able to access Kraken API without API keys")
    # Continue anyway for testing

API_KEY = os.getenv("KRAKEN_API_KEY")
KRAKEN_API_SECRET = os.getenv("KRAKEN_API_SECRET")

print(f"API Key present: {bool(API_KEY)}")
print(f"API Secret present: {bool(KRAKEN_API_SECRET)}")

if not API_KEY or not KRAKEN_API_SECRET:
    print("WARNING: Kraken API key/secret not found in environment.")
    print("The bot will run in demo mode only")
    # Create dummy API object for testing
    k = None
else:
    k = krakenex.API(key=API_KEY, secret=KRAKEN_API_SECRET)

# Set timeout for API requests to prevent hanging
socket.setdefaulttimeout(30)  # 30 second timeout for all network operations

# Trading Configuration
SYMBOL = "XXBTZUSD"
MIN_BTC = 0.0002
USD_TRADE_VALUE = 1.0
SLEEP_SECONDS = 300  # 5 minutes for more responsive trading
CONFIDENCE_THRESHOLD = 0.7  # Minimum confidence for trade execution

# Global variables
running = True
position = 0  # 0: no position, 1: long, -1: short
ml_model = None
scaler = StandardScaler()
feature_history = []

def signal_handler(sig, frame):
    global running
    print(f"\n{datetime.now()}: Received shutdown signal. Stopping AI bot...")
    running = False
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

class AITradingBot:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            min_samples_split=5,
            min_samples_leaf=2
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_history = []
        self.price_history = []
        self.sentiment_cache = {}
        
    def fetch_ohlcv(self, symbol, timeframe='15m', limit=500):
        """Fetch historical OHLCV data from Kraken with error handling."""
        try:
            if k is None:
                print("No API connection available, creating mock data...")
                # Return mock data for testing
                dates = pd.date_range(start='2024-01-01', periods=limit, freq='15T')
                np.random.seed(42)
                price = 50000 + np.cumsum(np.random.randn(limit) * 100)
                volume = np.random.uniform(0.1, 2.0, limit)
                
                df = pd.DataFrame({
                    'timestamp': dates,
                    'open': price,
                    'high': price * (1 + np.random.uniform(0, 0.02, limit)),
                    'low': price * (1 - np.random.uniform(0, 0.02, limit)),
                    'close': price,
                    'vwap': price,
                    'volume': volume
                })
                print(f"Generated {len(df)} rows of mock data")
                return df
                
            interval_map = {'5m': 5, '15m': 15, '30m': 30, '1h': 60, '4h': 240, '1d': 1440}
            interval = interval_map.get(timeframe, 15)
            
            print(f"{datetime.now()}: Fetching OHLCV data for {symbol} ({timeframe})...")
            ohlcv = k.query_public('OHLC', {'pair': symbol, 'interval': interval})
            
            if ohlcv.get('error') and ohlcv['error']:
                print(f"{datetime.now()}: Kraken API error:", ohlcv['error'])
                return pd.DataFrame()
            
            data = ohlcv['result'][symbol]
            df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'vwap', 'volume', 'count'])
            
            # Convert to proper data types
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
            for col in ['open', 'high', 'low', 'close', 'vwap', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            print(f"{datetime.now()}: Successfully fetched {len(df)} rows of data")
            return df.dropna()
            
        except Exception as e:
            print(f"{datetime.now()}: Error fetching OHLCV data: {e}")
            return pd.DataFrame()
    
    def get_fear_greed_index(self):
        """Get Fear & Greed Index for market sentiment."""
        try:
            url = "https://api.alternative.me/fng/"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                return int(data['data'][0]['value'])
            return 50  # Neutral if API fails
        except:
            return 50
    
    def calculate_technical_indicators(self, df):
        """Calculate comprehensive technical indicators using pandas."""
        if len(df) < 50:
            return df
        
        try:
            # Price-based indicators
            df['sma_20'] = df['close'].rolling(window=20).mean()
            df['sma_50'] = df['close'].rolling(window=50).mean()
            df['ema_12'] = df['close'].ewm(span=12).mean()
            df['ema_26'] = df['close'].ewm(span=26).mean()
            
            # MACD
            df['macd'] = df['ema_12'] - df['ema_26']
            df['macd_signal'] = df['macd'].ewm(span=9).mean()
            df['macd_histogram'] = df['macd'] - df['macd_signal']
            
            # RSI
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # Bollinger Bands
            df['bb_middle'] = df['close'].rolling(window=20).mean()
            bb_std = df['close'].rolling(window=20).std()
            df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
            df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
            df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
            df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
            
            # Stochastic Oscillator
            low_min = df['low'].rolling(window=14).min()
            high_max = df['high'].rolling(window=14).max()
            df['stoch_k'] = 100 * (df['close'] - low_min) / (high_max - low_min)
            df['stoch_d'] = df['stoch_k'].rolling(window=3).mean()
            
            # Williams %R
            df['williams_r'] = -100 * (high_max - df['close']) / (high_max - low_min)
            
            # Volume indicators
            df['volume_sma'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
            
            # Price momentum
            df['price_change_1'] = df['close'].pct_change(1)
            df['price_change_5'] = df['close'].pct_change(5)
            df['price_change_20'] = df['close'].pct_change(20)
            
            # Volatility and ATR
            df['volatility'] = df['close'].rolling(window=20).std()
            high_low = df['high'] - df['low']
            high_close = np.abs(df['high'] - df['close'].shift())
            low_close = np.abs(df['low'] - df['close'].shift())
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            df['atr'] = true_range.rolling(window=14).mean()
            
            # Support/Resistance levels
            df['resistance'] = df['high'].rolling(window=20).max()
            df['support'] = df['low'].rolling(window=20).min()
            df['support_resistance_ratio'] = (df['close'] - df['support']) / (df['resistance'] - df['support'])
            
            return df
            
        except Exception as e:
            print(f"Error calculating indicators: {e}")
            return df
    
    def extract_features(self, df):
        """Extract features for ML model."""
        if len(df) < 50:
            return None
        
        latest = df.iloc[-1]
        features = []
        
        try:
            # Technical indicators
            features.extend([
                latest['rsi'] if not pd.isna(latest['rsi']) else 50,
                latest['macd'] if not pd.isna(latest['macd']) else 0,
                latest['macd_signal'] if not pd.isna(latest['macd_signal']) else 0,
                latest['bb_position'] if not pd.isna(latest['bb_position']) else 0.5,
                latest['bb_width'] if not pd.isna(latest['bb_width']) else 0,
                latest['stoch_k'] if not pd.isna(latest['stoch_k']) else 50,
                latest['stoch_d'] if not pd.isna(latest['stoch_d']) else 50,
                latest['williams_r'] if not pd.isna(latest['williams_r']) else -50,
                latest['volume_ratio'] if not pd.isna(latest['volume_ratio']) else 1,
                latest['support_resistance_ratio'] if not pd.isna(latest['support_resistance_ratio']) else 0.5,
            ])
            
            # Price momentum features
            features.extend([
                latest['price_change_1'] if not pd.isna(latest['price_change_1']) else 0,
                latest['price_change_5'] if not pd.isna(latest['price_change_5']) else 0,
                latest['price_change_20'] if not pd.isna(latest['price_change_20']) else 0,
            ])
            
            # Moving average relationships
            sma_20 = latest['sma_20'] if not pd.isna(latest['sma_20']) else latest['close']
            sma_50 = latest['sma_50'] if not pd.isna(latest['sma_50']) else latest['close']
            features.extend([
                (latest['close'] - sma_20) / sma_20,
                (latest['close'] - sma_50) / sma_50,
                (sma_20 - sma_50) / sma_50 if sma_50 != 0 else 0,
            ])
            
            # Volatility features
            features.extend([
                latest['volatility'] / latest['close'] if not pd.isna(latest['volatility']) and latest['close'] != 0 else 0,
                latest['atr'] / latest['close'] if not pd.isna(latest['atr']) and latest['close'] != 0 else 0,
            ])
            
            # Market sentiment
            fear_greed = self.get_fear_greed_index()
            features.append(fear_greed / 100.0)  # Normalize to 0-1
            
            # Time-based features
            now = datetime.now()
            features.extend([
                now.hour / 24.0,  # Hour of day
                now.weekday() / 6.0,  # Day of week
            ])
            
            return np.array(features).reshape(1, -1)
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def create_labels(self, df, future_periods=3):
        """Create labels for training (future price movement)."""
        if len(df) < future_periods + 1:
            return np.array([])
        
        labels = []
        for i in range(len(df) - future_periods):
            current_price = df.iloc[i]['close']
            future_price = df.iloc[i + future_periods]['close']
            
            price_change = (future_price - current_price) / current_price
            
            # Multi-class classification: 0=sell, 1=hold, 2=buy
            if price_change > 0.003:  # > 0.3% increase
                labels.append(2)  # Buy
            elif price_change < -0.003:  # < -0.3% decrease
                labels.append(0)  # Sell
            else:
                labels.append(1)  # Hold
        
        return np.array(labels)
    
    def train_model(self, df):
        """Train the ML model with historical data."""
        try:
            print(f"{datetime.now()}: Training AI model...")
            
            if len(df) < 100:
                print("Not enough data to train model")
                return False
            
            # Calculate indicators
            df = self.calculate_technical_indicators(df)
            
            # Extract features and labels
            features_list = []
            for i in range(50, len(df) - 3):  # Leave some data for prediction
                temp_df = df.iloc[:i+1]
                features = self.extract_features(temp_df)
                if features is not None:
                    features_list.append(features.flatten())
            
            if len(features_list) < 50:
                print("Not enough valid features for training")
                return False
            
            X = np.array(features_list)
            y = self.create_labels(df[50:])
            
            if len(X) != len(y) or len(y) == 0:
                print(f"Feature/label mismatch: X={len(X)}, y={len(y)}")
                return False
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Train model
            self.model.fit(X_scaled, y)
            self.is_trained = True
            
            print(f"{datetime.now()}: AI model trained successfully with {len(X)} samples")
            return True
            
        except Exception as e:
            print(f"Error training model: {e}")
            return False
    
    def predict_signal(self, df):
        """Predict trading signal using trained model."""
        if not self.is_trained:
            return 1, 0.0  # Hold with no confidence
        
        try:
            features = self.extract_features(df)
            if features is None:
                return 1, 0.0
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            # Get prediction and confidence
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            confidence = max(probabilities)
            
            return prediction, confidence
            
        except Exception as e:
            print(f"Error making prediction: {e}")
            return 1, 0.0
    
    def place_order(self, side, usd_value, price):
        """Place order with enhanced error handling."""
        try:
            if k is None:
                print(f"{datetime.now()}: DEMO MODE - Would place {side} order for ${usd_value:.2f} at ${price:.2f}")
                return {"result": "demo_order", "demo": True}
                
            trade_amount = round(usd_value / price, 6)
            
            if trade_amount < MIN_BTC:
                print(f"{datetime.now()}: Trade amount {trade_amount:.8f} BTC below minimum {MIN_BTC:.8f}")
                return None
            
            # Simulate order for safety (remove 'validate': 'true' for real trading)
            order_args = {
                'pair': SYMBOL,
                'type': side,
                'ordertype': 'market',
                'volume': str(trade_amount),
                'validate': 'true'  # Remove this line for real trading
            }
            
            print(f"{datetime.now()}: Simulating {side} order for {trade_amount:.8f} BTC...")
            order = k.query_private('AddOrder', order_args)
            
            if order.get('error'):
                print(f"{datetime.now()}: Order error: {order['error']}")
                return None
            
            print(f"{datetime.now()}: Order simulated successfully: {side} {trade_amount:.8f} BTC at ${price:.2f}")
            return order
            
        except Exception as e:
            print(f"{datetime.now()}: Error placing order: {e}")
            return None
    
    def run_trading_loop(self):
        """Main AI trading loop."""
        global position, running
        
        print(f"{datetime.now()}: Starting AI Bitcoin Trading Bot...")
        print(f"Press Ctrl+C to stop the bot gracefully")
        
        # Initial model training
        initial_df = self.fetch_ohlcv(SYMBOL, '15m', 500)
        if not initial_df.empty:
            self.train_model(initial_df)
        
        consecutive_errors = 0
        max_consecutive_errors = 5
        
        while running:
            try:
                print(f"\n{datetime.now()}: === AI Trading Cycle Start ===")
                
                # Fetch fresh data
                df = self.fetch_ohlcv(SYMBOL, '15m', 200)
                if df.empty:
                    print("No data available, waiting...")
                    time.sleep(SLEEP_SECONDS)
                    consecutive_errors += 1
                    if consecutive_errors >= max_consecutive_errors:
                        print("Too many consecutive errors, stopping bot")
                        break
                    continue
                
                consecutive_errors = 0
                
                # Calculate indicators
                df = self.calculate_technical_indicators(df)
                current_price = df.iloc[-1]['close']
                
                # Get AI prediction
                prediction, confidence = self.predict_signal(df)
                
                print(f"{datetime.now()}: Current Price: ${current_price:.2f}")
                print(f"{datetime.now()}: AI Prediction: {['SELL', 'HOLD', 'BUY'][prediction]} (Confidence: {confidence:.2f})")
                
                # Execute trades based on AI prediction and confidence
                if confidence >= CONFIDENCE_THRESHOLD:
                    if prediction == 2 and position != 1:  # Buy signal
                        if position == -1:  # Close short position
                            self.place_order('buy', USD_TRADE_VALUE * 2, current_price)
                        else:
                            self.place_order('buy', USD_TRADE_VALUE, current_price)
                        position = 1
                        print(f"{datetime.now()}: AI ENTERED LONG POSITION")
                    
                    elif prediction == 0 and position != -1:  # Sell signal
                        if position == 1:  # Close long position
                            self.place_order('sell', USD_TRADE_VALUE * 2, current_price)
                        else:
                            self.place_order('sell', USD_TRADE_VALUE, current_price)
                        position = -1
                        print(f"{datetime.now()}: AI ENTERED SHORT POSITION")
                
                else:
                    print(f"{datetime.now()}: Confidence too low, holding position")
                
                print(f"{datetime.now()}: Current Position: {['SHORT', 'NEUTRAL', 'LONG'][position + 1]}")
                
                # Retrain model periodically with new data
                if len(df) >= 100:
                    retrain_success = self.train_model(df)
                    if retrain_success:
                        print(f"{datetime.now()}: AI model retrained successfully")
                
                # Sleep until next cycle
                print(f"{datetime.now()}: Sleeping for {SLEEP_SECONDS} seconds...")
                for i in range(SLEEP_SECONDS):
                    if not running:
                        break
                    time.sleep(1)
                
            except KeyboardInterrupt:
                print(f"\n{datetime.now()}: Keyboard interrupt received")
                break
            except Exception as e:
                print(f"{datetime.now()}: Error in main loop: {e}")
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_errors:
                    print("Too many consecutive errors, stopping bot")
                    break
                time.sleep(SLEEP_SECONDS)
        
        print(f"{datetime.now()}: AI Trading Bot stopped")

def main():
    """Main function to run the AI trading bot."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        print("All required libraries available, starting AI bot...")
    except ImportError as e:
        print(f"Missing required library: {e}")
        print("Please install required packages:")
        print("pip install scikit-learn requests")
        return
    
    bot = AITradingBot()
    bot.run_trading_loop()

if __name__ == "__main__":
    print("=== AI Crypto Trading Bot Starting ===")
    print("Loading required libraries...")
    try:
        main()
    except Exception as e:
        print(f"Error starting bot: {e}")
        import traceback
        traceback.print_exc()
