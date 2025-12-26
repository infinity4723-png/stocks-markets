"""
Swing Trading Backtesting Engine
================================
A comprehensive backtesting system for confluence-based algorithmic swing trading.

Author: Built for Alok's Nifty 50 trading strategy
Date: December 2025
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# SIGNAL CALCULATION FUNCTIONS
# ============================================================================

def calculate_triple_confirmation(df: pd.DataFrame, idx: int) -> bool:
    """
    Signal 1: Triple Confirmation (BUY)
    - SMA_20 > SMA_50
    - MACD > MACD_Signal
    - RSI_14 > 50
    """
    try:
        return (df.loc[idx, 'SMA_20'] > df.loc[idx, 'SMA_50'] and
                df.loc[idx, 'MACD'] > df.loc[idx, 'MACD_Signal'] and
                df.loc[idx, 'RSI_14'] > 50)
    except:
        return False


def calculate_trend_momentum(df: pd.DataFrame, idx: int) -> bool:
    """
    Signal 2: Trend + Momentum (BUY)
    - Close > SMA_20
    - ADX > 25
    - Plus_DI > Minus_DI
    - MACD > 0
    """
    try:
        return (df.loc[idx, 'Close'] > df.loc[idx, 'SMA_20'] and
                df.loc[idx, 'ADX'] > 25 and
                df.loc[idx, 'Plus_DI'] > df.loc[idx, 'Minus_DI'] and
                df.loc[idx, 'MACD'] > 0)
    except:
        return False


def calculate_oversold_reversal(df: pd.DataFrame, idx: int) -> bool:
    """
    Signal 3: Oversold Reversal (BUY)
    - RSI_14 < 30 OR (RSI crossed above 30 in last 3 days)
    - Close < BB_Lower OR (Close within 1% of BB_Lower)
    - Volume > Avg_Volume_20 × 1.2
    - MACD_Hist increasing (today > yesterday)
    """
    try:
        idx_pos = df.index.get_loc(idx)
        if idx_pos < 3:
            return False
        
        # RSI condition
        rsi_current = df.loc[idx, 'RSI_14']
        rsi_condition = rsi_current < 30
        
        # Check RSI crossover in last 3 days
        if not rsi_condition:
            for i in range(1, 4):
                if idx_pos - i >= 0:
                    prev_idx = df.index[idx_pos - i]
                    if df.loc[prev_idx, 'RSI_14'] < 30 <= rsi_current:
                        rsi_condition = True
                        break
        
        # Bollinger Band condition
        close = df.loc[idx, 'Close']
        bb_lower = df.loc[idx, 'BB_Lower']
        bb_condition = close < bb_lower or close <= bb_lower * 1.01
        
        # Volume condition
        volume_condition = df.loc[idx, 'Volume'] > df.loc[idx, 'Avg_Volume_20'] * 1.2
        
        # MACD histogram increasing
        prev_idx = df.index[idx_pos - 1]
        macd_hist_increasing = df.loc[idx, 'MACD_Hist'] > df.loc[prev_idx, 'MACD_Hist']
        
        return rsi_condition and bb_condition and volume_condition and macd_hist_increasing
    except:
        return False


def calculate_breakout_confirmation(df: pd.DataFrame, idx: int) -> bool:
    """
    Signal 4: Breakout Confirmation (BUY)
    - Close > SMA_50
    - Volume_Ratio > 1.5
    - MACD > 0
    - ADX increasing (today > 5 days ago)
    """
    try:
        idx_pos = df.index.get_loc(idx)
        if idx_pos < 5:
            return False
        
        close_condition = df.loc[idx, 'Close'] > df.loc[idx, 'SMA_50']
        volume_condition = df.loc[idx, 'Volume_Ratio'] > 1.5
        macd_condition = df.loc[idx, 'MACD'] > 0
        
        # ADX increasing compared to 5 days ago
        prev_5_idx = df.index[idx_pos - 5]
        adx_increasing = df.loc[idx, 'ADX'] > df.loc[prev_5_idx, 'ADX']
        
        return close_condition and volume_condition and macd_condition and adx_increasing
    except:
        return False


def calculate_strong_trend_entry(df: pd.DataFrame, idx: int) -> bool:
    """
    Signal 5: Strong Trend Entry (BUY)
    - SMA_20 > SMA_50 > SMA_200 (all aligned)
    - ADX > 30
    - Close within 3% of SMA_20
    - RSI_14 between 50 and 60
    """
    try:
        sma_aligned = (df.loc[idx, 'SMA_20'] > df.loc[idx, 'SMA_50'] > df.loc[idx, 'SMA_200'])
        adx_condition = df.loc[idx, 'ADX'] > 30
        
        close = df.loc[idx, 'Close']
        sma_20 = df.loc[idx, 'SMA_20']
        close_near_sma = abs(close - sma_20) / sma_20 <= 0.03
        
        rsi = df.loc[idx, 'RSI_14']
        rsi_condition = 50 <= rsi <= 60
        
        return sma_aligned and adx_condition and close_near_sma and rsi_condition
    except:
        return False


def calculate_triple_warning(df: pd.DataFrame, idx: int) -> bool:
    """
    Signal 6: Triple Warning (SELL)
    - SMA_20 < SMA_50
    - MACD < MACD_Signal
    - RSI_14 < 50
    """
    try:
        return (df.loc[idx, 'SMA_20'] < df.loc[idx, 'SMA_50'] and
                df.loc[idx, 'MACD'] < df.loc[idx, 'MACD_Signal'] and
                df.loc[idx, 'RSI_14'] < 50)
    except:
        return False


def calculate_trend_exhaustion(df: pd.DataFrame, idx: int) -> bool:
    """
    Signal 7: Trend Exhaustion (SELL)
    - Close < SMA_20
    - ADX > 40 AND (ADX today < ADX 5 days ago)
    - RSI divergence: RSI lower high while price higher high in last 10 days
    - Volume < Avg_Volume_20 × 0.8
    """
    try:
        idx_pos = df.index.get_loc(idx)
        if idx_pos < 10:
            return False
        
        close_condition = df.loc[idx, 'Close'] < df.loc[idx, 'SMA_20']
        
        # ADX condition
        adx_current = df.loc[idx, 'ADX']
        prev_5_idx = df.index[idx_pos - 5]
        adx_condition = adx_current > 40 and adx_current < df.loc[prev_5_idx, 'ADX']
        
        # RSI divergence - simplified check
        rsi_divergence = False
        try:
            recent_data = df.iloc[idx_pos-10:idx_pos+1]
            price_high_recent = recent_data['Close'].max()
            rsi_at_price_high = recent_data.loc[recent_data['Close'] == price_high_recent, 'RSI_14'].iloc[0]
            rsi_current = df.loc[idx, 'RSI_14']
            
            if df.loc[idx, 'Close'] > price_high_recent * 0.98:  # Near recent high
                rsi_divergence = rsi_current < rsi_at_price_high
        except:
            pass
        
        volume_condition = df.loc[idx, 'Volume'] < df.loc[idx, 'Avg_Volume_20'] * 0.8
        
        return close_condition and adx_condition and rsi_divergence and volume_condition
    except:
        return False


def calculate_overbought_reversal(df: pd.DataFrame, idx: int) -> bool:
    """
    Signal 8: Overbought Reversal (SELL)
    - RSI_14 > 70 OR (RSI crossed below 70 in last 3 days)
    - Close > BB_Upper OR (Close within 1% of BB_Upper)
    - MACD_Hist decreasing (today < yesterday)
    - Volume < Avg_Volume_20
    """
    try:
        idx_pos = df.index.get_loc(idx)
        if idx_pos < 3:
            return False
        
        # RSI condition
        rsi_current = df.loc[idx, 'RSI_14']
        rsi_condition = rsi_current > 70
        
        # Check RSI crossover in last 3 days
        if not rsi_condition:
            for i in range(1, 4):
                if idx_pos - i >= 0:
                    prev_idx = df.index[idx_pos - i]
                    if df.loc[prev_idx, 'RSI_14'] > 70 >= rsi_current:
                        rsi_condition = True
                        break
        
        # Bollinger Band condition
        close = df.loc[idx, 'Close']
        bb_upper = df.loc[idx, 'BB_Upper']
        bb_condition = close > bb_upper or close >= bb_upper * 0.99
        
        # MACD histogram decreasing
        prev_idx = df.index[idx_pos - 1]
        macd_hist_decreasing = df.loc[idx, 'MACD_Hist'] < df.loc[prev_idx, 'MACD_Hist']
        
        # Volume condition
        volume_condition = df.loc[idx, 'Volume'] < df.loc[idx, 'Avg_Volume_20']
        
        return rsi_condition and bb_condition and macd_hist_decreasing and volume_condition
    except:
        return False


def calculate_breakdown_confirmation(df: pd.DataFrame, idx: int) -> bool:
    """
    Signal 9: Breakdown Confirmation (SELL)
    - Close < SMA_50
    - Volume_Ratio > 2.0
    - MACD < 0
    - Minus_DI > Plus_DI
    """
    try:
        return (df.loc[idx, 'Close'] < df.loc[idx, 'SMA_50'] and
                df.loc[idx, 'Volume_Ratio'] > 2.0 and
                df.loc[idx, 'MACD'] < 0 and
                df.loc[idx, 'Minus_DI'] > df.loc[idx, 'Plus_DI'])
    except:
        return False


# ============================================================================
# SCORING FUNCTIONS
# ============================================================================

def calculate_buy_score(df: pd.DataFrame, idx: int, config: Dict) -> float:
    """
    Calculate buy score (0-100) based on all buy signals.
    """
    score = 0
    
    if calculate_triple_confirmation(df, idx):
        score += config['buy_signals']['triple_confirmation']
    
    if calculate_trend_momentum(df, idx):
        score += config['buy_signals']['trend_momentum']
    
    if calculate_oversold_reversal(df, idx):
        score += config['buy_signals']['oversold_reversal']
    
    if calculate_breakout_confirmation(df, idx):
        score += config['buy_signals']['breakout_confirmation']
    
    if calculate_strong_trend_entry(df, idx):
        score += config['buy_signals']['strong_trend_entry']
    
    return score


def calculate_sell_score(df: pd.DataFrame, idx: int, config: Dict) -> float:
    """
    Calculate sell score (0-100) based on all sell signals.
    """
    score = 0
    
    if calculate_triple_warning(df, idx):
        score += config['sell_signals']['triple_warning']
    
    if calculate_trend_exhaustion(df, idx):
        score += config['sell_signals']['trend_exhaustion']
    
    if calculate_overbought_reversal(df, idx):
        score += config['sell_signals']['overbought_reversal']
    
    if calculate_breakdown_confirmation(df, idx):
        score += config['sell_signals']['breakdown_confirmation']
    
    return score


# ============================================================================
# BACKTESTING ENGINE
# ============================================================================

class SwingBacktester:
    """
    Comprehensive backtesting engine for swing trading with scaled entries/exits.
    """
    
    def __init__(self, stock_data: Dict[str, pd.DataFrame], config: Dict):
        """
        Initialize backtester with stock data and configuration.
        
        Parameters:
        -----------
        stock_data : dict
            Dictionary of {symbol: DataFrame} with OHLCV + indicators
        config : dict
            Configuration dictionary with all parameters
        """
        self.stock_data = stock_data
        self.config = config
        self.positions = {}  # Current open positions
        self.closed_positions = []  # History of closed positions
        self.transactions = []  # All buy/sell transactions
        self.stop_loss_hits = []  # Stop loss exits
        self.daily_portfolio = []  # Daily portfolio value tracking
        self.cash = config['capital']['total']
        self.initial_capital = config['capital']['total']
        
    def calculate_stop_loss(self, symbol: str, avg_entry_price: float, current_date) -> float:
        """
        Calculate stop loss price based on ATR.
        
        Parameters:
        -----------
        symbol : str
            Stock symbol
        avg_entry_price : float
            Average entry price of the position
        current_date : datetime
            Current date for ATR lookup
        
        Returns:
        --------
        float : Stop loss price
        """
        try:
            df = self.stock_data[symbol]
            atr = df.loc[current_date, 'ATR_14']
            multiplier = self.config['stop_loss']['atr_multiplier']
            stop_loss = avg_entry_price - (multiplier * atr)
            return stop_loss
        except:
            return avg_entry_price * 0.95  # Fallback: 5% stop loss
    
    def get_position_value(self, symbol: str, current_price: float) -> float:
        """Get current value of a position."""
        if symbol not in self.positions:
            return 0
        
        total_qty = sum(lot['quantity'] for lot in self.positions[symbol]['lots'])
        return total_qty * current_price
    
    def get_average_entry_price(self, symbol: str) -> float:
        """Calculate average entry price of a position."""
        if symbol not in self.positions:
            return 0
        
        lots = self.positions[symbol]['lots']
        total_cost = sum(lot['quantity'] * lot['price'] for lot in lots)
        total_qty = sum(lot['quantity'] for lot in lots)
        
        return total_cost / total_qty if total_qty > 0 else 0
    
    def get_position_percentage(self, symbol: str) -> float:
        """Get current position size as percentage of max allocation."""
        if symbol not in self.positions:
            return 0
        
        current_value = sum(lot['quantity'] * lot['price'] for lot in self.positions[symbol]['lots'])
        max_allocation = self.config['capital']['per_stock_max']
        
        return (current_value / max_allocation) * 100
    
    def execute_buy(self, symbol: str, date, price: float, buy_score: float, 
                    spread: float, target_pct: float) -> bool:
        """
        Execute a buy order.
        
        Parameters:
        -----------
        symbol : str
            Stock symbol
        date : datetime
            Transaction date
        price : float
            Buy price
        buy_score : float
            Current buy score
        spread : float
            Score spread (buy - sell)
        target_pct : float
            Target cumulative position percentage
        
        Returns:
        --------
        bool : True if buy executed successfully
        """
        max_allocation = self.config['capital']['per_stock_max']
        current_pct = self.get_position_percentage(symbol)
        
        # Calculate how much more to buy
        increment_pct = target_pct - current_pct
        if increment_pct <= 0:
            return False
        
        # Calculate quantity and cost
        increment_value = max_allocation * (increment_pct / 100)
        
    

        
        # Calculate quantity
        quantity = np.round(increment_value / price,0)
        increment_value = price * quantity
        # Apply commission and slippage    
        commission = increment_value * (self.config['backtest']['commission_pct'] / 100)
        slippage = increment_value * (self.config['backtest']['slippage_pct'] / 100)
        total_cost = increment_value + commission + slippage
        # Check if we have enough cash
        if total_cost > self.cash:
            return False
        
        # Initialize position if new
        if symbol not in self.positions:
            self.positions[symbol] = {
                'lots': [],
                'entry_date': date
            }
        
        # Add lot
        self.positions[symbol]['lots'].append({
            'date': date,
            'price': price,
            'quantity': quantity,
            'cost': total_cost
        })
        
        # Update cash
        self.cash -= total_cost
        
        # Record transaction
        self.transactions.append({
            'date': date,
            'symbol': symbol,
            'action': 'BUY',
            'price': price,
            'quantity': quantity,
            'cost': total_cost,
            'buy_score': buy_score,
            'sell_score': buy_score - spread,
            'spread': spread,
            'position_pct': target_pct
        })
        
        return True
    
    def execute_sell(self, symbol: str, date, price: float, sell_score: float,
                     spread: float, target_pct: float, reason: str = 'SIGNAL') -> bool:
        """
        Execute a sell order (FIFO).
        
        Parameters:
        -----------
        symbol : str
            Stock symbol
        date : datetime
            Transaction date
        price : float
            Sell price
        sell_score : float
            Current sell score
        spread : float
            Score spread (buy - sell)
        target_pct : float
            Target cumulative position percentage to EXIT (e.g., 25 means sell 25% of total)
        reason : str
            Reason for sell (SIGNAL or STOP_LOSS)
        
        Returns:
        --------
        bool : True if sell executed successfully
        """
        if symbol not in self.positions or not self.positions[symbol]['lots']:
            return False
        
        max_allocation = self.config['capital']['per_stock_max']
        current_value = sum(lot['quantity'] * lot['price'] for lot in self.positions[symbol]['lots'])
        total_qty = sum(lot['quantity'] for lot in self.positions[symbol]['lots'])
        
        # Calculate how much to sell
        sell_value = max_allocation * (target_pct / 100)
        sell_qty = np.round(sell_value / price,0)
        
        # Can't sell more than we have
        if sell_qty > total_qty:
            sell_qty = total_qty
        
        remaining_to_sell = sell_qty
        lots_to_remove = []
        
        # Sell FIFO
        for i, lot in enumerate(self.positions[symbol]['lots']):
            if remaining_to_sell <= 0:
                break
            
            if lot['quantity'] <= remaining_to_sell:
                # Sell entire lot
                qty_sold = lot['quantity']
                remaining_to_sell -= qty_sold
                lots_to_remove.append(i)
            else:
                # Partial sell
                qty_sold = remaining_to_sell
                lot['quantity'] -= qty_sold
                remaining_to_sell = 0
        
        # Remove fully sold lots
        for i in reversed(lots_to_remove):
            sold_lot = self.positions[symbol]['lots'].pop(i)
            
            # Record closed position
            proceeds = sold_lot['quantity'] * price
            commission = proceeds * (self.config['backtest']['commission_pct'] / 100)
            slippage = proceeds * (self.config['backtest']['slippage_pct'] / 100)
            net_proceeds = proceeds - commission - slippage
            
            profit = net_proceeds - sold_lot['cost']
            profit_pct = (profit / sold_lot['cost']) * 100
            
            holding_days = (date - sold_lot['date']).days
            
            self.closed_positions.append({
                'symbol': symbol,
                'entry_date': sold_lot['date'],
                'exit_date': date,
                'entry_price': sold_lot['price'],
                'exit_price': price,
                'quantity': sold_lot['quantity'],
                'cost': sold_lot['cost'],
                'proceeds': net_proceeds,
                'profit': profit,
                'profit_pct': profit_pct,
                'holding_days': holding_days,
                'exit_reason': reason
            })
            
            # Update cash
            # self.cash += net_proceeds
        
        # Record transaction
        total_proceeds = sell_qty * price
        commission = total_proceeds * (self.config['backtest']['commission_pct'] / 100)
        slippage = total_proceeds * (self.config['backtest']['slippage_pct'] / 100)
        net_proceeds = total_proceeds - commission - slippage
        self.transactions.append({
            'date': date,
            'symbol': symbol,
            'action': 'SELL',
            'price': price,
            'quantity': sell_qty,
            'proceeds': net_proceeds,
            'sell_score': sell_score,
            'buy_score': sell_score + spread,
            'spread': spread,
            'position_pct': target_pct,
            'reason': reason
        })
        self.cash += net_proceeds
        
        # Remove position if fully closed
        if not self.positions[symbol]['lots']:
            del self.positions[symbol]
        
        return True
    
    def check_stop_loss(self, symbol: str, date, current_price: float) -> bool:
        """
        Check if stop loss is hit for a position.
        
        Returns:
        --------
        bool : True if stop loss hit and position closed
        """
        if symbol not in self.positions:
            return False
        
        avg_entry = self.get_average_entry_price(symbol)
        stop_loss_price = self.calculate_stop_loss(symbol, avg_entry, date)
        
        if current_price <= stop_loss_price:
            # Close entire position
            total_qty = sum(lot['quantity'] for lot in self.positions[symbol]['lots'])
            
            # Execute sell (100% exit)
            self.execute_sell(
                symbol=symbol,
                date=date,
                price=current_price,
                sell_score=100,  # Max sell score for stop loss
                spread=-100,  # Negative spread indicates forced exit
                target_pct=100,  # Exit 100%
                reason='STOP_LOSS'
            )
            
            self.stop_loss_hits.append({
                'date': date,
                'symbol': symbol,
                'stop_loss_price': stop_loss_price,
                'exit_price': current_price,
                'avg_entry_price': avg_entry
            })
            
            return True
        
        return False
    
    def process_day(self, date):
        """Process all stocks for a single trading day."""
        portfolio_value = self.cash
        
        # Check existing positions
        for symbol in list(self.positions.keys()):
            if symbol not in self.stock_data:
                continue
            
            df = self.stock_data[symbol]
            if date not in df.index:
                continue
            
            current_price = df.loc[date, 'Close']
            
            # Update portfolio value
            portfolio_value += self.get_position_value(symbol, current_price)
            
            # Check stop loss first
            if self.check_stop_loss(symbol, date, current_price):
                continue
            
            # Calculate scores
            buy_score = calculate_buy_score(df, date, self.config)
            sell_score = calculate_sell_score(df, date, self.config)
            spread = buy_score - sell_score
            
            # Check for sell signals
            strategy_type = self.config.get('strategy_type', 'spread_adjusted')
            
            for exit_rule in self.config['exit_sizes']:
                if strategy_type == 'spread_adjusted':
                    condition = (sell_score >= exit_rule['sell_score'] and 
                               -spread >= exit_rule['spread_min'])
                else:  # pure_threshold
                    condition = sell_score >= exit_rule['sell_score']
                
                if condition:
                    self.execute_sell(
                        symbol=symbol,
                        date=date,
                        price=current_price,
                        sell_score=sell_score,
                        spread=spread,
                        target_pct=exit_rule['cumulative_pct']
                    )
                    break  # Only execute highest matching rule
        
        # Look for new buy opportunities
        for symbol, df in self.stock_data.items():
            if date not in df.index:
                continue
            
            current_price = df.loc[date, 'Close']
            
            # Calculate scores
            buy_score = calculate_buy_score(df, date, self.config)
            sell_score = calculate_sell_score(df, date, self.config)
            spread = buy_score - sell_score
            
            strategy_type = self.config.get('strategy_type', 'spread_adjusted')
            
            # Check for buy signals
            for pos_rule in self.config['position_sizes']:
                if strategy_type == 'spread_adjusted':
                    condition = (buy_score >= pos_rule['buy_score'] and 
                               spread >= pos_rule['spread_min'])
                else:  # pure_threshold
                    condition = buy_score >= pos_rule['buy_score']
                
                if condition:
                    current_pct = self.get_position_percentage(symbol)
                    if current_pct < pos_rule['cumulative_pct']:
                        self.execute_buy(
                            symbol=symbol,
                            date=date,
                            price=current_price,
                            buy_score=buy_score,
                            spread=spread,
                            target_pct=pos_rule['cumulative_pct']
                        )
                    break  # Only execute highest matching rule
        
        # Record daily portfolio value
        self.daily_portfolio.append({
            'date': date,
            'cash': self.cash,
            'portfolio_value': portfolio_value,
            'positions_count': len(self.positions)
        })
    
    def run_backtest(self) -> Dict:
        """
        Run the complete backtest.
        
        Returns:
        --------
        dict : Comprehensive results dictionary
        """
        # Get date range
        start_date = pd.to_datetime(self.config['backtest']['start_date'])
        end_date = pd.to_datetime(self.config['backtest']['end_date'])
        
        # Get all unique dates from all stocks
        all_dates = set()
        for df in self.stock_data.values():
            all_dates.update(df.index)
        
        # Filter and sort dates
        trading_days = sorted([d for d in all_dates if start_date <= d <= end_date])
        
        # Process each day
        for date in trading_days:
            self.process_day(date)
        
        # Close all remaining positions at end date
        for symbol in list(self.positions.keys()):
            if symbol in self.stock_data:
                df = self.stock_data[symbol]
                if end_date in df.index:
                    final_price = df.loc[end_date, 'Close']
                    self.execute_sell(
                        symbol=symbol,
                        date=end_date,
                        price=final_price,
                        sell_score=0,
                        spread=0,
                        target_pct=100,
                        reason='END_OF_BACKTEST'
                    )
        
        # Calculate performance metrics
        results = self.calculate_performance_metrics()
        
        return results
    
    def calculate_performance_metrics(self) -> Dict:
        """Calculate all performance metrics."""
        
        # Portfolio values
        portfolio_df = pd.DataFrame(self.daily_portfolio)
        if len(portfolio_df) == 0:
            return self.empty_results()
        
        final_value = portfolio_df.iloc[-1]['portfolio_value']
        total_return_amount = final_value - self.initial_capital
        total_return_pct = (total_return_amount / self.initial_capital) * 100
        
        # Drawdown calculation
        portfolio_df['cummax'] = portfolio_df['portfolio_value'].cummax()
        portfolio_df['drawdown'] = (portfolio_df['portfolio_value'] - portfolio_df['cummax']) / portfolio_df['cummax'] * 100
        max_drawdown_pct = portfolio_df['drawdown'].min()
        
        # Sharpe ratio (simplified - assuming daily returns)
        portfolio_df['returns'] = portfolio_df['portfolio_value'].pct_change()
        avg_return = portfolio_df['returns'].mean()
        std_return = portfolio_df['returns'].std()
        sharpe_ratio = (avg_return / std_return) * np.sqrt(252) if std_return > 0 else 0
        
        # Trade metrics
        closed_df = pd.DataFrame(self.closed_positions)
        if len(closed_df) > 0:
            winning_trades = len(closed_df[closed_df['profit'] > 0])
            losing_trades = len(closed_df[closed_df['profit'] <= 0])
            total_trades = len(closed_df)
            win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
            
            avg_win_pct = closed_df[closed_df['profit'] > 0]['profit_pct'].mean() if winning_trades > 0 else 0
            avg_loss_pct = closed_df[closed_df['profit'] <= 0]['profit_pct'].mean() if losing_trades > 0 else 0
            avg_holding_days = closed_df['holding_days'].mean()
            
            total_wins = closed_df[closed_df['profit'] > 0]['profit'].sum()
            total_losses = abs(closed_df[closed_df['profit'] <= 0]['profit'].sum())
            profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        else:
            winning_trades = losing_trades = total_trades = 0
            win_rate = avg_win_pct = avg_loss_pct = avg_holding_days = profit_factor = 0
        
        # Capital metrics
        max_capital_deployed = (self.initial_capital - portfolio_df['cash'].min())
        avg_capital_deployed = (self.initial_capital - portfolio_df['cash'].mean())
        
        # Compile results
        results = {
            'config': self.config,
            'performance': {
                'total_return_pct': round(total_return_pct, 2),
                'total_return_amount': round(total_return_amount, 2),
                'max_drawdown_pct': round(max_drawdown_pct, 2),
                'sharpe_ratio': round(sharpe_ratio, 2),
                'win_rate': round(win_rate, 2),
                'profit_factor': round(profit_factor, 2),
                'capital_metrics': {
                    'max_capital_deployed': round(max_capital_deployed, 2),
                    'avg_capital_deployed': round(avg_capital_deployed, 2)
                },
                'trade_metrics': {
                    'total_trades': total_trades,
                    'winning_trades': winning_trades,
                    'losing_trades': losing_trades,
                    'avg_win_pct': round(avg_win_pct, 2),
                    'avg_loss_pct': round(avg_loss_pct, 2),
                    'avg_holding_days': round(avg_holding_days, 2)
                }
            },
            'logs': {
                'daily_portfolio': self.daily_portfolio,
                'transactions': self.transactions,
                'positions': self.closed_positions,
                'stop_loss_hits': self.stop_loss_hits
            }
        }
        
        return results
    
    def empty_results(self) -> Dict:
        """Return empty results structure."""
        return {
            'config': self.config,
            'performance': {
                'total_return_pct': 0,
                'total_return_amount': 0,
                'max_drawdown_pct': 0,
                'sharpe_ratio': 0,
                'win_rate': 0,
                'profit_factor': 0,
                'capital_metrics': {
                    'max_capital_deployed': 0,
                    'avg_capital_deployed': 0
                },
                'trade_metrics': {
                    'total_trades': 0,
                    'winning_trades': 0,
                    'losing_trades': 0,
                    'avg_win_pct': 0,
                    'avg_loss_pct': 0,
                    'avg_holding_days': 0
                }
            },
            'logs': {
                'daily_portfolio': [],
                'transactions': [],
                'positions': [],
                'stop_loss_hits': []
            }
        }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def print_results_summary(results: Dict):
    """
    Print a formatted summary of backtest results.
    """
    print("=" * 80)
    print("BACKTEST RESULTS SUMMARY")
    print("=" * 80)
    
    perf = results['performance']
    
    print(f"\n📊 OVERALL PERFORMANCE")
    print(f"   Total Return:        {perf['total_return_pct']:>8.2f}%  (₹{perf['total_return_amount']:,.2f})")
    print(f"   Max Drawdown:        {perf['max_drawdown_pct']:>8.2f}%")
    print(f"   Sharpe Ratio:        {perf['sharpe_ratio']:>8.2f}")
    print(f"   Win Rate:            {perf['win_rate']:>8.2f}%")
    print(f"   Profit Factor:       {perf['profit_factor']:>8.2f}")
    
    trade = perf['trade_metrics']
    print(f"\n📈 TRADE STATISTICS")
    print(f"   Total Trades:        {trade['total_trades']:>8}")
    print(f"   Winning Trades:      {trade['winning_trades']:>8}")
    print(f"   Losing Trades:       {trade['losing_trades']:>8}")
    print(f"   Avg Win:             {trade['avg_win_pct']:>8.2f}%")
    print(f"   Avg Loss:            {trade['avg_loss_pct']:>8.2f}%")
    print(f"   Avg Holding Days:    {trade['avg_holding_days']:>8.2f}")
    
    capital = perf['capital_metrics']
    print(f"\n💰 CAPITAL USAGE")
    print(f"   Max Deployed:        ₹{capital['max_capital_deployed']:>12,.2f}")
    print(f"   Avg Deployed:        ₹{capital['avg_capital_deployed']:>12,.2f}")
    
    logs = results['logs']
    print(f"\n📝 ACTIVITY LOG")
    print(f"   Transactions:        {len(logs['transactions']):>8}")
    print(f"   Closed Positions:    {len(logs['positions']):>8}")
    print(f"   Stop Loss Hits:      {len(logs['stop_loss_hits']):>8}")
    
    print("\n" + "=" * 80)


def compare_strategies(results_list: List[Dict], labels: List[str]):
    """
    Compare multiple backtest results side by side.
    
    Parameters:
    -----------
    results_list : list
        List of results dictionaries
    labels : list
        List of labels for each strategy
    """
    import pandas as pd
    
    comparison_data = []
    
    for result, label in zip(results_list, labels):
        perf = result['performance']
        trade = perf['trade_metrics']
        
        comparison_data.append({
            'Strategy': label,
            'Return %': perf['total_return_pct'],
            'Max DD %': perf['max_drawdown_pct'],
            'Sharpe': perf['sharpe_ratio'],
            'Win Rate %': perf['win_rate'],
            'Profit Factor': perf['profit_factor'],
            'Total Trades': trade['total_trades'],
            'Avg Win %': trade['avg_win_pct'],
            'Avg Loss %': trade['avg_loss_pct'],
            'Hold Days': trade['avg_holding_days']
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    print("\n" + "=" * 120)
    print("STRATEGY COMPARISON")
    print("=" * 120)
    print(comparison_df.to_string(index=False))
    print("=" * 120)
    
    return comparison_df


# ============================================================================
# EXAMPLE DEFAULT CONFIG
# ============================================================================

DEFAULT_CONFIG = {
    "buy_signals": {
        "triple_confirmation": 20,
        "trend_momentum": 20,
        "oversold_reversal": 20,
        "breakout_confirmation": 20,
        "strong_trend_entry": 20
    },
    
    "sell_signals": {
        "triple_warning": 25,
        "trend_exhaustion": 25,
        "overbought_reversal": 25,
        "breakdown_confirmation": 25
    },
    
    "position_sizes": [
        {"buy_score": 40, "spread_min": 20, "cumulative_pct": 33.33},
        {"buy_score": 60, "spread_min": 30, "cumulative_pct": 66.66},
        {"buy_score": 80, "spread_min": 40, "cumulative_pct": 100.0}
    ],
    
    "exit_sizes": [
        {"sell_score": 25, "spread_min": 15, "cumulative_pct": 25},
        {"sell_score": 50, "spread_min": 25, "cumulative_pct": 50},
        {"sell_score": 75, "spread_min": 35, "cumulative_pct": 100}
    ],
    
    "stop_loss": {
        "atr_multiplier": 2.0,
        "method": "average_entry"
    },
    
    "capital": {
        "total": 1000000,
        "per_stock_max": 50000,
        "max_positions": 20,
        "reserve_pct": 10
    },
    
    "backtest": {
        "start_date": "2023-01-01",
        "end_date": "2024-12-31",
        "commission_pct": 0.1,
        "slippage_pct": 0.05
    },
    
    "strategy_type": "spread_adjusted"  # or "pure_threshold"
}
