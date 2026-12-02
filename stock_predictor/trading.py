import json
from pathlib import Path

from .config import now_ist

PORTFOLIO_FILE = Path("data/portfolio.json")

def _load_portfolio() -> dict:
    if not PORTFOLIO_FILE.exists():
        PORTFOLIO_FILE.parent.mkdir(exist_ok=True)
        default_portfolio = {
            "balance": 100000.0,  # $100k or ₹100k starting virtual money
            "positions": {},      # {"AAPL": {"shares": 10, "avg_price": 150.0}}
            "history": []         # List of trades
        }
        _save_portfolio(default_portfolio)
        return default_portfolio
    
    try:
        with open(PORTFOLIO_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {"balance": 100000.0, "positions": {}, "history": []}

def _save_portfolio(data: dict):
    with open(PORTFOLIO_FILE, "w") as f:
        json.dump(data, f, indent=4)

def get_portfolio() -> dict:
    return _load_portfolio()


def reset_portfolio(starting_balance: float = 100000.0) -> dict:
    """Reset the virtual portfolio back to clean starting cash."""
    PORTFOLIO_FILE.parent.mkdir(exist_ok=True)
    fresh = {
        "balance": float(starting_balance),
        "positions": {},
        "history": [],
    }
    _save_portfolio(fresh)
    return fresh


def execute_trade(
    ticker: str, action: str, shares: float, price: float, note: str = ""
) -> tuple[bool, str]:
    """Execute a virtual paper trade."""
    pf = _load_portfolio()
    cost = shares * price
    
    if action == "BUY":
        if pf["balance"] < cost:
            return False, f"Insufficient balance! Need {cost:.2f}, but have {pf['balance']:.2f}"
            
        pf["balance"] -= cost
        
        # Update positions
        if ticker not in pf["positions"]:
            pf["positions"][ticker] = {"shares": shares, "avg_price": price}
        else:
            old_shares = pf["positions"][ticker]["shares"]
            old_price = pf["positions"][ticker]["avg_price"]
            new_shares = old_shares + shares
            # Weighted average price
            new_avg_price = ((old_shares * old_price) + (shares * price)) / new_shares
            pf["positions"][ticker]["shares"] = new_shares
            pf["positions"][ticker]["avg_price"] = new_avg_price
            
    elif action == "SELL":
        if ticker not in pf["positions"] or pf["positions"][ticker]["shares"] < shares:
            return False, "Not enough shares to sell!"
            
        pf["balance"] += cost
        pf["positions"][ticker]["shares"] -= shares
        
        if pf["positions"][ticker]["shares"] <= 0:
            del pf["positions"][ticker]
            
    else:
        return False, "Invalid action."
        
    # Log history
    entry = {
        "timestamp": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
        "ticker": ticker,
        "action": action,
        "shares": shares,
        "price": price,
        "total_value": cost
    }
    if note:
        entry["note"] = note
    pf["history"].append(entry)
    
    _save_portfolio(pf)
    return True, f"Successfully {action} {shares} shares of {ticker} at {price:.2f}"


def simulate_forward_position(
    shares: float,
    avg_price: float,
    future_df,
    days_ahead: int,
    scenario: str = "Expected (AI Forecast)",
) -> dict:
    """Fast-forward a held position N business days ahead using the forecast curve."""
    if future_df is None or future_df.empty or days_ahead < 1:
        cost = shares * avg_price
        return {
            "days_ahead": 0,
            "target_date": "Today",
            "projected_price": avg_price,
            "position_value": cost,
            "cost_basis": cost,
            "pnl": 0.0,
            "pnl_pct": 0.0,
        }

    idx = min(int(days_ahead), len(future_df)) - 1
    if "Bullish" in scenario and "Upper_95" in future_df:
        col = "Upper_95"
    elif "Bearish" in scenario and "Lower_95" in future_df:
        col = "Lower_95"
    else:
        col = "Predicted_Close"

    projected_price = float(future_df[col].iloc[idx])
    target_idx = future_df.index[idx]
    target_date = (
        target_idx.strftime("%Y-%m-%d")
        if hasattr(target_idx, "strftime")
        else str(target_idx)
    )
    cost_basis = shares * avg_price
    position_value = shares * projected_price
    pnl = position_value - cost_basis
    pnl_pct = (pnl / cost_basis) * 100 if cost_basis else 0.0

    return {
        "days_ahead": idx + 1,
        "target_date": target_date,
        "projected_price": projected_price,
        "position_value": position_value,
        "cost_basis": cost_basis,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
    }

def get_ai_recommendation(forecast_df, current_price, hype_trend="STABLE", news_score=0.0) -> str:
    """Analyze forecast and sentiment to recommend BUY, SELL, or HOLD."""
    if forecast_df.empty:
        return "HOLD"
        
    future_price = forecast_df["Predicted_Close"].iloc[-1]
    percent_change = ((future_price - current_price) / current_price) * 100
    
    # Base recommendation from ML models (Technicals & Price)
    if percent_change > 3.0:
        base_rec = "BUY"
    elif percent_change < -3.0:
        base_rec = "SELL"
    else:
        base_rec = "HOLD"
        
    # Phase 2 Blend: Adjust based on Public Hype & News Sentiment
    # If ML says BUY, but Hype is Falling AND Sentiment is Negative -> Downgrade to HOLD
    if base_rec == "BUY":
        if "FALLING" in hype_trend and news_score < 0:
            return "HOLD (ML says UP, but Hype & News are crashing!)"
        return f"BUY (ML expects {percent_change:+.1f}%)"
        
    # If ML says SELL, but Hype is Rising AND Sentiment is Positive -> Upgrade to HOLD
    elif base_rec == "SELL":
        if "RISING" in hype_trend and news_score > 0:
            return "HOLD (ML says DOWN, but Hype & News are very strong!)"
        return f"SELL (ML expects {percent_change:+.1f}%)"
        
    else:
        # If ML is unsure, let Sentiment decide slightly
        if "RISING" in hype_trend and news_score > 0.5:
            return "BUY (ML is neutral, but strong Hype & News!)"
        elif "FALLING" in hype_trend and news_score < -0.5:
            return "SELL (ML is neutral, but Hype & News are crashing!)"
            
        return f"HOLD (Market is flat, expects {percent_change:+.1f}%)"
