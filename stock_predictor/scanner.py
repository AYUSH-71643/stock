import yfinance as yf
import pandas as pd

def get_market_leaderboard(tickers: list[str]) -> pd.DataFrame:
    """Scan a list of tickers and return today's leaderboard."""
    data = []
    for ticker in tickers:
        try:
            t = yf.Ticker(ticker)
            hist = t.history(period="5d")
            if hist is not None and not hist.empty and "Close" in hist:
                valid = hist.dropna(subset=["Close"])
                if len(valid) >= 2:
                    prev_close = float(valid['Close'].iloc[-2])
                    curr_close = float(valid['Close'].iloc[-1])
                    pct_change = ((curr_close - prev_close) / prev_close) * 100 if prev_close else 0.0
                    data.append({
                        "Ticker": ticker,
                        "Last Price": curr_close,
                        "% Change (Today)": pct_change,
                        "Volume": float(valid['Volume'].iloc[-1]) if "Volume" in valid else 0.0
                    })
        except Exception:
            pass
            
    if not data:
        return pd.DataFrame()
        
    df = pd.DataFrame(data)
    df = df.sort_values(by="% Change (Today)", ascending=False).reset_index(drop=True)
    return df
