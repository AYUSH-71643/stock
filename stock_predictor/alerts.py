"""Telegram alert helpers and trading-signal message builders."""

from __future__ import annotations

import html
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd
import requests


def _now_ist_str() -> str:
    """Return current timestamp formatted in IST (UTC+05:30) regardless of server timezone."""
    try:
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
    except Exception:
        now = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    return now.strftime("%Y-%m-%d %H:%M IST")


def _get_telegram_credentials() -> tuple[str | None, str | None]:
    """Read TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from Streamlit secrets or env vars."""
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not bot_token or not chat_id:
        try:
            import streamlit as st

            bot_token = bot_token or st.secrets.get("TELEGRAM_BOT_TOKEN")
            chat_id = chat_id or st.secrets.get("TELEGRAM_CHAT_ID")
        except Exception:
            pass

    if not bot_token or not chat_id:
        # Fallback for CLI runs when a local .streamlit/secrets.toml exists
        secrets_path = Path(".streamlit/secrets.toml")
        if secrets_path.exists():
            try:
                import tomllib

                with open(secrets_path, "rb") as f:
                    secrets = tomllib.load(f)
                bot_token = bot_token or secrets.get("TELEGRAM_BOT_TOKEN")
                chat_id = chat_id or secrets.get("TELEGRAM_CHAT_ID")
            except Exception:
                pass

    return (
        str(bot_token).strip() if bot_token else None,
        str(chat_id).strip() if chat_id else None,
    )


def send_telegram_alert_with_status(
    message: str, parse_mode: str | None = "HTML"
) -> tuple[bool, str]:
    """Send a Telegram message and return ``(success, detail_message)``."""
    bot_token, chat_id = _get_telegram_credentials()

    if not bot_token or not chat_id:
        return (
            False,
            "Missing Bot Token or Chat ID! Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to secrets.toml or environment variables.",
        )

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload: dict[str, object] = {
        "chat_id": chat_id,
        "text": message,
        "disable_web_page_preview": True,
    }
    if parse_mode:
        payload["parse_mode"] = parse_mode

    try:
        res = requests.post(url, json=payload, timeout=15)
        if res.status_code == 200:
            return True, "Alert sent to Telegram!"

        # If HTML/Markdown entity parsing failed, retry once as plain text
        if parse_mode and res.status_code == 400:
            plain_payload = {
                "chat_id": chat_id,
                "text": message,
                "disable_web_page_preview": True,
            }
            retry = requests.post(url, json=plain_payload, timeout=15)
            if retry.status_code == 200:
                return True, "Alert sent to Telegram!"

        try:
            detail = res.json().get("description", res.text)
        except Exception:
            detail = res.text or f"HTTP {res.status_code}"
        return False, f"Telegram API error ({res.status_code}): {detail}"
    except requests.RequestException as exc:
        return False, f"Network error sending Telegram alert: {exc}"


def send_telegram_alert(message: str, parse_mode: str | None = "HTML") -> bool:
    """Send an alert to a Telegram chat using bot token from secrets or env."""
    ok, _ = send_telegram_alert_with_status(message, parse_mode=parse_mode)
    return ok


def format_signal_message(
    ticker: str,
    current_price: float,
    future_df: pd.DataFrame,
    best_model: str,
    recommendation: str,
    sentiment_score: float = 0.0,
    sentiment_label: str = "NEUTRAL",
    hype_trend: str = "UNKNOWN",
    vix: float = 0.0,
) -> str:
    """Format an HTML-safe Telegram trading signal message for a predicted stock."""
    safe_ticker = html.escape(ticker)
    safe_model = html.escape(best_model)
    safe_rec = html.escape(recommendation)
    safe_sentiment = html.escape(sentiment_label)
    safe_hype = html.escape(hype_trend)

    if future_df is not None and not future_df.empty:
        target_price = float(future_df["Predicted_Close"].iloc[-1])
        horizon_days = len(future_df)
        target_date = future_df.index[-1]
        date_str = (
            target_date.strftime("%Y-%m-%d")
            if hasattr(target_date, "strftime")
            else str(target_date)
        )
        pct_change = ((target_price - current_price) / current_price) * 100 if current_price else 0.0
        lower_95 = float(future_df["Lower_95"].iloc[-1]) if "Lower_95" in future_df else target_price
        upper_95 = float(future_df["Upper_95"].iloc[-1]) if "Upper_95" in future_df else target_price
    else:
        target_price = current_price
        horizon_days = 0
        date_str = "N/A"
        pct_change = 0.0
        lower_95 = current_price
        upper_95 = current_price

    rec_upper = recommendation.upper()
    if "BUY" in rec_upper:
        signal_badge = "🟢 BUY SIGNAL"
    elif "SELL" in rec_upper:
        signal_badge = "🔴 SELL SIGNAL"
    else:
        signal_badge = "🟡 HOLD SIGNAL"

    vix_status = "Fear (High Volatility)" if vix > 20 else "Greed (Stable)"
    timestamp = _now_ist_str()

    lines = [
        f"🤖 <b>AI Stock Predictor — {safe_ticker}</b>",
        f"<b>{signal_badge}</b>",
        "",
        f"💰 <b>Current Price:</b> {current_price:,.2f}",
        f"🎯 <b>Predicted ({horizon_days}d / {html.escape(date_str)}):</b> {target_price:,.2f} ({pct_change:+.2f}%)",
        f"📏 <b>95% Band:</b> {lower_95:,.2f} – {upper_95:,.2f}",
        f"🧠 <b>Best Model:</b> {safe_model}",
        f"💡 <b>AI Recommendation:</b> {safe_rec}",
        "",
        f"📰 <b>News Sentiment:</b> {safe_sentiment} ({sentiment_score:+.2f})",
        f"📈 <b>Retail Hype:</b> {safe_hype}",
        f"⚡ <b>VIX:</b> {vix:.2f} ({vix_status})",
        "",
        f"🕒 <i>{timestamp} | Educational only, not financial advice</i>",
    ]
    return "\n".join(lines)


def send_signal_alert(
    ticker: str,
    current_price: float,
    future_df: pd.DataFrame,
    best_model: str,
    recommendation: str,
    sentiment_score: float = 0.0,
    sentiment_label: str = "NEUTRAL",
    hype_trend: str = "UNKNOWN",
    vix: float = 0.0,
) -> tuple[bool, str]:
    """Format and send an AI stock trading signal to Telegram."""
    msg = format_signal_message(
        ticker=ticker,
        current_price=current_price,
        future_df=future_df,
        best_model=best_model,
        recommendation=recommendation,
        sentiment_score=sentiment_score,
        sentiment_label=sentiment_label,
        hype_trend=hype_trend,
        vix=vix,
    )
    return send_telegram_alert_with_status(msg, parse_mode="HTML")


def format_leaderboard_message(leaderboard_df: pd.DataFrame, title: str = "Daily Market Leaderboard") -> str:
    """Format market leaderboard scan results into an HTML Telegram message."""
    safe_title = html.escape(title)
    timestamp = _now_ist_str()
    if leaderboard_df is None or leaderboard_df.empty:
        return f"🏆 <b>{safe_title}</b>\nNo market data available right now."

    lines = [f"🏆 <b>{safe_title}</b>", f"🕒 <i>{timestamp}</i>", ""]
    for idx, row in leaderboard_df.iterrows():
        ticker = html.escape(str(row["Ticker"]))
        price = float(row["Last Price"])
        pct = float(row["% Change (Today)"])
        icon = "🟢" if pct > 0 else "🔴" if pct < 0 else "⚪"
        lines.append(f"{idx + 1}. {icon} <b>{ticker}</b>: {price:,.2f} ({pct:+.2f}%)")

    return "\n".join(lines)


def send_leaderboard_alert(leaderboard_df: pd.DataFrame, title: str = "Daily Market Leaderboard") -> tuple[bool, str]:
    """Send market leaderboard summary to Telegram."""
    msg = format_leaderboard_message(leaderboard_df, title=title)
    return send_telegram_alert_with_status(msg, parse_mode="HTML")


def format_trade_message(
    ticker: str, action: str, shares: float, price: float, balance: float
) -> str:
    """Format a virtual paper-trade execution alert."""
    safe_ticker = html.escape(ticker)
    safe_action = html.escape(action.upper())
    icon = "🟢" if safe_action == "BUY" else "🔴"
    total = shares * price
    timestamp = _now_ist_str()
    return "\n".join(
        [
            f"{icon} <b>Paper Trade Executed: {safe_action} {safe_ticker}</b>",
            f"📦 <b>Shares:</b> {shares:g}",
            f"💵 <b>Price:</b> {price:,.2f}",
            f"🧾 <b>Total Value:</b> {total:,.2f}",
            f"💼 <b>Remaining Cash:</b> {balance:,.2f}",
            f"🕒 <i>{timestamp}</i>",
        ]
    )


def send_trade_alert(
    ticker: str, action: str, shares: float, price: float, balance: float
) -> tuple[bool, str]:
    """Send a paper-trade execution notification to Telegram."""
    msg = format_trade_message(ticker, action, shares, price, balance)
    return send_telegram_alert_with_status(msg, parse_mode="HTML")


def send_daily_signals_scan(tickers: Iterable[str]) -> tuple[bool, str]:
    """Scan tickers for daily technical + momentum signals and send digest to Telegram."""
    import yfinance as yf
    from .features import compute_rsi

    rows = []
    for raw_ticker in tickers:
        ticker = str(raw_ticker).strip().upper()
        if not ticker or ticker == "OTHER":
            continue
        try:
            hist = yf.Ticker(ticker).history(period="6mo")
            if hist is None or hist.empty or "Close" not in hist:
                continue
            close = hist["Close"].dropna()
            if len(close) < 20:
                continue
            last_price = float(close.iloc[-1])
            prev_price = float(close.iloc[-2])
            if math.isnan(last_price) or math.isnan(prev_price) or prev_price == 0:
                continue
            day_pct = ((last_price - prev_price) / prev_price) * 100
            sma20 = float(close.rolling(20).mean().iloc[-1])
            sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else sma20
            rsi_val = float(compute_rsi(close, 14).dropna().iloc[-1])
            if math.isnan(rsi_val):
                rsi_val = 50.0

            if rsi_val < 35 and last_price > sma20:
                signal = "🟢 BUY (Oversold bounce)"
            elif last_price > sma20 and sma20 > sma50 and rsi_val < 70:
                signal = "🟢 BUY (Uptrend)"
            elif rsi_val > 72 or (last_price < sma20 and sma20 < sma50):
                signal = "🔴 SELL (Weak / Overbought)"
            else:
                signal = "🟡 HOLD"

            rows.append(
                {
                    "ticker": ticker,
                    "price": last_price,
                    "day_pct": day_pct,
                    "rsi": rsi_val,
                    "signal": signal,
                }
            )
        except Exception:
            continue

    if not rows:
        return False, "Could not fetch market data to generate daily signals."

    rows.sort(key=lambda r: r["day_pct"], reverse=True)
    timestamp = _now_ist_str()
    lines = [
        "📊 <b>AI Stock Predictor — Daily Trading Signals</b>",
        f"🕒 <i>{timestamp}</i>",
        "",
    ]
    for r in rows:
        lines.append(
            f"{html.escape(r['signal'])} | <b>{html.escape(r['ticker'])}</b> "
            f"@ {r['price']:,.2f} ({r['day_pct']:+.2f}%, RSI {r['rsi']:.0f})"
        )
    lines.append("")
    lines.append("<i>Tip: Run Predict on any ticker for full ML + Sentiment forecast.</i>")

    return send_telegram_alert_with_status("\n".join(lines), parse_mode="HTML")
