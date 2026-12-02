import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend for streamlit

from stock_predictor import data, features, models, evaluation, forecast, visualize, nlp, trading, report, scanner, alerts
from stock_predictor.config import Config, OUTPUT_DIR

st.set_page_config(page_title="Stock Price Predictor", page_icon="📈", layout="wide")

st.title("📈 Advanced Stock Price Predictor")
st.markdown("Machine Learning Pipeline (Linear Regression, Random Forest, LSTM) & NLP Sentiment Analysis")

# Sidebar
with st.sidebar:
    st.header("Settings")
    
    TICKERS = {
        "AAPL": "AAPL (Apple)",
        "TSLA": "TSLA (Tesla)",
        "MSFT": "MSFT (Microsoft)",
        "GOOG": "GOOG (Google)",
        "AMZN": "AMZN (Amazon)",
        "NVDA": "NVDA (Nvidia)",
        "RELIANCE.NS": "RELIANCE.NS (Reliance Industries)",
        "TCS.NS": "TCS.NS (Tata Consultancy Services)",
        "TATASTEEL.NS": "TATASTEEL.NS (Tata Steel)",
        "HDFCBANK.NS": "HDFCBANK.NS (HDFC Bank)",
        "ETERNAL.NS": "ETERNAL.NS (Eternal / Zomato)",
        "INFY.NS": "INFY.NS (Infosys)",
        "OTHER": "➕ Other"
    }
    
    selected_option = st.selectbox("Ticker Symbol", options=list(TICKERS.keys()), format_func=lambda x: TICKERS[x])
    
    if selected_option == "OTHER":
        ticker = st.text_input("Enter Other Ticker (e.g. META, BTC-USD)", value="").upper()
    else:
        ticker = selected_option
        
    forecast_days = st.slider("Forecast Days", min_value=5, max_value=60, value=30)
    include_lstm = st.checkbox("Include LSTM (Deep Learning)", value=True, help="Uncheck for faster demo predictions (LR + Random Forest only)")
    st.markdown("---")
    run_btn = st.button("Predict", type="primary")
    
    st.markdown("---")
    st.subheader("🏆 Today's Market Leaderboard")
    watchlist_tickers = [t for t in TICKERS.keys() if t != "OTHER"]
    if st.button("Scan Top Stocks"):
        with st.spinner("Scanning Market..."):
            st.session_state["leaderboard"] = scanner.get_market_leaderboard(watchlist_tickers)

    leaderboard = st.session_state.get("leaderboard")
    if leaderboard is not None and not leaderboard.empty:
        st.dataframe(
            leaderboard.style.format({
                "Last Price": "{:.2f}", 
                "% Change (Today)": "{:+.2f}%", 
                "Volume": "{:,.0f}"
            }).map(lambda x: 'color: green' if x > 0 else 'color: red', subset=['% Change (Today)']),
            use_container_width=True
        )
        if st.button("📲 Send Leaderboard to Telegram"):
            ok, status_msg = alerts.send_leaderboard_alert(leaderboard)
            if ok:
                st.success(status_msg)
            else:
                st.error(status_msg)

    st.markdown("---")
    st.subheader("🔔 Telegram Alerts")
    auto_send_signal = st.checkbox("Auto-send Signal after Predict", value=True)
    auto_send_trades = st.checkbox("Send Paper Trade Alerts", value=True)

    if st.button("📲 Send Daily Signals"):
        with st.spinner("Generating & sending daily trading signals..."):
            ok, status_msg = alerts.send_daily_signals_scan(watchlist_tickers)
            if ok:
                st.success("Daily trading signals sent to Telegram!")
            else:
                st.error(status_msg)

    if st.button("Send Test Alert"):
        ok, status_msg = alerts.send_telegram_alert_with_status(
            "🤖 <b>AI Stock Predictor</b>\nTest alert successful! Ready to send daily trading signals."
        )
        if ok:
            st.success(status_msg)
        else:
            st.error(status_msg)

if run_btn:
    if not ticker.strip():
        st.error("⚠️ Please enter a valid Ticker Symbol before running the pipeline.")
    else:
        try:
            cfg = Config(ticker=ticker, forecast_days=forecast_days, show_plot=False)

            with st.spinner(f"Fetching Data for {ticker}..."):
                raw = data.fetch_data(ticker, cfg.start, cfg.end, cfg.refresh)
                prices, clean_report = data.clean_data(raw)

            with st.spinner("Engineering Technical Features..."):
                feats = features.add_features(prices)
                dataset = features.make_supervised(feats)
                if len(dataset) < 300:
                    raise ValueError(
                        f"Only {len(dataset)} usable rows for {ticker} after 200-day warm-up. Try an older/more liquid ticker."
                    )
                test_start = prices.index[-1] - pd.Timedelta(days=365)
                train, test = features.split_by_date(dataset, test_start)
                if len(train) < 250 or len(test) < 20:
                    raise ValueError(
                        f"Not enough history for {ticker} ({len(train)} train / {len(test)} test rows)."
                    )

            spinner_msg = (
                "Training Machine Learning Models (LR, RF, LSTM)..."
                if include_lstm
                else "Training Machine Learning Models (LR, RF — Fast Mode)..."
            )
            with st.spinner(spinner_msg):
                selected_models = models.build_models()
                if not include_lstm:
                    selected_models.pop("LSTM (Neural Net)", None)
                trained, predicted_returns = {}, {}
                for name, model in selected_models.items():
                    trained[name] = models.fit(model, train)
                    predicted_returns[name] = models.predict_returns(model, test)

            with st.spinner("Evaluating & Forecasting..."):
                names = list(trained)
                backtest = evaluation.build_backtest_frame(test, predicted_returns)
                metrics = evaluation.metrics_table(backtest, names)
                equity = evaluation.strategy_equity(backtest, names)
                best_ml = metrics.loc[names, "RMSE"].idxmin()

                final_model = models.fit(models.build_models()[best_ml], dataset)
                error_std = float((backtest["Actual_Return"] - backtest[f"PredReturn_{best_ml}"]).std())
                future = forecast.forecast_future(final_model, prices, forecast_days, error_std)

                vix = data.get_vix()
                funds = data.get_fundamentals(ticker)
                hype = nlp.get_wikipedia_hype(ticker)
                news_items = nlp.get_recent_news_sentiment(ticker)
                avg_score, sentiment_label = nlp.aggregate_sentiment(news_items)
                current_price = float(prices["Close"].iloc[-1])
                recommendation = trading.get_ai_recommendation(
                    future, current_price, hype.get("trend", "STABLE"), avg_score
                )

                telegram_auto_status = None
                if auto_send_signal:
                    telegram_auto_status = alerts.send_signal_alert(
                        ticker=ticker,
                        current_price=current_price,
                        future_df=future,
                        best_model=best_ml,
                        recommendation=recommendation,
                        sentiment_score=avg_score,
                        sentiment_label=sentiment_label,
                        hype_trend=hype.get("trend", "UNKNOWN"),
                        vix=vix,
                    )

                # Cache active ticker price for accurate multi-stock portfolio valuation
                live_prices = st.session_state.setdefault("live_prices", {})
                live_prices[ticker] = current_price

                # Save results to session state so it doesn't reload on every click
                st.session_state["pipeline_results"] = {
                    "ticker": ticker,
                    "prices": prices,
                    "feats": feats,
                    "backtest": backtest,
                    "metrics": metrics,
                    "equity": equity,
                    "future": future,
                    "best_ml": best_ml,
                    "test_start": test_start,
                    "raw_data": raw,
                    "vix": vix,
                    "funds": funds,
                    "hype": hype,
                    "news_items": news_items,
                    "avg_score": avg_score,
                    "sentiment_label": sentiment_label,
                    "recommendation": recommendation,
                    "telegram_auto_status": telegram_auto_status,
                }
        except Exception as exc:
            st.error(f"⚠️ Could not run prediction for '{ticker}': {exc}")

if "pipeline_results" in st.session_state:
    res = st.session_state["pipeline_results"]
    ticker = res["ticker"]
    prices = res["prices"]
    feats = res["feats"]
    backtest = res["backtest"]
    metrics = res["metrics"]
    equity = res["equity"]
    future = res["future"]
    best_ml = res["best_ml"]
    test_start = res["test_start"]
    raw_data = res["raw_data"]
    vix = res.get("vix", 0.0)
    funds = res.get("funds", {})
    hype = res.get("hype") or nlp.get_wikipedia_hype(ticker)
    news_items = res.get("news_items")
    if news_items is None:
        news_items = nlp.get_recent_news_sentiment(ticker)
    avg_score = res.get("avg_score", 0.0)
    sentiment_label = res.get("sentiment_label", "NEUTRAL")

    # Generate interactive Plotly dashboard
    from stock_predictor import visualize_plotly
    fig = visualize_plotly.plot_interactive_dashboard(
        ticker, feats, backtest, metrics, equity, future, best_ml, test_start
    )

    # Layout Results
    st.success(f"Pipeline complete! Best performing model on test data: **{best_ml}**")

    telegram_auto_status = res.get("telegram_auto_status")
    if telegram_auto_status is not None:
        tg_ok, tg_msg = telegram_auto_status
        if tg_ok:
            st.info(f"📲 Telegram Signal Sent for **{ticker}**!")
        else:
            st.warning(f"📲 Telegram auto-alert skipped/failed: {tg_msg}")

    safe_hype_pdf = hype.get("trend", "UNKNOWN").encode("latin-1", "ignore").decode("latin-1").strip() or "UNKNOWN"

    # PDF Report Download
    pdf_bytes = report.generate_pdf_report(
        ticker=ticker,
        current_price=prices["Close"].iloc[-1],
        future_price=future["Predicted_Close"].iloc[-1],
        best_ml=best_ml,
        hype_trend=safe_hype_pdf,
        sentiment_score=avg_score,
        vix=vix,
        funds=funds,
        forecast_days=len(future),
    )
    
    st.download_button(
        label="📄 Download AI Report (PDF)",
        data=pdf_bytes,
        file_name=f"{ticker}_AI_Report.pdf",
        mime="application/pdf",
        type="primary"
    )
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Price Forecast & Backtest Dashboard")
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.subheader("🏢 Company Fundamentals & VIX")
        if funds:
            pe_val = funds.get("PE", "N/A")
            eps_val = funds.get("EPS", "N/A")
            pe_str = f"{pe_val:.2f}" if isinstance(pe_val, (int, float)) else str(pe_val)
            eps_str = f"{eps_val:.2f}" if isinstance(eps_val, (int, float)) else str(eps_val)
            c1, c2 = st.columns(2)
            c1.metric("P/E Ratio", pe_str)
            c2.metric("EPS", eps_str)
            st.caption(f"Industry: {funds.get('Industry', 'N/A')}")
            
        vix_color = "red" if vix > 20 else "green" # High VIX = Fear
        vix_status = "Fear (High Volatility)" if vix > 20 else "Greed (Stable Market)"
        st.markdown(f"**Market VIX Index (Fear/Greed):** :{vix_color}[{vix:.2f}] - {vix_status}")
        
        st.write("---")
        st.subheader("📰 Real-time NLP Sentiment & Hype")
        
        if hype["views"] > 0:
            st.markdown(f"**Wikipedia Search Hype (Last 7 Days)**: {hype['views']:,} views")
            if "RISING" in hype["trend"]:
                st.success(f"Trend: {hype['trend']} (+{hype['change']:.1f}%)")
            elif "FALLING" in hype["trend"]:
                st.error(f"Trend: {hype['trend']} ({hype['change']:.1f}%)")
            else:
                st.info(f"Trend: {hype['trend']} ({hype['change']:.1f}%)")
                
        st.write("---")
        
        if news_items:
            st.metric("Market Mood", sentiment_label, f"{avg_score:+.2f} VADER Score")
            for item in news_items[:7]:
                # Escape '$' so Streamlit Markdown does not render prices as LaTeX math
                safe_headline = item.headline.replace("$", "\\$")
                color = "green" if item.sentiment_label == "POSITIVE" else "red" if item.sentiment_label == "NEGATIVE" else "gray"
                st.markdown(f"- **:{color}[{item.sentiment_label} ({item.sentiment_score:+.2f})]** [{item.timestamp.strftime('%m-%d %H:%M')}] {safe_headline}")
        else:
            st.info("No recent news found.")
            
        st.subheader("📉 Test Year Performance")
        st.dataframe(metrics.style.format("{:.3f}"), use_container_width=True)
        
    st.write("---")
    
    # PHASE 3: Virtual Trading Bot
    st.header("🤖 AI Virtual Trading Bot (Paper Trading)")
    
    current_price = float(prices["Close"].iloc[-1])
    recommendation = res.get("recommendation") or trading.get_ai_recommendation(
        future, current_price, hype.get("trend", "STABLE"), avg_score
    )
    
    col_bot1, col_bot2 = st.columns([1, 2])
    
    with col_bot1:
        st.subheader("💡 AI Suggestion")
        if "BUY" in recommendation:
            st.success(f"**{recommendation}**")
        elif "SELL" in recommendation:
            st.error(f"**{recommendation}**")
        else:
            st.warning(f"**{recommendation}**")

        if st.button("📲 Send Signal to Telegram", use_container_width=True):
            ok, status_msg = alerts.send_signal_alert(
                ticker=ticker,
                current_price=current_price,
                future_df=future,
                best_model=best_ml,
                recommendation=recommendation,
                sentiment_score=avg_score,
                sentiment_label=sentiment_label,
                hype_trend=hype.get("trend", "UNKNOWN"),
                vix=vix,
            )
            if ok:
                st.success(status_msg)
            else:
                st.error(status_msg)
            
        st.metric(label=f"Current Price of {ticker}", value=f"{current_price:,.2f}")
        
        trade_qty = st.number_input("Shares to Trade", min_value=1, value=10)
        
        c1, c2 = st.columns(2)
        if c1.button("🟢 BUY", use_container_width=True):
            success, msg = trading.execute_trade(ticker, "BUY", trade_qty, current_price)
            if success:
                st.success(msg)
                if auto_send_trades:
                    pf_after = trading.get_portfolio()
                    ok_tg, msg_tg = alerts.send_trade_alert(ticker, "BUY", trade_qty, current_price, pf_after["balance"])
                    if not ok_tg:
                        st.warning(f"Telegram trade alert failed: {msg_tg}")
            else:
                st.error(msg)
                
        if c2.button("🔴 SELL", use_container_width=True):
            success, msg = trading.execute_trade(ticker, "SELL", trade_qty, current_price)
            if success:
                st.success(msg)
                if auto_send_trades:
                    pf_after = trading.get_portfolio()
                    ok_tg, msg_tg = alerts.send_trade_alert(ticker, "SELL", trade_qty, current_price, pf_after["balance"])
                    if not ok_tg:
                        st.warning(f"Telegram trade alert failed: {msg_tg}")
            else:
                st.error(msg)
                
    with col_bot2:
        st.subheader("💼 Your Portfolio")
        pf = trading.get_portfolio()
        b1, b2 = st.columns([2, 1])
        b1.metric("Available Balance", f"{pf['balance']:,.2f}")
        if b2.button("🔄 Reset Portfolio", use_container_width=True):
            trading.reset_portfolio()
            st.rerun()
        
        if pf["positions"]:
            pos_df = pd.DataFrame.from_dict(pf["positions"], orient="index")
            live_prices = st.session_state.setdefault("live_prices", {})
            live_prices[ticker] = current_price
            resolved_prices = []
            for sym, row_pos in pos_df.iterrows():
                if sym not in live_prices:
                    fetched = data.get_latest_price(sym)
                    if fetched is not None:
                        live_prices[sym] = fetched
                resolved_prices.append(live_prices.get(sym, float(row_pos["avg_price"])))
            pos_df["Current Price"] = resolved_prices
            pos_df["Profit/Loss"] = (pos_df["Current Price"] - pos_df["avg_price"]) * pos_df["shares"]
            st.dataframe(pos_df.style.format("{:.2f}").map(lambda x: 'color: green' if x > 0 else 'color: red', subset=['Profit/Loss']), use_container_width=True)
        else:
            st.info("No active positions. Buy some shares!")

        if future is not None and not future.empty:
            with st.expander("⏩ Fast-Forward Simulator (Viva Demo: Test Future Custom Days)", expanded=True):
                held = pf["positions"].get(ticker)
                sim_shares = float(held["shares"]) if held else float(trade_qty)
                sim_entry = float(held["avg_price"]) if held else float(current_price)
                status_label = f"Using held position: **{sim_shares:g} shares** of **{ticker}** @ {sim_entry:,.2f}" if held else f"Previewing hypothetical trade: **{sim_shares:g} shares** of **{ticker}** @ {sim_entry:,.2f} (click BUY to hold)"
                st.caption(status_label)

                max_sim_days = len(future)
                sim_days = st.slider(
                    "Fast-Forward Days Ahead",
                    min_value=1,
                    max_value=max_sim_days,
                    value=min(15, max_sim_days),
                    key="sim_days_slider",
                )
                scenario = st.radio(
                    "Forecast Scenario",
                    ["Expected (AI Forecast)", "Bullish (Upper 95%)", "Bearish (Lower 95%)"],
                    horizontal=True,
                    key="sim_scenario_radio",
                )
                sim = trading.simulate_forward_position(sim_shares, sim_entry, future, sim_days, scenario)

                s1, s2, s3 = st.columns(3)
                s1.metric(
                    f"Price on +{sim['days_ahead']}d ({sim['target_date']})",
                    f"{sim['projected_price']:,.2f}",
                    f"{((sim['projected_price'] - sim_entry) / sim_entry) * 100:+.2f}%" if sim_entry else "0.00%",
                )
                s2.metric("Projected Position Value", f"{sim['position_value']:,.2f}")
                s3.metric("Projected Profit / Loss", f"{sim['pnl']:+,.2f}", f"{sim['pnl_pct']:+.2f}%")

                if held:
                    if st.button(f"⚡ Close {ticker} at Simulated +{sim['days_ahead']}d Price", use_container_width=True):
                        ok_sim, msg_sim = trading.execute_trade(
                            ticker,
                            "SELL",
                            sim_shares,
                            sim["projected_price"],
                            note=f"Simulated +{sim['days_ahead']}d ({scenario})",
                        )
                        if ok_sim:
                            st.success(f"{msg_sim} (Simulated +{sim['days_ahead']}d)")
                            st.rerun()
                        else:
                            st.error(msg_sim)
            
        if pf["history"]:
            with st.expander("Show Trade History"):
                st.dataframe(pf["history"][::-1]) # Show newest first
