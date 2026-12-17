# Stock Price Prediction — Leakage-Aware ML Experiment

An educational experiment estimating the next trading session's close-to-close return from historical OHLCV data. The updated pipeline uses chronological evaluation, lagged/rolling features, time-series cross-validation, and a no-change baseline.

> Disclaimer: This is an educational experiment, not financial advice or a trading recommendation. Historical patterns do not guarantee future results.

## Improvements
- Uses yfinance for historical market data instead of the legacy Quandl NSE endpoint.
- Features available at the end of session t predict the return from close t to close t+1.
- Uses a chronological 80/20 train/test split, without shuffling.
- Tunes Random Forest hyperparameters using TimeSeriesSplit on training data only.
- Reports return MAE, RMSE, R², and directional accuracy.
- Compares against a zero-return baseline.
- Exports predictions.csv and actual_vs_predicted.png.

## Run locally
    python -m venv .venv
    # Windows: .venv\Scripts\activate
    # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python stock_prediction.py --ticker RELIANCE.NS --period 5y

Use a Yahoo Finance-compatible symbol, for example RELIANCE.NS or AAPL. Symbol and history availability depend on the data provider.

## Method
1. Download adjusted OHLCV history.
2. Build returns, daily range, opening gap, volume change, moving-average ratios, and rolling volatility.
3. Set the target to the next session's close-to-close return.
4. Train on the earliest 80% and evaluate on the latest 20%.
5. Tune a Random Forest with expanding-window TimeSeriesSplit within the training period.
6. Compare held-out performance with a zero-return baseline.

## Outputs
- outputs/predictions.csv — test dates, actual next-session close, model estimate, baseline, and returns.
- outputs/actual_vs_predicted.png — chart of held-out predictions.

## Interpretation and limitations
Directional accuracy is not profitability. This experiment does not model transaction costs, slippage, taxes, liquidity, position sizing, or risk. A negative R² or failure to beat the baseline is possible and should be reported honestly. Results vary by ticker, period, and data-provider revisions.

## Original notebook
Stock price prediction (2).ipynb is retained as the original exploratory KNN notebook. It uses a random split and has an incorrect RMSE comparison in its regression section. The new script is the recommended reproducible entry point.

## Data terms
Yahoo Finance data access and use are subject to the provider's terms. Verify the applicable terms before redistribution or commercial use.
