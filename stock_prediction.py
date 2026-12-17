"""Leakage-aware next-session return experiment.
Example: python stock_prediction.py --ticker RELIANCE.NS --period 5y
Educational use only; not investment advice.
"""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

def download_prices(ticker: str, period: str) -> pd.DataFrame:
    data = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if data.empty:
        raise RuntimeError(f"No data returned for {ticker}; verify the symbol and provider availability.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = set(required) - set(data.columns)
    if missing:
        raise RuntimeError(f"Missing downloaded columns: {sorted(missing)}")
    return data[required].sort_index()

def make_features(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.copy()
    close = frame["Close"]
    frame["return_1d"] = close.pct_change()
    frame["return_5d"] = close.pct_change(5)
    frame["return_10d"] = close.pct_change(10)
    frame["range_pct"] = (frame["High"] - frame["Low"]) / close.replace(0, np.nan)
    frame["open_gap"] = (frame["Open"] - close.shift(1)) / close.shift(1)
    frame["volume_change"] = frame["Volume"].pct_change().replace([np.inf, -np.inf], np.nan)
    frame["sma_5_ratio"] = close / close.rolling(5).mean() - 1
    frame["sma_10_ratio"] = close / close.rolling(10).mean() - 1
    frame["sma_20_ratio"] = close / close.rolling(20).mean() - 1
    frame["volatility_10d"] = frame["return_1d"].rolling(10).std()
    # Row t features predict the return from close t to close t+1.
    frame["target_next_return"] = close.shift(-1) / close - 1
    return frame.replace([np.inf, -np.inf], np.nan).dropna()

def run_experiment(ticker: str, period: str, output_dir: Path) -> None:
    data = make_features(download_prices(ticker, period))
    features = ["return_1d", "return_5d", "return_10d", "range_pct", "open_gap",
                "volume_change", "sma_5_ratio", "sma_10_ratio", "sma_20_ratio", "volatility_10d"]
    if len(data) < 100:
        raise RuntimeError("Fewer than 100 clean observations; use a longer history period.")
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    X_train, y_train = train[features], train["target_next_return"]
    X_test, y_test = test[features], test["target_next_return"]
    search = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        {"n_estimators": [200, 400], "max_depth": [3, 5, None], "min_samples_leaf": [2, 5]},
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=5),
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    predicted = search.best_estimator_.predict(X_test)
    baseline = np.zeros(len(y_test))
    mae = mean_absolute_error(y_test, predicted)
    rmse = np.sqrt(mean_squared_error(y_test, predicted))
    baseline_mae = mean_absolute_error(y_test, baseline)
    direction = float(np.mean(np.sign(y_test) == np.sign(predicted)))
    r2 = r2_score(y_test, predicted)
    current_close = test["Close"].to_numpy()
    actual_close = current_close * (1 + y_test.to_numpy())
    estimated_close = current_close * (1 + predicted)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame({
        "current_close": current_close,
        "actual_next_close": actual_close,
        "estimated_next_close": estimated_close,
        "no_change_baseline_close": current_close,
        "actual_next_return": y_test.to_numpy(),
        "estimated_next_return": predicted,
    }, index=test.index)
    result.to_csv(output_dir / "predictions.csv")
    plt.figure(figsize=(12, 6))
    plt.plot(result.index, result["actual_next_close"], label="Actual next close")
    plt.plot(result.index, result["estimated_next_close"], label="Model estimate")
    plt.plot(result.index, result["no_change_baseline_close"], label="No-change baseline", alpha=0.7)
    plt.title(f"{ticker}: next-session close estimates (test period)")
    plt.xlabel("Date")
    plt.ylabel("Adjusted price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close()
    print(f"Ticker: {ticker} | observations: {len(data)} | train: {len(train)} | test: {len(test)}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Return MAE: {mae:.6f} | RMSE: {rmse:.6f} | R²: {r2:.4f}")
    print(f"No-change baseline MAE: {baseline_mae:.6f} | Directional accuracy: {direction:.2%}")
    if mae >= baseline_mae:
        print("Warning: model did not beat the no-change baseline on this test period.")
    print(f"Saved results in {output_dir.resolve()}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="RELIANCE.NS")
    parser.add_argument("--period", default="5y")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    run_experiment(args.ticker, args.period, Path(args.output_dir))

if __name__ == "__main__":
    main()
