# ML Alpha Signal Research Pipeline

End-to-end systematic equity alpha research pipeline built in Python, following the same
workflow used by systematic equity hedge funds: features → model → signal → backtest →
overfitting diagnostics → automated research write-up.

## What it does
- Pulls daily OHLCV data for a 10-stock equity universe via `yfinance`
- Engineers 11 technical features (momentum, volatility, RSI, MACD, volume z-score)
- Trains an XGBoost classifier under **purged walk-forward cross-validation** with an
  embargo period, to avoid time-series look-ahead leakage
- Converts predictions into a tradeable long/flat/short signal and backtests it net of
  transaction costs
- Computes performance metrics including the **Deflated Sharpe Ratio** (Bailey & López de
  Prado) to test whether the discovered Sharpe survives multiple-testing correction
- Explains model behavior with **SHAP**
- Auto-generates a plain-English research note via the **free Groq API** (Llama 3.1)

## Stack
Python, pandas, numpy, scikit-learn, XGBoost, SHAP, yfinance, Groq API, matplotlib, seaborn

## Run it
1. Open `ml_alpha_signal_pipeline.ipynb` in Google Colab
2. Run the install cell
3. Get a free API key at [console.groq.com/keys](https://console.groq.com/keys) and paste it
   into the config cell (or set it as a Colab secret)
4. Runtime → Run all

## Outputs
- `outputs/figures/equity_curve.png` — out-of-sample equity curve
- `outputs/figures/rolling_sharpe_drawdown.png`
- `outputs/figures/shap_summary.png` — feature attribution
- `outputs/metrics.json` — Sharpe, drawdown, hit rate, deflated Sharpe probability
- `outputs/research_note.md` — LLM-generated research summary

## Disclaimer
Educational/research project. Not investment advice. Backtest results do not guarantee
future performance.
