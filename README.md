# 🪙 Indian Gold Price Predictor

**Does knowing the Indian festival calendar help predict tomorrow's gold price?**

Indians buy far more gold around **Dhanteras**, **Akshaya Tritiya** and the **wedding season**. This project tests whether adding that calendar to a model improves next-day forecasts of the Indian gold price (MCX, ₹ per 10 g, 24K). It compares 7 machine-learning and deep-learning models, each trained **with and without** festival and wedding-season features, and presents the results in an interactive Streamlit app.

![Improvement over the naive baseline](fig_improvement.png)

---

## Key findings

- **Tomorrow's price is very hard to beat.** The naive guess "tomorrow = today" has an RMSE of about ₹389 per 10 g. The best models improve on it by only a few rupees.
- **Festival timing made no consistent difference.** The calendar features helped some models and hurt others, always by tiny amounts. Festivals drive how much gold people *buy*, but the price is set by global markets.
- **India plays catch-up.** When international gold moves more than Indian gold on a given day, Indian prices tend to close part of that gap the next day.
- **Deep learning didn't beat simple models.** With about 2,000 training days and mostly random daily moves, LSTM and GRU performed about the same as Linear Regression.

## Results (test period 2022–2023)

| Model | RMSE (₹) | MAE (₹) | R² |
|---|---|---|---|
| Naive baseline (tomorrow = today) | 389.38 | 282.81 | 0.9905 |
| Linear Regression (without seasonal) | 387.18 | **279.35** | 0.9906 |
| Linear Regression (with seasonal) | 388.43 | 280.76 | 0.9905 |
| Polynomial Regression (without seasonal) | 388.62 | 282.15 | 0.9905 |
| **Polynomial Regression (with seasonal)** | **386.71** | 281.93 | 0.9906 |
| Decision Tree (without seasonal) | 388.64 | 281.89 | 0.9905 |
| Decision Tree (with seasonal) | 389.65 | 282.38 | 0.9905 |
| KNN (without seasonal) | 406.25 | 296.99 | 0.9897 |
| KNN (with seasonal) | 403.34 | 294.89 | 0.9898 |
| SVR (without seasonal) | 393.69 | 287.31 | 0.9903 |
| SVR (with seasonal) | 393.41 | 285.96 | 0.9903 |
| LSTM (without seasonal) | 389.83 | 283.37 | 0.9905 |
| LSTM (with seasonal) | 391.01 | 284.47 | 0.9904 |
| GRU (without seasonal) | 386.91 | 283.08 | 0.9906 |
| GRU (with seasonal) | 387.74 | 284.07 | 0.9906 |

## How it works

1. **Collect the data.** Daily Indian gold prices (2014–2023), combined with international gold (USD/oz), the USD/INR exchange rate, crude oil and the US Dollar Index, from three Kaggle datasets.
2. **Engineer features.** Daily % changes of every series, plus calendar features: days to the next festival, whether the day falls in a festival week, and whether it's wedding season (Nov–Feb, Apr–Jun).
3. **Predict the next day's % change.** The target is tomorrow's percentage change in the Indian gold price, which is then converted back to a price.
4. **Run a fair test.** Train on 2014–2021 and test on 2022–2023 (a time-based split, no shuffling). Each model is trained twice, without and with the seasonal features, and compared against the naive baseline.

**Models:** Linear Regression · Polynomial Regression · Decision Tree · K-Nearest Neighbours · Support Vector Regression · LSTM · GRU

## The Streamlit app

`app.py` is an interactive dashboard with four tabs:

- **Overview:** the question, the data, how it works and the main findings.
- **Forecast:** pick any day in the test period and a model, and see the forecast with and without festival features next to what actually happened. Includes a **"What if…?"** panel to try scenarios such as a world gold rally, a sliding rupee or a global panic.
- **Model comparison:** how much each model beats (or misses) the naive baseline.
- **Explore predictions:** predicted vs actual prices over any date range, with festivals marked.

## Run it locally

```bash
git clone https://github.com/<your-username>/Gold_Price_Predict.git
cd Gold_Price_Predict
pip install -r requirements.txt
streamlit run app.py
```

The app reads the pre-computed `results_all.csv`, `predictions.csv` and `model_data.csv`, so it runs without retraining anything. To reproduce the full pipeline (data merging, feature engineering, training all models, figures), open and run `gold_project.ipynb` top to bottom.

## Project structure

```
Gold_Price_Predict/
├── app.py                                    # Streamlit dashboard
├── gold_project.ipynb                        # Full pipeline: data → features → models → results
├── requirements.txt
├── .streamlit/config.toml                    # Dark gold theme for the app
│
├── Daily Gold Price 2015-2025 Time Series.csv # Raw: Indian gold prices
├── gold_feature.csv                          # Raw: international gold, crude oil, USD index
├── USD_INR_Exchange.csv                      # Raw: USD/INR exchange rate
│
├── combined_data.csv                         # Merged daily data
├── data_with_features.csv                    # + engineered features
├── model_data.csv                            # Final modelling table (features + target)
├── predictions.csv                           # Every model's test-set predictions
├── results_classical.csv                     # Metrics for the classical ML models
├── results_all.csv                           # Metrics for all models incl. LSTM/GRU
│
├── fig_improvement.png                       # RMSE improvement over the baseline
├── fig_pred_full.png                         # Predictions vs actual, full test period
└── fig_pred_zoom.png                         # Predictions vs actual, zoomed in
```

## Data sources (Kaggle)

- [Daily Gold Price (2015–2025) Time Series](https://www.kaggle.com/datasets/nisargchodavadiya/daily-gold-price-20152021-time-series) by Nisarg Chodvadiya
- [Golden Feature (2005–2024)](https://www.kaggle.com/datasets/lixiangwakeheart/yqyqyq) by lixiangwakeheart
- [INR Exchange Rate Data](https://www.kaggle.com/datasets/febinphilips/inr-exchange-rate-data) by Febin Philips

Festival dates were compiled from public Indian festival calendars.

## Tech stack

Python · pandas · NumPy · scikit-learn · Keras (LSTM, GRU) · Matplotlib · Plotly · Streamlit

---

*Built as a Machine Learning mini-project.*
