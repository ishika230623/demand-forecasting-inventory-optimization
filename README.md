# Demand Forecasting and Inventory Optimization for Retail

This project predicts daily retail sales using machine learning, then uses the forecasts to decide
when to reorder stock and how much to order.
the decisions are tested in 90-day cost simulation.

Final year B.Tech (AIML) project.

## Dataset
Kaggle "Store item deand forecasting challenge":10 stores,50 items,5 years of daily sales(2013 to 2017)

the data file(train.csv) is not included here.Download it from kaggle and place it in the dataset folder

## Approch

1.Baselines : naive,28-day moving average,seasonal naive
(simple rule based forecasts that ml model should beats)

2.ML models:LightGBM and XGBoost,using calender features,lags of 91,182 and 364 days,and a rolling average.lags are at leads 91 days because the forecast horizon is 90 days,which avoids data leakage

3.Inventory policy for each store-item: safety stock, reorder point and order quantity(EOQ)

4.Cost simulation:replayed 90 days of real sales with and without safety stock.

5.Streamlit dashboard to explore the results.

## Results(same 90-day,time-based test set)
## Results (same 90-day, time-based test set)
| Model | RMSE | WAPE |
|---|---|---|
| Naive | 17.65 | 24.29% |
| Moving avg 28d | 15.41 | 21.51% |
| Seasonal naive | 15.58 | 21.35% |
| LightGBM | 7.71 | 10.86% |
| XGBoost | 7.73 | 10.89% |

keeping safety stock cut lost sales by about 78% (5,910 vs 26,635 units)
in the simulation.Total cost was about 26% lower

## How to run
Install the libraries first:

    pip install -r requirements.txt

Then run the files in this order:

    python main.py
    python day2.py
    python day3.py
    python day3_simulation.py
    streamlit run app.py
    how to run : python -m uvicorn api:app --reload

- main.py: baselines
- day2.py: features, LightGBM, XGBoost, saves the forecasts
  (takes a few minutes)
- day3.py: safety stock, reorder point and order quantity
- day3_simulation.py: 90-day cost simulation
- app.py: the dashboard

## Dashboard
![Dashboard](dashboard.png)

## Assumptions and limitations
- Lead time (7 days), order cost (50), holding cost (2 per unit per
  year) and stockout cost (5 per lost unit) are assumed, because the
  dataset has no cost data.
- The reorder points use the same 90 days that were simulated, so the
  simulation result is slightly optimistic.
- The dataset has no prices or promotions.

## API
A FastAPI service returns the reorder point, order quantity, safety
stock and 90-day forecast for any store and item:

    http://127.0.0.1:8000/forecast?store=1&item=1

Interactive docs: http://127.0.0.1:8000/docs

## Tech used
Python, pandas, LightGBM, XGBoost, Streamlit