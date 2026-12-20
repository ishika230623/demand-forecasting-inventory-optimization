## project notes ##

## Day 1:Base lines
-Dataset:kaggle store item demand(10 stores,50 items,2013-2017)
-test set: last 90 days,time based split
-resultes:naive,moving average and seasonal naive

results:
|model      | RMSE | WAPE|
|naive       |17.65 |24.29%|
|movingavg28d|15.41 |21.51%|
|seasonalnaive|12.28|21.35%|

findings:
--sales trend upward over years
-strong weekly pattern:weekends are higher
-yearly wave:peak in summer,low in winter
-moving avg ans seasonal naive are almost tied

## Day 2:ML models and feature engineering
- features :calender [dayofweek,month,day,year,dayofyear],(lags:91/182/364,rolling mean)
- lags are atleast 91days beacuse forecast is about 90 days
- lightgbm and xgboost performed about same
- feature engineering mattered more than model choice

results
|model      | RMSE | WAPE|
|lightgbm      |7.71 |10.86%|
|xgboost       |7.73 |10.89%|

findings:
- lightgbm and xgboost are practically equal
- both cut the best baseline
- feature engineering mattered more
- important features are -roll_mean,lag_364,dayofyear

## saving forecasts
- saved LightGbm's Predictions
- 45000 rows=500 store items x 90 days

## Day 3 Findings

Part 1: Inventory policy (day3.py)
- Forecast error was used to set a safety stock for each of the
  500 store-items: the less reliable the forecast, the bigger the buffer.
- Example (store 1, item 1): safety stock about 20, reorder point about
  169, EOQ about 622. Rule: when stock falls to 169, order 622.
- Items with higher sales get higher reorder points and order sizes.

Part 2: Cost simulation (day3_simulation.py)
- Safety stock cut lost sales by about 78%
  (5,910 units vs 26,635 without it).
- Total cost was about 26% lower under the assumed costs.
- Service level rose from about 98.9% to about 99.8%.
- Safety stock costs a little more in ordering and holding (about 7,300
  extra), but avoids about 20,700 lost units.
- It pays off as long as one lost sale costs more than about 0.35,
  so the conclusion does not depend on the exact assumed cost.

Limitations
- Lead time (7 days), order cost (50), holding cost (2) and stockout
  cost (5) are assumed, because the dataset has no cost data.
- The reorder points were calculated from the same 90 days that were
  simulated, so the result is slightly optimistic.


  ## Day 4 - Dashboard(app.py)

What it does:
1. Loads the saved forecasts (predictions.csv) and the inventory policy
   (inventory_policy.csv). Caching means the files are read only once.
2. Sidebar dropdowns let the user pick a store (1 to 10) and an item
   (1 to 50).
3. Shows three numbers for the chosen item: average daily forecast,
   reorder point and order quantity (EOQ).
4. Draws a line chart of actual vs forecast sales for the 90 test days.
5. Shows a plain-language recommendation, for example:
   "When stock falls to 169 units, order 622 units. Safety stock
   buffer: 20 units."
6. Shows a model comparison table (naive, moving average, seasonal
   naive, LightGBM, XGBoost) and an "Assumptions" box.

Why a dashboard:
- It turns the project into something a non-technical person can use.
- It reads pre-computed files, so it loads instantly.

Run it with: streamlit run app.py

Findings:
- Different items get very different policies. Higher-selling items
  have higher reorder points and order sizes.
- The forecast line follows the weekly ups and downs of actual sales.

Limitations / future work:
- Forecasts are pre-computed for the 90 test days, not live.

## Day 5: GitHub and FastAPI

GitHub:
- Added .gitignore (excludes .venv and the large Kaggle train.csv),
  requirements.txt and README.md with results and how to run.
- Uploaded with git init, add, commit, remote add origin, push.

FastAPI (api.py):
- /forecast?store=1&item=1 returns the average daily forecast,
  reorder point, order quantity (EOQ), safety stock and the 90-day
  forecast as JSON. Unknown store or item returns a 404 error.
- Reads the saved CSV files, so it serves pre-computed results.
- Runs locally only (not deployed).
- Interactive docs at /docs.
