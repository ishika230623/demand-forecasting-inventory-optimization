import pandas as pd
import numpy as np

df=pd.read_csv("dataset/predictions.csv",parse_dates=["date"])
LEAD_TIME=7
Z=1.65
ORDER_COST=50
HOLD_COST=2

df["error"]=df["sales"]-df["pred"]
inv=df.groupby(["store","item"]).agg(avg_forecast=("pred","mean"),error_std=("error","std")).reset_index()
inv["saftey_stock"]=Z*inv["error_std"]*np.sqrt(LEAD_TIME)
inv["reorder_point"]=inv["avg_forecast"]*LEAD_TIME+inv["saftey_stock"]
inv["annual_demand"]=inv["avg_forecast"]*365
inv["eoq"]=np.sqrt(2*inv["annual_demand"]*ORDER_COST/HOLD_COST)
print(inv.head())
print(inv.describe())
inv.to_csv("dataset/inventory_policy.csv",index=False)