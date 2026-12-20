import pandas as pd
from fastapi import FastAPI, HTTPException

app=FastAPI(title="Demand Forecasting API")
pred=pd.read_csv("dataset/predictions.csv",parse_dates=["date"])
inv=pd.read_csv("dataset/inventory_policy.csv")
LEAD_TIME=7

@app.get("/")
def home():
    return{"message":"demand forecasting API is running.try /docs"}

@app.get("/forecast")
def forecast(store:int,item:int):
    p=inv[(inv["store"]==store)&(inv["item"]==item)]
    if p.empty:
        raise HTTPException(status_code=404,detail="Store or item not found")
    p=p.iloc[0]
    d=pred[(pred["store"]==store)&(pred["item"]==item)]
    return{
        "store" :store,
        "item":item,
        "avg_daily_forecast":round(float(p["avg_forecast"]),1),
        "reorder_point":round(float(p["reorder_point"])),
        "order_quantity_eoq":round(float(p["eoq"])),
        "safety_stock":round(float(p["reorder_point"]-p["avg_forecast"]*LEAD_TIME)),
        "forecast" :[
            {"date":str(r.date.date()),"predicted":round(float(r.pred),1)}
            for r in d.itertuples()
        ],
                }
