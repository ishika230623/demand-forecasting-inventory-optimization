import pandas as pd
import numpy as np

LEAD_TIME=7
ORDER_COST=50
HOLD_COST=2
STOCKOUT_COST=5

df=pd.read_csv("dataset/predictions.csv",parse_dates=["date"])
inv=pd.read_csv("dataset/inventory_policy.csv")
df=df.sort_values(["store","item","date"])
sales_by={k: g["sales"].values for k,g in df.groupby(["store","item"])}

def simulate(sales,rop,q,start_stock):
    stock=start_stock
    arrivals={}
    on_order=0
    orders=0
    lost=0
    stock_days=0
    for t,d in enumerate(sales):
        got=arrivals.pop(t,0)
        stock+=got
        on_order-=got
        sold=min(stock,d)
        lost+=d-sold
        stock-=sold
        stock_days+=stock
        if stock+on_order<=rop:
            arrivals[t+LEAD_TIME]=q
            on_order+=q
            orders+=1
    return orders,lost,stock_days        
rows=[]
for r in inv.itertuples():
    sales=sales_by[(r.store,r.item)]
    start=r.reorder_point+r.eoq
    rop_b=r.avg_forecast*LEAD_TIME
    for name,rop in [("A_with_safety",r.reorder_point),("B_no_safety",rop_b)]:
        o,lost,sd=simulate(sales,rop,r.eoq,start)
        rows.append([name,o,lost,sd,sales.sum()])
res=pd.DataFrame(rows,columns=["policy","orders","lost","stock_days","demand"])
tot=res.groupby("policy").sum()
tot["order_cost"]=tot["orders"]*ORDER_COST
tot["hold_cost"]=tot["stock_days"]*HOLD_COST/365
tot["stockout_cost"]=tot["lost"]*STOCKOUT_COST
tot["total_cost"]=tot["order_cost"]+tot["hold_cost"]+tot["stockout_cost"]
tot["Service_level_%"]=(1-tot["lost"]/tot["demand"])*100
print(tot.round(1).T)
