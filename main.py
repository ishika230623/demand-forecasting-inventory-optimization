import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df=pd.read_csv("dataset/train.csv",parse_dates=["date"])
df=df.sort_values(["store","item","date"]).reset_index(drop=True)
print(df.head())
print(df.describe())
print("Data Range:",df["date"].min(),"to",df["date"].max())
print("Stores:",df["store"].nunique(),"| items",df["item"].nunique())
print("Missing Values:\n",df.isna().sum())
fig,axes=plt.subplots(1,3,figsize=(16,14))
df.groupby("date")["sales"].sum().plot(ax=axes[0],title="Total daily sales")
df.assign(dow=df["date"].dt.day_of_week).groupby("dow")["sales"].mean().plot(kind="bar",ax=axes[1],title="avg sales day of weak")
df.assign(month=df["date"].dt.month).groupby("month")["sales"].mean().plot(kind="bar",ax=axes[2],title="avg sales by month")
plt.tight_layout()
plt.savefig("eda.png",dpi=120)
plt.close()

TEST_DAYS=90
cutoff=df["date"].max()-pd.Timedelta(days=TEST_DAYS)
train=df[df["date"]<=cutoff].copy()
test=df[df["date"]>cutoff].copy()
print(f"\nTrain:{train['date'].min().date()} to {train['date'].max().date()}")
print(f"\nTest:{test['date'].min().date()} to {test['date'].max().date()}")
def rmse(y,yhat):
    return np.sqrt(np.mean((y-yhat)**2))
def wape(y,yhat):
    return np.sum(np.abs(y-yhat))/np.sum(y)*100
def mae(y,yhat):
    return np.mean(np.abs(y-yhat))
def report(name,y,yhat):
    print(f"{name:<28} RMSE={rmse(y,yhat):6.2f} WAPE={wape(y,yhat):6.2f}% MAE={mae(y,yhat):6.2f}")
y_true=test["sales"].values
g=["store","item"]
last_val=train.groupby(g)["sales"].last().rename("pred").reset_index()
pred_naive=test.merge(last_val,on=g,how="left")["pred"].values
ma28=train.groupby(g).tail(28).groupby(g)["sales"].mean().rename("pred").reset_index()
pred_28=test.merge(ma28,on=g,how="left")["pred"].values
recent=train.groupby(g).tail(56).copy()
recent["dow"]=recent["date"].dt.dayofweek
dow_avg=recent.groupby(g+["dow"])["sales"].mean().rename("pred").reset_index()
test["dow"]=test["date"].dt.day_of_week
pred_sn=test.merge(dow_avg,on=g+["dow"],how="left")["pred"].values
report("naive(last value)",y_true,pred_naive)
report("moving average(28d)",y_true,pred_28)
report("seasonal naive(weekday avg)",y_true,pred_sn)
s,i=1,1
ex=test[(test["store"]==s)&(test["item"]==i)].copy()
ex["seasonal_naive"]=pred_sn[ex.index.map(lambda k:test.index.get_loc(k))]
hist=train[(train["store"]==s) &(train["item"]==i)].tail(120)
plt.figure(figsize=(12,4))
plt.plot(hist["date"],hist["sales"],label="history")
plt.plot(ex["date"],ex["sales"],label="actual")
plt.plot(ex["date"],ex["seasonal_naive"],label="seasonal naive")
plt.title(f"store{s},item{i}")
plt.legend()
plt.tight_layout()
plt.savefig("example_forecast.png",dpi=120)
print("saved eda.png and example_forecast.png")