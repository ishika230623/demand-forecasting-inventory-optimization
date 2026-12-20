import numpy as np
import pandas as pd
import lightgbm as lgb
from xgboost import XGBRegressor
df=pd.read_csv("dataset/train.csv",parse_dates=["date"])
df=df.sort_values(["store","item","date"]).reset_index(drop=True)
df["dow"]=df["date"].dt.day_of_week
df["month"]=df["date"].dt.month
df["day"]=df["date"].dt.day
df["dayofyear"]=df["date"].dt.day_of_year
df["year"]=df["date"].dt.year
g=df.groupby(["store","item"])["sales"]
df["lag_91"]=g.shift(91)
df["lag_182"]=g.shift(182)
df["lag_364"]=g.shift(364)
df["roll_mean_91"]=g.shift(91).rolling(28).mean()
print(df.head())
print(df[["date","sales","lag_91","lag_182","lag_364"]].tail())
print(df.isna().sum())

df=df.dropna().reset_index(drop=True)
cutoff=df["date"].max()-pd.Timedelta(days=90)
train=df[df["date"]<=cutoff]
test=df[df["date"]>cutoff]

features=["store","item","dow","month","day","dayofyear","year","lag_91","lag_182","lag_364","roll_mean_91"]
model=lgb.LGBMRegressor(n_estimators=500,learning_rate=0.05,num_leaves=64,random_state=42)
model.fit(train[features],train["sales"])
pred=model.predict(test[features])
y=test["sales"].values
print("lightgbm RMSE:",round(np.sqrt(np.mean((y-pred)**2)),2))
print("lightgbm WAPE:",round(np.sum(np.abs(y-pred))/np.sum(y)*100,2),"%")

#comparision model
xgb=XGBRegressor(n_estimators=500,learning_rate=0.05,max_depth=8,random_state=42)
xgb.fit(train[features],train["sales"])
pred_xgb=xgb.predict(test[features])
print("xgboost RMSE:",round(np.sqrt(np.mean((y-pred_xgb)**2)),2))
print("xgboost WAPE:",round(np.sum(np.abs(y-pred_xgb))/np.sum(y)*100,2),"%")

import matplotlib.pyplot as plt

imp=pd.Series(model.feature_importances_,index=features).sort_values()
print(imp)
imp.plot(kind="barh",figsize=(8,5),title="lightgbm feature importance")
plt.tight_layout()
plt.savefig("feature_importance.png",dpi=120)
print("saved feature_importance.png")

out=test[["date","store","item","sales"]].copy()
out["pred"]=pred
out.to_csv("dataset/predictions.csv",index=False)
print("saved predictions:",out.shape)