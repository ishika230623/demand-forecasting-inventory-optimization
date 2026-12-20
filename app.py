import pandas as pd
import streamlit as st

st.set_page_config(page_title="demand forecasting",layout="wide")
st.title("Demand Forecasting and Inventory Optimization")

@st.cache_data
def load_data():
    pred=pd.read_csv("dataset/predictions.csv",parse_dates=["date"])
    inv=pd.read_csv("dataset/inventory_policy.csv")
    return pred,inv
pred,inv=load_data()

store=st.sidebar.selectbox("Store",sorted(pred["store"].unique()))
item=st.sidebar.selectbox("Item",sorted(pred["item"].unique()))

d=pred[(pred["store"]==store)&(pred["item"]==item)].set_index("date")
p=inv[(inv["store"]==store)&(inv["item"]==item)].iloc[0]

st.subheader(f"Store {store},Item {item}")
c1,c2,c3=st.columns(3)
c1.metric("Avg daily forecast",round(p["avg_forecast"],1))
c2.metric("Reorder point",round(p["reorder_point"]))
c3.metric("Order quantlity (EOQ)",round(p["eoq"]))

chart=d[["sales","pred"]].rename(columns={"sales": "Actual","pred": "Forecast"})
st.line_chart(chart)

ss=p["reorder_point"]-p["avg_forecast"]*7
st.info(
    f"Recommendation : when stock falls to {round(p['reorder_point'])} units, "
    f"Order {round(p['eoq'])} units. "
    f"safety stock buffer:{round(ss)} units"
    )
st.subheader("Model comparison (same 90-day test set)")
results=pd.DataFrame({
    "Model":["Naive","moving avg 28d","seasonal naive","lightgbm","xgboost"],
    "RMSE": [17.65,15.41,15.58,7.71,7.73],
    "WAPE %":[24.29,21.51,21.35,10.86,10.89]
})
st.dataframe(results,hide_index=True)

with st.expander("Assumptions"):
    st.write("Lead time 7 days, order cost 50, holding cost 2 per unit "
             "per year, 95% service level. these values are assumed, " 
             "beacuse the dataset has no cost data.")

