##############################################################
# CUSTOMER LIFETIME VALUE (CLTV) PREDICTION PROJECT
# BG/NBD & Gamma-Gamma Probabilistic Models
##############################################################

"""
This project aims to estimate Customer Lifetime Value (CLTV) using probabilistic modeling approaches.

Within the scope of the project:
- Customer purchase behavior is modeled using the BG/NBD model to estimate future transaction frequency.
- The Gamma-Gamma model is used to estimate the expected average monetary value per transaction.
- These two models are combined to calculate 6-month CLTV values for each customer.
- Based on CLTV scores, customers are segmented into groups to support data-driven marketing and strategic decision-making.

The dataset consists of omni-channel retail transactions (online and offline) from customers between 2020 and 2021.
The goal is to support marketing and sales strategies by identifying high-value customers and predicting their future value contribution.
"""


import pandas as pd
import datetime as dt
from lifetimes import BetaGeoFitter
from lifetimes import GammaGammaFitter
from lifetimes.plotting import plot_period_transactions
import matplotlib.pyplot as plt
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
df_=pd.read_csv("C:/Users/irem/Desktop/FLO_CLTV_Prediction/FLOCLTVPrediction/flo_data_20k.csv")
df=df_.copy()

def outlier_thresholds(dataframe,variable):
    quantile1=dataframe[variable].quantile(0.25)
    quantile3=dataframe[variable].quantile(0.75)
    transaction=quantile3-quantile1
    up_limit=round(quantile3+1.5*transaction)
    low_limit=round(quantile1-1.5*transaction)
    return up_limit,low_limit

def replace_with_thresholds(dataframe,variable):
    up_limit,low_limit=outlier_thresholds(dataframe,variable)
    dataframe.loc[dataframe[variable]<low_limit,variable]=low_limit
    dataframe.loc[dataframe[variable]>up_limit,variable]=up_limit

df.head()
df.describe().T
replace_with_thresholds(df,"order_num_total_ever_online")
replace_with_thresholds(df,"order_num_total_ever_offline")
replace_with_thresholds(df,"customer_value_total_ever_offline")
replace_with_thresholds(df,"customer_value_total_ever_online")

df["num_total"]=df["order_num_total_ever_offline"]+df["order_num_total_ever_online"]
df["value_total"]=df["customer_value_total_ever_offline"]+df["customer_value_total_ever_online"]

df.dtypes
for col in df.columns:
    if "date" in col:
        df[col]=df[col].apply(pd.to_datetime)

df["last_order_date"].max()
today_date=dt.datetime(2021,6,1)
df=df.rename(columns={"master_id":"customer_id"})
df.head()

cltv=df.groupby("customer_id").agg({
    "last_order_date":"max",
    "first_order_date":"min",
    "num_total":"sum",
    "value_total":"sum"
})

cltv.head()
cltv["recency_cltv_weekly"]=(cltv["last_order_date"]-cltv["first_order_date"]).dt.days
cltv["T_weekly"]=(today_date-cltv["first_order_date"]).dt.days
cltv["monetary_cltv_avg"]=cltv["value_total"]/cltv["num_total"]

cltv=cltv.drop("last_order_date",axis=1)
cltv=cltv.drop("first_order_date",axis=1)
cltv=cltv.drop("value_total",axis=1)
cltv=cltv[["recency_cltv_weekly","T_weekly","num_total","monetary_cltv_avg"]]
cltv["recency_cltv_weekly"]=cltv["recency_cltv_weekly"]/7
cltv["T_weekly"]=cltv["T_weekly"]/7
cltv=cltv.rename(columns={"num_total":"frequency"})

cltv.reset_index(inplace=True)
cltv=cltv[cltv["frequency"]>1]
cltv=cltv[cltv["monetary_cltv_avg"]>0]


bgf=BetaGeoFitter(penalizer_coef=0.001)
ggf=GammaGammaFitter(penalizer_coef=0.01)

bgf.fit(cltv["frequency"],cltv["recency_cltv_weekly"],cltv["T_weekly"])
bgf.conditional_expected_number_of_purchases_up_to_time(24,
                                                        cltv["frequency"],
                                                        cltv["recency_cltv_weekly"],
                                                        cltv["T_weekly"])


cltv["exp_sales_3_month"]=bgf.predict(12,cltv["frequency"],cltv["recency_cltv_weekly"],cltv["T_weekly"])
cltv.head()
cltv["exp_sales_6_month"]=bgf.conditional_expected_number_of_purchases_up_to_time(24,cltv["frequency"],cltv["recency_cltv_weekly"],cltv["T_weekly"])

cltv["exp_sales_3_month"].sort_values(ascending=False).head(10)
cltv["exp_sales_6_month"].sort_values(ascending=False).head(10)
plot_period_transactions(bgf)
plt.show()
ggf.fit(cltv["frequency"],cltv["monetary_cltv_avg"])
cltv["exp_average_value"]=ggf.conditional_expected_average_profit(cltv["frequency"],cltv["monetary_cltv_avg"])
cltv.head()

cltv["cltv"]=ggf.customer_lifetime_value(bgf,cltv["frequency"],
                                         cltv["recency_cltv_weekly"],
                                         cltv["T_weekly"],
                                         cltv["monetary_cltv_avg"],
                                         time=6,
                                         freq="W",
                                         discount_rate=0.01)

cltv["cltv"].sort_values(ascending=False).head(20)

cltv["cltv_segment"]=pd.qcut(cltv["cltv"],4,labels=["D","C","B","A"])
cltv.head()

cltv.groupby("cltv_segment").agg({
    "recency_cltv_weekly":"mean",
    "frequency":"mean",
    "monetary_cltv_avg":"mean",
})

def predict_cltv(dataframe):
    def outlier_thresholds(dataframe, variable):
        quantile1 = dataframe[variable].quantile(0.25)
        quantile3 = dataframe[variable].quantile(0.75)
        transaction = quantile3 - quantile1
        up_limit = round(quantile3 + 1.5 * transaction)
        low_limit = round(quantile1 - 1.5 * transaction)
        return up_limit, low_limit

    def replace_with_thresholds(dataframe, variable):
        up_limit, low_limit = outlier_thresholds(dataframe, variable)
        dataframe.loc[dataframe[variable] < low_limit, variable] = low_limit
        dataframe.loc[dataframe[variable] > up_limit, variable] = up_limit

    dataframe.head()
    dataframe.describe().T
    replace_with_thresholds(dataframe, "order_num_total_ever_online")
    replace_with_thresholds(dataframe, "order_num_total_ever_offline")
    replace_with_thresholds(dataframe, "customer_value_total_ever_offline")
    replace_with_thresholds(dataframe, "customer_value_total_ever_online")

    dataframe["num_total"] = dataframe["order_num_total_ever_offline"] + dataframe["order_num_total_ever_online"]
    dataframe["value_total"] = dataframe["customer_value_total_ever_offline"] + dataframe["customer_value_total_ever_online"]

    dataframe.dtypes
    for col in dataframe.columns:
        if "date" in col:
            dataframe[col] = dataframe[col].apply(pd.to_datetime)

    dataframe["last_order_date"].max()
    today_date = dt.datetime(2021, 6, 1)
    dataframe = dataframe.rename(columns={"master_id": "customer_id"})
    dataframe.head()

    cltv = dataframe.groupby("customer_id").agg({
        "last_order_date": "max",
        "first_order_date": "min",
        "num_total": "sum",
        "value_total": "sum"
    })

    cltv.head()
    cltv["recency_cltv_weekly"] = (cltv["last_order_date"] - cltv["first_order_date"]).dt.days
    cltv["T_weekly"] = (today_date - cltv["first_order_date"]).dt.days
    cltv["monetary_cltv_avg"] = cltv["value_total"] / cltv["num_total"]

    cltv = cltv.drop("last_order_date", axis=1)
    cltv = cltv.drop("first_order_date", axis=1)
    cltv = cltv.drop("value_total", axis=1)
    cltv = cltv[["recency_cltv_weekly", "T_weekly", "num_total", "monetary_cltv_avg"]]
    cltv["recency_cltv_weekly"] = cltv["recency_cltv_weekly"] / 7
    cltv["T_weekly"] = cltv["T_weekly"] / 7
    cltv = cltv.rename(columns={"num_total": "frequency"})

    cltv.reset_index(inplace=True)
    cltv = cltv[cltv["frequency"] > 1]
    cltv = cltv[cltv["monetary_cltv_avg"] > 0]


    bgf = BetaGeoFitter(penalizer_coef=0.001)
    ggf = GammaGammaFitter(penalizer_coef=0.01)

    bgf.fit(cltv["frequency"], cltv["recency_cltv_weekly"], cltv["T_weekly"])
    bgf.conditional_expected_number_of_purchases_up_to_time(24,
                                                            cltv["frequency"],
                                                            cltv["recency_cltv_weekly"],
                                                            cltv["T_weekly"])

    cltv["exp_sales_3_month"] = bgf.predict(12, cltv["frequency"], cltv["recency_cltv_weekly"], cltv["T_weekly"])
    cltv.head()
    cltv["exp_sales_6_month"] = bgf.conditional_expected_number_of_purchases_up_to_time(24, cltv["frequency"],
                                                                                        cltv["recency_cltv_weekly"],
                                                                                        cltv["T_weekly"])

    cltv["exp_sales_3_month"].sort_values(ascending=False).head(10)
    cltv["exp_sales_6_month"].sort_values(ascending=False).head(10)
    plot_period_transactions(bgf)
    plt.show()
    ggf.fit(cltv["frequency"], cltv["monetary_cltv_avg"])
    cltv["exp_average_value"] = ggf.conditional_expected_average_profit(cltv["frequency"], cltv["monetary_cltv_avg"])
    cltv.head()

    cltv["cltv"] = ggf.customer_lifetime_value(bgf, cltv["frequency"],
                                               cltv["recency_cltv_weekly"],
                                               cltv["T_weekly"],
                                               cltv["monetary_cltv_avg"],
                                               time=6,
                                               freq="W",
                                               discount_rate=0.01)

    cltv["cltv"].sort_values(ascending=False).head(20)

    cltv["cltv_segment"] = pd.qcut(cltv["cltv"], 4, labels=["D", "C", "B", "A"])
    cltv.head()

    cltv.groupby("cltv_segment").agg({
        "recency_cltv_weekly": "mean",
        "frequency": "mean",
        "monetary_cltv_avg": "mean",
    })
    return cltv
x=predict_cltv(df)
x.head()


