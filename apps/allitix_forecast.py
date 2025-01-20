# ###########################################################################
#
#  CLOUDERA APPLIED MACHINE LEARNING PROTOTYPE (AMP)
#  (C) Cloudera, Inc. 2020
#  All rights reserved.
#
#  Applicable Open Source License: Apache 2.0
#
#  NOTE: Cloudera open source products are modular software products
#  made up of hundreds of individual components, each of which was
#  individually copyrighted.  Each Cloudera open source product is a
#  collective work under U.S. Copyright Law. Your license to use the
#  collective work is as provided in your written agreement with
#  Cloudera.  Used apart from the collective work, this file is
#  licensed for your use pursuant to the open source license
#  identified above.
#
#  This code is provided to you pursuant a written agreement with
#  (i) Cloudera, Inc. or (ii) a third-party authorized to distribute
#  this code. If you do not have a written agreement with Cloudera nor
#  with an authorized and properly licensed third party, you do not
#  have any rights to access nor to use this code.
#
#  Absent a written agreement with Cloudera, Inc. (“Cloudera”) to the
#  contrary, A) CLOUDERA PROVIDES THIS CODE TO YOU WITHOUT WARRANTIES OF ANY
#  KIND; (B) CLOUDERA DISCLAIMS ANY AND ALL EXPRESS AND IMPLIED
#  WARRANTIES WITH RESPECT TO THIS CODE, INCLUDING BUT NOT LIMITED TO
#  IMPLIED WARRANTIES OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY AND
#  FITNESS FOR A PARTICULAR PURPOSE; (C) CLOUDERA IS NOT LIABLE TO YOU,
#  AND WILL NOT DEFEND, INDEMNIFY, NOR HOLD YOU HARMLESS FOR ANY CLAIMS
#  ARISING FROM OR RELATED TO THE CODE; AND (D)WITH RESPECT TO YOUR EXERCISE
#  OF ANY RIGHTS GRANTED TO YOU FOR THE CODE, CLOUDERA IS NOT LIABLE FOR ANY
#  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, PUNITIVE OR
#  CONSEQUENTIAL DAMAGES INCLUDING, BUT NOT LIMITED TO, DAMAGES
#  RELATED TO LOST REVENUE, LOST PROFITS, LOSS OF INCOME, LOSS OF
#  BUSINESS ADVANTAGE OR UNAVAILABILITY, OR LOSS OR CORRUPTION OF
#  DATA.
#
# ###########################################################################

import os

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.stattools import acf, pacf

from sts.data.iowa_loader import load_sazerac_data, load_all_data

# Set Directories

FORECAST_DIRECTORY = "data/iowa_forecasts"
CUMULATIVE_FORECAST_DIRECTORY = "data/iowa_cumulative_forecasts"

# Common Functions

def ape(df, model_names):
    return pd.DataFrame({m: np.abs(df.y - df[m]) / df.y for m in model_names})

def read_forecast(forecast_dir, filename):
    name = filename.split(".")[0]
    df = (
        pd
        .read_csv(forecast_dir+"/"+filename)
        .rename(columns={"yhat": name})
        .assign(ds=lambda df: pd.to_datetime(df.ds))
    )
    return df

# @st.cache(allow_output_mutation=True)
def load_all_forecasts(forecast_dir, df_sorted):
    forecast_list = os.listdir(forecast_dir)
    for f in forecast_list:
        df_sorted = df_sorted.merge(read_forecast(forecast_dir, f), on="ds", how='outer')
    return df_sorted

# Total Liquor Sales

st.title("Total Iowa Liquor Sales - 2021 Forecast")

data_all_loading = st.text("Loading data...")
df_total = load_all_data().sort_values("ds")
df_all = load_all_forecasts(CUMULATIVE_FORECAST_DIRECTORY, df_total)
data_all_loading.text("")

df_all_train = df_all[df_all.ds.dt.year < 2021]
df_all_2020 = df_all[df_all.ds.dt.year == 2020]
df_all_2021 = df_all[df_all.ds.dt.year == 2021]

all_model_names = [x for x in df_all.columns if x not in ["ds", "y"]]
desired_col_order = ['Baseline', 'Inflexible', 'Flexible', 'Flexible_HOL', 'Tuned_HOL', 'Tuned_HOL_Log']

"""
## Cumulative Forecast Results Review
The first step we did was look at the total liquor sales in Iowa and looked at ways we can build transparent forecasting models using Cloudera AI. We had data from late 2016 through 2021, used part of the data for training and the rest for testing. Based on our initial analysis, we saw highly accurate results.
"""

st.write(
    pd.DataFrame({
        "2021 Test Accuracy (%)": (100 - (ape(df_all_2021, all_model_names).mean() * 100)).round(2).rename("MAPE")
    }).transpose().reindex(columns=desired_col_order)
)

"""
Next, we wanted to drill down into a specific brand and conduct forecasting for the same period. We decided to choose Sazerac given that the baseline model had relatively lower accuracy.
"""

# Sazerac Liquor Sales

st.title("Sazerac Iowa Sales - 2021 Forecast")

data_loading = st.text("Loading data...")
df_total_saz = load_sazerac_data().sort_values("ds")
df = load_all_forecasts(FORECAST_DIRECTORY, df_total_saz)
data_loading.text("")

df_train = df[df.ds.dt.year < 2021]
df_2020 = df[df.ds.dt.year == 2020]
df_2021 = df[df.ds.dt.year == 2021]

model_names = [x for x in df.columns if x not in ["ds", "y"]]

# Define the specific order of column names

ordered_models = [item for item in desired_col_order if item in model_names]

"""
We explored the Sazerac Company's liquor sales data in Iowa and looked at ways we can build transparent forecasting models using Cloudera AI, and how we can incremenally improve these models. Similar to what we had for forecasting cumulative sales, we had data from late 2016 through 2021, used part of the data for training and the rest for testing.
"""

f"""
## Model comparison
We used {len(model_names)} different forecasting models. Here is a comparison of their accuracy (Inverse MAPE).
Using 2021 as the test year and the whole data set through 2020 for training, we compared forecasted vs true values.
"""

st.write(
    pd.DataFrame({
        "2021 Test Accuracy (%)": (100 - (ape(df_2021, model_names).mean() * 100)).round(2).rename("MAPE")
    }).transpose().reindex(columns=desired_col_order)
)

"""
As you can see above, we have model transparency and can incrementally improve the model using techniques such as:
- Hyper parameter finetuning for weekly and monthly seasonality
- US holidays
- Log scale to handle huge deviations
"""


"""
---
## Model drill-down
We look deeper into each model individually, and examine statistical deviations.
"""

active_model = st.selectbox("Model", ordered_models)

"""
### Original Data and Forecast
Below, we plot the original data along with the 2021 forecast assuming that 2021 data was not included for training. We can look at the forecast vs true, observed values for each of the different models.
"""

forecast_chart = px.line(
    df,
    x='ds',
    y=['y', active_model],
    color_discrete_sequence=["#ff8300", "#00828c"],
    labels={
        'y': 'True Value'
    }
)
forecast_chart.update_xaxes(
    rangeslider_visible=True,
    rangeselector=dict(
        buttons=list([
            # dict(count=7, label="1w", step="day", stepmode="backward"),
            dict(count=1, label="1m", step="month", stepmode="backward"),
            dict(count=3, label="3m", step="month", stepmode="backward"),
            dict(count=6, label="6m", step="month", stepmode="backward"),
            dict(count=1, label="YTD", step="year", stepmode="todate"),
            dict(count=1, label="1y", step="year", stepmode="backward"),
            dict(step="all")
        ])
    )
)

forecast_chart.update_layout(
    # title="Weekly Sales Data",
    xaxis_title="Date",
    yaxis_title="Sales",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    margin=dict(l=40, r=40, t=40, b=40)
    # legend_title_text=""
)

st.plotly_chart(forecast_chart)