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

from sts.data.iowa_loader import load_sazerac_data

FORECAST_DIRECTORY = "data/iowa_forecasts"

st.title("Sazerac Iowa Sales - 2021 Forecast")

def read_forecast(filename):
    name = filename.split(".")[0]
    df = (
        pd
        .read_csv(FORECAST_DIRECTORY+"/"+filename)
        .rename(columns={"yhat": name})
        .assign(ds=lambda df: pd.to_datetime(df.ds))
    )
    return df

@st.cache(allow_output_mutation=True)
def load_all_forecasts():
    df = load_sazerac_data().sort_values("ds")
    forecast_list = os.listdir(FORECAST_DIRECTORY)
    for f in forecast_list:
        df = df.merge(read_forecast(f), on="ds", how='outer')
    return df

data_loading = st.text("Loading data...")
df = load_all_forecasts()
data_loading.text("")

df_train = df[df.ds.dt.year < 2021]
df_2020 = df[df.ds.dt.year == 2020]
df_2021 = df[df.ds.dt.year == 2021]

model_names = [x for x in df.columns if x not in ["ds", "y"]]

# Define the specific order of column names
desired_col_order = ['Baseline', 'Inflexible', 'Flexible', 'Flexible_HOL', 'Tuned_HOL', 'Tuned_HOL_Log']

ordered_models = [item for item in desired_col_order if item in model_names]

"""
## Introduction & Objective
We explored the Sazerac Company's liquor sales data in Iowa and looked at ways we can build transparent forecasting models using Cloudera Machine Learning, and how we can incremenally improve these models. We had data from late 2016 through 2021, used part of the data for training and the rest for testing.
"""

f"""
## Model comparison
We used {len(model_names)} different forecasting models. Here is a comparison of their MAPE.
Using 2021 as the test year and the whole data set through 2020 for training, we compared forecasted vs true values.
"""

def ape(df):
    return pd.DataFrame({m: np.abs(df.y - df[m]) / df.y for m in model_names})

st.write(
    pd.DataFrame({
        "2021 Test MAPE (%)": (ape(df_2021).mean() * 100).rename("MAPE")
    }).transpose().reindex(columns=desired_col_order)
)

"""
As you can see above, we have model transparency and can incrementally improve the model using techniques such as:
- Hyper parameter finetuning
- US holidays
- Log scale to handle huge deviations
"""


"""
---
## Model drill-down
We look deeper into each model individually, and examine statisticsdeviations.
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