import os

import pandas as pd


def load_sazerac_data():

    full_data = pd.read_csv('/home/cdsw/testing/aggregated_iowa_liquor_sales.csv')

    df_saz_weekly = prepare_weekly_agg_df(full_data,
        'vendor_name',
        'SAZERAC COMPANY  INC',
        '2016',
        '2022')

    return df_saz_weekly

def load_all_data():

    full_data = pd.read_csv('/home/cdsw/testing/aggregated_iowa_liquor_sales.csv')

    df_all_data_weekly = prepare_weekly_agg_df(full_data,
        '',
        '',
        '2016',
        '2022')

    return df_all_data_weekly


def prepare_weekly_agg_df(df, filter_column, filter_value, start_year, end_year):

    # Filter on respective column and value
    if len(filter_column) > 0:
        filtered_df = df[df[filter_column] == filter_value][['sale_date', 'total_dollar_sales']].copy()
    else:
        filtered_df = df[['sale_date', 'total_dollar_sales']].copy()

    # Ensure the date column is in datetime format and set it as the index
    filtered_df.loc[:, 'sale_date'] = pd.to_datetime(filtered_df['sale_date'])
    
    # Rename Columns to 'ds' and 'y'
    filtered_df.rename(columns={'sale_date': 'ds', 'total_dollar_sales': 'y'}, inplace=True)

    # Aggregate on a weekly basis
    filtered_df.set_index('ds', inplace=True)
    df_filtered_agg = filtered_df.resample('W').sum().reset_index()

    # Filter for relevant years
    df_result = df_filtered_agg[df_filtered_agg['ds'] < end_year]
    df_result = df_result[df_result['ds'] >= start_year]
    
    return df_result