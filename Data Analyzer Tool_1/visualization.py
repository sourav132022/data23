# visualization.py

import pandas as pd
import plotly.express as px


def histogram_chart(df, column):

    fig = px.histogram(
        df,
        x=column,
        title=f"Histogram of {column}",
        marginal="box",
        nbins=50  
    )

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Frequency"
    )

    return fig


def boxplot_chart(df, column):

    fig = px.box(
        df,
        y=column,
        title=f"Boxplot of {column}",
        points="outliers"   # Explicitly display outlier points
    )

    fig.update_layout(
        xaxis_title="",
        yaxis_title=column
    )

    return fig


def scatter_chart(df, x_col, y_col):

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        title=f"{x_col} vs {y_col}"
    )

    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col
    )

    return fig


def line_chart(df, x_col, y_col):

    fig = px.line(
        df,
        x=x_col,
        y=y_col,
        title=f"{y_col} over {x_col}"
    )

    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col
    )

    return fig


def bar_chart(df, column):

    counts = (
        df[column]
        .value_counts()
        .reset_index()
    )

    counts.columns = [column, "Count"]

    fig = px.bar(
    counts,
    x=column,
    y="Count",
    color=column,                     # Different color for each bar
    color_discrete_sequence=px.colors.qualitative.Set3,
    title=f"{column} Distribution"
       )

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Count"
    )

    return fig


def pie_chart(df, column):

    counts = (
        df[column]
        .value_counts()
        .reset_index()
    )

    counts.columns = [column, "Count"]

    fig = px.pie(
        counts,
        names=column,
        values="Count",
        title=f"{column} Distribution"
    )

    # Pie charts have no x/y axes, legend acts as the "key" instead
    return fig


def correlation_heatmap(df):

    numeric_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    if numeric_df.empty:
        return None

    corr = numeric_df.corr()

    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        title="Correlation Heatmap",
      color_continuous_scale="RdBu"

    )

    fig.update_layout(
        xaxis_title="Features",
        yaxis_title="Features"
    )

    return fig


