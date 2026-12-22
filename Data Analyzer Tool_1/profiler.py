# profiler.py

import pandas as pd
import numpy as np


def get_dataset_summary(df):

    return {
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Missing Values": int(df.isnull().sum().sum()),
        "Duplicate Rows": int(df.duplicated().sum()),
        "Memory Usage (MB)": round(
            df.memory_usage(deep=True).sum() / 1024**2,
            2
        )
    }


def get_column_information(df):

    return pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Null Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })


def get_missing_values(df):

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Count": df.isnull().sum().values,
        "Missing %":np.round(
            (df.isnull().sum().values / len(df)) * 100,
            2
        )
    })

    return missing_df.sort_values(
        by="Missing Count",
        ascending=False
    )


def get_duplicate_rows(df):

    return df[df.duplicated()]


def get_numerical_summary(df):

    numeric_df = df.select_dtypes(
        include=np.number
    )

    if numeric_df.empty:
        return pd.DataFrame()

    return numeric_df.describe().T


def get_categorical_summary(df):

    categorical_df = df.select_dtypes(
        include=["object", "category"]
    )

    result = []

    for col in categorical_df.columns:

        result.append({
            "Column": col,
            "Unique Values": categorical_df[col].nunique(),
            "Most Frequent": (
                categorical_df[col].mode()[0]
                if not categorical_df[col].mode().empty
                else None
            )
        })

    return pd.DataFrame(result)


def calculate_data_quality_score(df):

    score = 100

    missing_pct = (
        df.isnull().sum().sum()
        /
        (df.shape[0] * df.shape[1])
    ) * 100

    duplicate_pct = (
        df.duplicated().sum()
        /
        len(df)
    ) * 100

    score -= min(30, missing_pct)
    score -= min(20, duplicate_pct)

    return round(max(score, 0), 2)