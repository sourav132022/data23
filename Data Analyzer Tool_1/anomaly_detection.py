# anomaly_detection.py

import pandas as pd
import numpy as np


def detect_outliers_iqr(df, column):
    """
    Detect outliers using IQR method
    """

    if not pd.api.types.is_numeric_dtype(df[column]):
        return pd.DataFrame()

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - (1.5 * iqr)
    upper_bound = q3 + (1.5 * iqr)

    outliers = df[
        (df[column] < lower_bound)
        |
        (df[column] > upper_bound)
    ]

    return outliers


def count_outliers_iqr(df, column):
    """
    Count outliers in a column
    """

    outliers = detect_outliers_iqr(df, column)

    return len(outliers)


def detect_all_outliers(df):
    """
    Detect outliers in all numeric columns
    """

    results = []

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    for col in numeric_cols:

        count = count_outliers_iqr(
            df,
            col
        )

        results.append({
            "Column": col,
            "Outlier Count": count
        })

    return pd.DataFrame(results)


def get_missing_value_report(df):
    """
    Missing value report
    """

    report = pd.DataFrame({
        "Column": df.columns,
        "Missing Count": df.isnull().sum().values,
        "Missing %":
        round(
            (df.isnull().sum().values / len(df)) * 100,
            2
        )
    })

    return report.sort_values(
        by="Missing Count",
        ascending=False
    )


def get_duplicate_report(df):
    """
    Duplicate rows report
    """

    duplicate_rows = df[df.duplicated()]

    return {
        "Duplicate Count": len(duplicate_rows),
        "Duplicate Data": duplicate_rows
    }


def anomaly_summary(df):
    """
    Overall anomaly summary
    """

    total_missing = int(
        df.isnull().sum().sum()
    )

    total_duplicates = int(
        df.duplicated().sum()
    )

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    total_outliers = 0

    for col in numeric_cols:
        total_outliers += count_outliers_iqr(
            df,
            col
        )

    return {
        "Missing Values": total_missing,
        "Duplicate Rows": total_duplicates,
        "Outliers": total_outliers
    }