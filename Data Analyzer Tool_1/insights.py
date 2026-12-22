# insights.py

import pandas as pd
import numpy as np

from profiler import calculate_data_quality_score


def generate_dataset_insights(df):
    """
    Generate overall dataset insights
    """

    insights = []

    rows, cols = df.shape

    insights.append(
        f"The dataset contains {rows} rows and {cols} columns."
    )

    missing_values = int(df.isnull().sum().sum())

    if missing_values == 0:
        insights.append(
            "No missing values were found in the dataset."
        )
    else:
        insights.append(
            f"The dataset contains {missing_values} missing values."
        )

    duplicate_rows = int(df.duplicated().sum())

    if duplicate_rows == 0:
        insights.append(
            "No duplicate rows were detected."
        )
    else:
        insights.append(
            f"{duplicate_rows} duplicate rows were detected."
        )

    return insights


def generate_quality_insight(df):
    """
    Data quality score insight
    """

    score = calculate_data_quality_score(df)

    if score >= 90:

        message = (
            f"Excellent dataset quality. "
            f"Score: {score}/100."
        )

    elif score >= 75:

        message = (
            f"Good dataset quality. "
            f"Score: {score}/100."
        )

    elif score >= 50:

        message = (
            f"Moderate dataset quality. "
            f"Score: {score}/100."
        )

    else:

        message = (
            f"Poor dataset quality. "
            f"Score: {score}/100."
        )

    return score, message


def missing_value_recommendations(df):
    """
    Suggestions for missing values
    """

    recommendations = []

    missing = df.isnull().sum()

    for column in df.columns:

        if missing[column] > 0:

            if pd.api.types.is_numeric_dtype(df[column]):

                recommendations.append(
                    f"Column '{column}' has "
                    f"{missing[column]} missing values. "
                    f"Consider filling them using Median."
                )

            else:

                recommendations.append(
                    f"Column '{column}' has "
                    f"{missing[column]} missing values. "
                    f"Consider filling them using Mode."
                )

    return recommendations


def correlation_insights(df):
    """
    Find strong correlations
    """

    insights = []

    numeric_df = df.select_dtypes(
        include=np.number
    )

    if numeric_df.shape[1] < 2:
        return [
            "Not enough numeric columns for correlation analysis."
        ]

    corr_matrix = numeric_df.corr()

    for col1 in corr_matrix.columns:

        for col2 in corr_matrix.columns:

            if col1 != col2:

                corr = corr_matrix.loc[col1, col2]

                if abs(corr) > 0.75:

                    insights.append(
                        f"Strong correlation detected "
                        f"between '{col1}' and '{col2}' "
                        f"(Correlation = {corr:.2f})"
                    )

    if len(insights) == 0:

        insights.append(
            "No strong correlations were detected."
        )

    return list(set(insights))


def feature_recommendations(df):
    """
    General recommendations
    """

    recommendations = []

    if df.duplicated().sum() > 0:

        recommendations.append(
            "Remove duplicate records before training ML models."
        )

    if df.isnull().sum().sum() > 0:

        recommendations.append(
            "Handle missing values before analysis."
        )

    numeric_cols = len(
        df.select_dtypes(
            include=np.number
        ).columns
    )

    if numeric_cols >= 2:

        recommendations.append(
            "Use correlation analysis to identify important features."
        )

    if numeric_cols >= 3:

        recommendations.append(
            "This dataset is suitable for predictive modeling."
        )

    return recommendations


def generate_ai_report(df):
    """
    Complete AI report
    """

    report = {
        "Dataset Insights":
            generate_dataset_insights(df),

        "Quality Score":
            generate_quality_insight(df),

        "Missing Value Suggestions":
            missing_value_recommendations(df),

        "Correlation Insights":
            correlation_insights(df),

        "Recommendations":
            feature_recommendations(df)
    }

    return report