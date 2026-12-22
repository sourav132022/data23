# app.py

import streamlit as st
import pandas as pd

from profiler import (
    get_dataset_summary,
    get_column_information,
    get_missing_values,
    get_numerical_summary,
    get_categorical_summary,
    calculate_data_quality_score
)

from visualization import (
    histogram_chart,
    boxplot_chart,
    scatter_chart,
    line_chart,
    bar_chart,
    pie_chart,
    correlation_heatmap

)

from anomaly_detection import (
    detect_outliers_iqr,
    detect_all_outliers,
    anomaly_summary
)

from insights import (
    generate_dataset_insights,
    generate_quality_insight,
    correlation_insights,
    feature_recommendations
)



from report_generator import (
    generate_pdf_report
)


# PAGE CONFIG


st.set_page_config(
    page_title="Data Analyzer Tool",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Data Analyzer  Tool")
st.write("Upload a  CSV or Excel dataset")


# FILE UPLOAD


uploaded_file = st.file_uploader(
    "Upload Dataset",
    type=["csv", "xlsx"]
)

if uploaded_file:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)

    else:
        df = pd.read_excel(uploaded_file)

    st.success("Dataset Loaded Successfully")

 
    # TABS
   

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋 Overview",
        "📈 Statistics",
        "📊 Visualizations",
        "🚨 Anomalies",
        "🤖  Insights",
       
        "📄 Reports"
    ])


    # OVERVIEW
  

    with tab1:

        summary = get_dataset_summary(df)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Rows", summary["Rows"])
        col2.metric("Columns", summary["Columns"])
        col3.metric("Missing", summary["Missing Values"])
        col4.metric("Duplicates", summary["Duplicate Rows"])

        st.subheader("Column Information")
        st.dataframe(
            get_column_information(df),
            use_container_width=True
        )

        score = calculate_data_quality_score(df)

        st.subheader("Data Quality Score")
        st.metric("Quality Score", f"{score}/100")

   
    # STATISTICS
  

    with tab2:

        st.subheader("Numerical Summary")

        st.dataframe(
            get_numerical_summary(df),
            use_container_width=True
        )

        st.subheader("Categorical Summary")

        st.dataframe(
            get_categorical_summary(df),
            use_container_width=True
        )

        st.subheader("Missing Values")

        st.dataframe(
            get_missing_values(df),
            use_container_width=True
        )

    # VISUALIZATION


    with tab3:

        chart_type = st.selectbox(
            "Select Chart",
            [
                "Histogram",
                "Boxplot",
                "Scatter Plot",
                "Line Chart",
                "Bar Chart",
                "Pie Chart",
                "Correlation Heatmap"
                
            ]
        )

        numeric_cols = list(
            df.select_dtypes(
                include=["int64", "float64"]
            ).columns
        )

        categorical_cols = list(
            df.select_dtypes(
                include=["object"]
            ).columns
        )

        if chart_type == "Histogram":

            col = st.selectbox(
                "Column",
                numeric_cols
            )

            st.plotly_chart(
                histogram_chart(df, col),
                use_container_width=True
            )

        elif chart_type == "Boxplot":

            col = st.selectbox(
                "Column",
                numeric_cols
            )

            st.plotly_chart(
                boxplot_chart(df, col),
                use_container_width=True
            )

        elif chart_type == "Scatter Plot":

            x = st.selectbox(
                "X Axis",
                numeric_cols
            )

            y = st.selectbox(
                "Y Axis",
                numeric_cols
            )

            st.plotly_chart(
                scatter_chart(df, x, y),
                use_container_width=True
            )

        elif chart_type == "Line Chart":

            x = st.selectbox(
                "X Axis",
                df.columns
            )

            y = st.selectbox(
                "Y Axis",
                numeric_cols
            )

            st.plotly_chart(
                line_chart(df, x, y),
                use_container_width=True
            )

        elif chart_type == "Bar Chart":

            col = st.selectbox(
                "Column",
                categorical_cols
            )

            st.plotly_chart(
                bar_chart(df, col),
                use_container_width=True
            )

        elif chart_type == "Pie Chart":

            col = st.selectbox(
                "Column",
                categorical_cols
            )
            if col is not None and col in df.columns:
                fig=pie_chart(df,col)
                st.plotly_chart(fig,use_container_width=True)
            else:
                st.warning("please select a valid column for pie chart")


        elif chart_type == "Correlation Heatmap":

            st.plotly_chart(
                correlation_heatmap(df),
                use_container_width=True
            )

    # ANOMALIES
  

    with tab4:

        st.subheader("Anomaly Summary")

        st.json(
            anomaly_summary(df)
        )

        numeric_cols = list(
            df.select_dtypes(
                include=["int64", "float64"]
            ).columns
        )

        column = st.selectbox(
            "Select Column",
            numeric_cols
        )

        outliers = detect_outliers_iqr(
            df,
            column
        )

        st.metric(
            "Outlier Count",
            len(outliers)
        )

        st.dataframe(
            outliers,
            use_container_width=True
        )

    # AI INSIGHTS
  

    with tab5:

        st.subheader("Dataset Insights")

        for item in generate_dataset_insights(df):
            st.write("✅", item)

        st.subheader("Quality Insight")

        score, msg = generate_quality_insight(df)

        st.success(msg)

        st.subheader("Correlation Insights")

        for item in correlation_insights(df):
            st.write("📌", item)

        st.subheader("Recommendations")

        for item in feature_recommendations(df):
            st.write("💡", item)
  
    # REPORT
    

    with tab6:

        if st.button(
            "Generate PDF Report"
        ):

            filename = generate_pdf_report(df)

            with open(
                filename,
                "rb"
            ) as file:

                st.download_button(
                    label="Download Report",
                    data=file,
                    file_name=filename,
                    mime="application/pdf"
                )
