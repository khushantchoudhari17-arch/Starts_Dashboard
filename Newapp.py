import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn.linear_model import LinearRegression


def main():
    # ---------- PAGE CONFIG ----------
    st.set_page_config(
        page_title="Descriptive & Inferential Statistics Dashboard",
        layout="wide"
    )

    st.title("📊 Descriptive and Inferential Statistics Dashboard")
    st.write(
        "Upload a CSV file to explore descriptive statistics, visualizations, "
        "hypothesis testing, correlation heatmaps, and simple linear regression."
    )

    # ---------- SIDEBAR : UPLOAD ----------
    st.sidebar.header("Upload Your CSV File")

    uploaded_file = st.sidebar.file_uploader(
        "Choose a CSV file", type=["csv"], help="File size limit ~200MB"
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.sidebar.info("No file uploaded. Using a small sample dataset.")
        df = pd.DataFrame({
            "Income": [5000, 6000, 7000, 8000, 9000, 10000],
            "Expense": [3000, 3200, 3500, 3700, 3900, 4200],
            "Age": [23, 25, 28, 30, 35, 40],
            "Group": ["A", "A", "B", "B", "A", "B"]
        })

    # identify numeric and categorical columns
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    # ---------- DATASET PREVIEW ----------
    st.subheader("📁 Dataset Preview")
    st.dataframe(df.head())
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

    # ---------- TABS ----------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Descriptive Statistics",
            "Distributions & Boxplots",
            "Hypothesis Testing (t-test)",
            "Correlation Heatmap",
            "Linear Regression",
        ]
    )

    # ===== TAB 1 : DESCRIPTIVE STATS =====
    with tab1:
        st.markdown("### 📈 Descriptive Statistics (Numeric Columns)")

        if len(num_cols) == 0:
            st.warning("No numeric columns found in the dataset.")
        else:
            desc_stats = df[num_cols].describe().T
            desc_stats["median"] = df[num_cols].median()
            st.dataframe(desc_stats)

    # ===== TAB 2 : DISTRIBUTIONS & BOXPLOTS =====
    with tab2:
        st.markdown("### 📊 Visualize Distributions & Boxplots")

        if len(num_cols) == 0:
            st.warning("No numeric columns to plot.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                col_selected = st.selectbox(
                    "Select a numeric column", num_cols, key="dist_num"
                )
            with col2:
                plot_type = st.radio(
                    "Plot type", ["Histogram", "Boxplot"], horizontal=True
                )

            fig, ax = plt.subplots()

            if plot_type == "Histogram":
                ax.hist(df[col_selected].dropna(), bins=20)
                ax.set_xlabel(col_selected)
                ax.set_ylabel("Frequency")
                ax.set_title(f"Histogram of {col_selected}")
            else:
                ax.boxplot(df[col_selected].dropna(), vert=True)
                ax.set_ylabel(col_selected)
                ax.set_title(f"Boxplot of {col_selected}")

            st.pyplot(fig)

    # ===== TAB 3 : HYPOTHESIS TESTING =====
    with tab3:
        st.markdown("### 🧪 Two-Sample t-test (Independent)")

        if len(num_cols) == 0 or len(cat_cols) == 0:
            st.info("Need at least one numeric and one categorical column.")
        else:
            ht_num_col = st.selectbox(
                "Select numeric column (test on its mean)", num_cols, key="ht_num"
            )
            ht_cat_col = st.selectbox(
                "Select categorical column (must have 2 groups)",
                cat_cols,
                key="ht_cat",
            )

            groups = df[ht_cat_col].dropna().unique()

            if len(groups) != 2:
                st.warning(
                    f"Selected column '{ht_cat_col}' has {len(groups)} unique values. "
                    "It must have exactly 2 groups for a two-sample t-test."
                )
            else:
                group1 = df[df[ht_cat_col] == groups[0]][ht_num_col].dropna()
                group2 = df[df[ht_cat_col] == groups[1]][ht_num_col].dropna()

                if len(group1) < 2 or len(group2) < 2:
                    st.warning("Each group must have at least 2 data points.")
                else:
                    t_stat, p_value = stats.ttest_ind(
                        group1, group2, equal_var=False
                    )

                    st.write(f"**Group 1 – {groups[0]}**")
                    st.write(f"- n = {len(group1)}")
                    st.write(f"- mean = {group1.mean():.3f}")

                    st.write(f"**Group 2 – {groups[1]}**")
                    st.write(f"- n = {len(group2)}")
                    st.write(f"- mean = {group2.mean():.3f}")

                    st.write("---")
                    st.write(f"**t-statistic:** {t_stat:.4f}")
                    st.write(f"**p-value:** {p_value:.6f}")

                    alpha = 0.05
                    if p_value < alpha:
                        st.success(
                            f"p < {alpha} → Reject H0. "
                            "There is a significant difference between the means."
                        )
                    else:
                        st.info(
                            f"p ≥ {alpha} → Fail to reject H0. "
                            "No significant difference between the group means."
                        )

    # ===== TAB 4 : CORRELATION HEATMAP =====
    with tab4:
        st.markdown("### 🔥 Correlation Heatmap (Numeric Columns)")

        if len(num_cols) < 2:
            st.info("Need at least two numeric columns for correlation.")
        else:
            corr = df[num_cols].corr()

            fig, ax = plt.subplots()
            sns.heatmap(corr, annot=True, fmt=".2f", ax=ax)
            ax.set_title("Correlation Heatmap")
            st.pyplot(fig)

    # ===== TAB 5 : LINEAR REGRESSION =====
    with tab5:
        st.markdown("### 📉 Simple Linear Regression")

        if len(num_cols) < 2:
            st.info("Need at least two numeric columns for regression.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                y_col = st.selectbox("Select target (Y)", num_cols, key="reg_y")
            with col2:
                x_choices = [c for c in num_cols if c != y_col]
                x_col = st.selectbox(
                    "Select feature (X)", x_choices, key="reg_x"
                )

            data = df[[x_col, y_col]].dropna()
            X = data[[x_col]]
            y = data[y_col]

            if len(data) < 2:
                st.warning("Not enough data points for regression.")
            else:
                model = LinearRegression()
                model.fit(X, y)
                y_pred = model.predict(X)

                st.write(f"**Intercept:** {model.intercept_:.4f}")
                st.write(f"**Coefficient ({x_col}):** {model.coef_[0]:.4f}")
                st.write(f"**R² score:** {model.score(X, y):.4f}")

                fig, ax = plt.subplots()
                ax.scatter(X, y)
                ax.plot(X, y_pred)
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                ax.set_title(f"Linear Regression: {y_col} vs {x_col}")
                st.pyplot(fig)


if __name__ == "__main__":
    main()