import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from prophet import Prophet

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Sales Forecasting and Demand Intelligence System")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

@st.cache_data
def load_data():

    df = pd.read_csv("train.csv")

    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        dayfirst=True
    )

    df["Ship Date"] = pd.to_datetime(
        df["Ship Date"],
        dayfirst=True
    )

    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Quarter"] = df["Order Date"].dt.quarter

    return df


try:

    df = load_data()

except Exception as e:

    st.error(f"Error loading train.csv:\n\n{e}")

    st.stop()

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.selectbox(

    "Choose a page",

    [

        "Sales Overview Dashboard",

        "Forecast Explorer",

        "Anomaly Report",

        "Product Demand Segments"

    ]

)

# ============================================================
# PAGE 1
# ============================================================

if page == "Sales Overview Dashboard":

    st.header("📊 Sales Overview Dashboard")

    yearly_sales = df.groupby(

        "Year"

    )["Sales"].sum().reset_index()

    fig1 = px.bar(

        yearly_sales,

        x="Year",

        y="Sales",

        title="Total Sales by Year"

    )

    st.plotly_chart(

        fig1,

        use_container_width=True

    )

    monthly_sales = df.groupby(

        pd.Grouper(

            key="Order Date",

            freq="ME"

        )

    )["Sales"].sum().reset_index()

    fig2 = px.line(

        monthly_sales,

        x="Order Date",

        y="Sales",

        title="Monthly Sales Trend"

    )

    st.plotly_chart(

        fig2,

        use_container_width=True

    )

    col1, col2 = st.columns(2)

    with col1:

        region = st.selectbox(

            "Select Region",

            ["All"] + list(df["Region"].unique())

        )

    with col2:

        category = st.selectbox(

            "Select Category",

            ["All"] + list(df["Category"].unique())

        )

    filtered = df.copy()

    if region != "All":

        filtered = filtered[

            filtered["Region"] == region

        ]

    if category != "All":

        filtered = filtered[

            filtered["Category"] == category

        ]

    sales_summary = filtered.groupby(

        [

            "Region",

            "Category"

        ]

    )["Sales"].sum().reset_index()

    fig3 = px.bar(

        sales_summary,

        x="Region",

        y="Sales",

        color="Category",

        title="Sales by Region and Category"

    )

    st.plotly_chart(

        fig3,

        use_container_width=True

    )

# ============================================================
# PAGE 2
# ============================================================

elif page == "Forecast Explorer":

    st.header("🔮 Forecast Explorer")

    option_type = st.radio(

        "Forecast Type",

        [

            "Category",

            "Region"

        ]

    )

    months = st.slider(

        "Forecast Horizon (Months)",

        1,

        3,

        3

    )

    if option_type == "Category":

        selected = st.selectbox(

            "Select Category",

            df["Category"].unique()

        )

        temp = df[

            df["Category"] == selected

        ]

    else:

        selected = st.selectbox(

            "Select Region",

            df["Region"].unique()

        )

        temp = df[

            df["Region"] == selected

        ]

    monthly = temp.groupby(

        pd.Grouper(

            key="Order Date",

            freq="ME"

        )

    )["Sales"].sum().reset_index()

    prophet_df = monthly.rename(

        columns={

            "Order Date": "ds",

            "Sales": "y"

        }

    )

    try:

        with st.spinner(

            "Training Prophet model..."

        ):

            model = Prophet()

            model.fit(

                prophet_df

            )

            future = model.make_future_dataframe(

                periods=months,

                freq="ME"

            )

            forecast = model.predict(

                future

            )

        fig = px.line(

            forecast,

            x="ds",

            y="yhat",

            title="Sales Forecast"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

        st.subheader(

            "Forecast Table"

        )

        st.dataframe(

            forecast.tail(

                months

            )[

                [

                    "ds",

                    "yhat",

                    "yhat_lower",

                    "yhat_upper"

                ]

            ]

        )

        st.success(

            "Forecast generated successfully."

        )

    except Exception as e:

        st.error(

            f"Forecast failed:\n\n{e}"

        )

# ============================================================
# PAGE 3
# ============================================================

elif page == "Anomaly Report":

    st.header("🚨 Anomaly Report")

    weekly = df.groupby(

        pd.Grouper(

            key="Order Date",

            freq="W"

        )

    )["Sales"].sum().reset_index()

    model = IsolationForest(

        contamination=0.05,

        random_state=42

    )

    weekly["Anomaly"] = model.fit_predict(

        weekly[["Sales"]]

    )

    anomalies = weekly[

        weekly["Anomaly"] == -1

    ]

    fig = px.line(

        weekly,

        x="Order Date",

        y="Sales",

        title="Weekly Sales and Anomalies"

    )

    fig.add_scatter(

        x=anomalies["Order Date"],

        y=anomalies["Sales"],

        mode="markers",

        name="Anomaly"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    st.subheader(

        "Detected Anomalies"

    )

    st.dataframe(

        anomalies[

            [

                "Order Date",

                "Sales"

            ]

        ]

    )

# ============================================================
# PAGE 4
# ============================================================

elif page == "Product Demand Segments":

    st.header("📦 Product Demand Segments")

    monthly_product = df.groupby(

        [

            "Sub-Category",

            pd.Grouper(

                key="Order Date",

                freq="ME"

            )

        ]

    )["Sales"].sum().reset_index()

    product_features = monthly_product.groupby(

        "Sub-Category"

    ).agg(

        Total_Sales=("Sales", "sum"),

        Average_Sales=("Sales", "mean"),

        Volatility=("Sales", "std")

    )

    product_features = product_features.fillna(

        0

    )

    scaler = StandardScaler()

    scaled = scaler.fit_transform(

        product_features

    )

    kmeans = KMeans(

        n_clusters=4,

        random_state=42,

        n_init=10

    )

    clusters = kmeans.fit_predict(

        scaled

    )

    pca = PCA(

        n_components=2

    )

    components = pca.fit_transform(

        scaled

    )

    plot_df = pd.DataFrame(

        {

            "PCA1": components[:, 0],

            "PCA2": components[:, 1],

            "Cluster": clusters,

            "Sub-Category": product_features.index

        }

    )

    fig = px.scatter(

        plot_df,

        x="PCA1",

        y="PCA2",

        color=plot_df["Cluster"].astype(str),

        hover_data=["Sub-Category"],

        title="Demand Segmentation"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    st.subheader(

        "Cluster Table"

    )

    st.dataframe(

        plot_df

    )