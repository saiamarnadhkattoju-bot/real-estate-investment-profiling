import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -----------------------------------------------------------------------------
# 1. PAGE SETUP & TITLES
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Real Estate Market Intelligence", layout="wide")

st.title("🏡 Real Estate Buyer Segmentation & Investment Profiling")
st.subheader("Financial Analyst Platform — Real-Time Portfolio Market Intelligence")
st.markdown("---")

# -----------------------------------------------------------------------------
# 2. SIMULATE FINANCIAL DATASET
# -----------------------------------------------------------------------------
@st.cache_data
def load_real_estate_data():
    np.random.seed(42)
    n_records = 1000
    
    # Generate continuous metrics
    property_price = np.random.normal(loc=450000, scale=250000, size=n_records).clip(80000, 3000000)
    buyer_age = np.random.normal(loc=42, scale=11, size=n_records).clip(21, 75).astype(int)
    down_payment_pct = np.random.uniform(low=5, high=100, size=n_records)
    annual_income = (property_price * 0.25) + np.random.normal(loc=50000, scale=30000, size=n_records)
    annual_income = annual_income.clip(35000, 750000)
    
    # Derive categorical fields
    financing_type = np.where(down_payment_pct >= 95, "All-Cash", "Mortgage-Backed")
    
    msa_options = ["New York MSA", "London MSA", "Austin MSA", "Miami MSA", "Madrid MSA"]
    msa_location = np.random.choice(msa_options, size=n_records, p=[0.25, 0.20, 0.20, 0.20, 0.15])
    
    purpose_options = ["Yield Generation", "Primary Residence", "Capital Appreciation"]
    acquisition_purpose = np.random.choice(purpose_options, size=n_records, p=[0.35, 0.40, 0.25])
    
    client_options = ["Individual Retail", "Institutional Fund", "Corporate Entity"]
    client_type = np.random.choice(client_options, size=n_records, p=[0.55, 0.25, 0.20])
    
    df = pd.DataFrame({
        "Property_Price": property_price,
        "Buyer_Age": buyer_age,
        "Down_Payment_Pct": down_payment_pct,
        "Annual_Income": annual_income,
        "Financing_Type": financing_type,
        "MSA_Location": msa_location,
        "Acquisition_Purpose": acquisition_purpose,
        "Client_Type": client_type
    })
    return df

raw_df = load_real_estate_data()

# -----------------------------------------------------------------------------
# 3. MACHINE LEARNING ENGINE: SCALING & K-MEANS CLUSTERING
# -----------------------------------------------------------------------------
@st.cache_data
def run_segmentation_pipeline(df):
    # Select continuous fields for scaling
    clustering_features = ["Property_Price", "Buyer_Age", "Down_Payment_Pct", "Annual_Income"]
    X = df[clustering_features].copy()
    
    # Z-Score Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train K-Means (Optimal K = 4)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["Cluster_ID"] = kmeans.fit_predict(X_scaled)
    
    # Map raw geometric clusters to descriptive Financial Profiles
    cluster_mapping = {
        0: "C1: Highly Leveraged Retail Buyers",
        1: "C2: Institutional Corporate Funds",
        2: "C3: Yield-Seeking Flippers",
        3: "C4: UHNW Wealth Preservers"
    }
    df["Investment_Profile"] = df["Cluster_ID"].map(cluster_mapping)
    return df

processed_df = run_segmentation_pipeline(raw_df)

# -----------------------------------------------------------------------------
# 4. SIDEBAR USER FILTERS
# -----------------------------------------------------------------------------
st.sidebar.header("🎯 Portfolio Query Filters")

selected_msa = st.sidebar.multiselect(
    "Select MSA Geographic Location:",
    options=processed_df["MSA_Location"].unique(),
    default=processed_df["MSA_Location"].unique()
)

selected_financing = st.sidebar.multiselect(
    "Select Financing Structuring:",
    options=processed_df["Financing_Type"].unique(),
    default=processed_df["Financing_Type"].unique()
)

selected_client = st.sidebar.multiselect(
    "Select Target Client Tier:",
    options=processed_df["Client_Type"].unique(),
    default=processed_df["Client_Type"].unique()
)

# Apply dynamic query filtering
filtered_df = processed_df[
    (processed_df["MSA_Location"].isin(selected_msa)) &
    (processed_df["Financing_Type"].isin(selected_financing)) &
    (processed_df["Client_Type"].isin(selected_client))
]

# -----------------------------------------------------------------------------
# 5. ENTERPRISE KPI PORTFOLIO SUMMARY CARD TILES
# -----------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    total_vol = filtered_df["Property_Price"].sum()
    st.metric(label="Total Transaction Volume", value=f"${total_vol:,.2f}")

with col2:
    avg_price = filtered_df["Property_Price"].mean()
    st.metric(label="Average Asset Valuation", value=f"${avg_price:,.2f}")

with col3:
    cash_ratio = (filtered_df["Financing_Type"] == "All-Cash").mean() * 100
    st.metric(label="All-Cash Equity Ratio", value=f"{cash_ratio:.2f}%")

with col4:
    active_records = len(filtered_df)
    st.metric(label="Filtered Query Count", value=f"{active_records} Transactions")

st.markdown("---")

# -----------------------------------------------------------------------------
# 6. DASHBOARD INTERACTIVE PLOTS
# -----------------------------------------------------------------------------
layout_col1, layout_col2 = st.columns(2)

with layout_col1:
    st.subheader("📊 Strategic Portfolio Share by Investment Profile")
    cluster_counts = filtered_df["Investment_Profile"].value_counts().reset_index()
    cluster_counts.columns = ["Investment_Profile", "Transaction_Count"]
    
    fig_pie = px.pie(
        cluster_counts, 
        values="Transaction_Count", 
        names="Investment_Profile",
        hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_pie.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5))
    st.plotly_chart(fig_pie, use_container_width=True)

with layout_col2:
    st.subheader("📈 Capital Allocations Matrix Across Regions")
    fig_bar = px.bar(
        filtered_df,
        x="MSA_Location",
        y="Property_Price",
        color="Investment_Profile",
        title="Asset Concentration Distribution by MSA",
        labels={"Property_Price": "Total Committed Assets ($)", "MSA_Location": "Geographic MSA Hubs"},
        barmode="stack",
        color_discrete_sequence=px.colors.qualitative.Safe
    )
    fig_bar.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5))
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# -----------------------------------------------------------------------------
# 7. CROSS-SECTIONAL TRANSACTION ARCHETYPE INSPECTOR
# -----------------------------------------------------------------------------
st.subheader("🔍 Real-Time Transaction Slicing & Algorithmic Clusters")
st.dataframe(
    filtered_df[[
        "Investment_Profile", "Property_Price", "Buyer_Age", 
        "Annual_Income", "Financing_Type", "MSA_Location", "Client_Type"
    ]].sort_values(by="Property_Price", ascending=False),
    use_container_width=True
)