
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="FinTech AI | Churn Intelligence",
    page_icon="💠",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #0b1020;
    color: #ffffff;
}
[data-testid="stSidebar"] {
    background: #111a30;
}
[data-testid="stMetric"] {
    background: #17233d;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #293b60;
}
[data-testid="stMetricValue"] {
    color: #55d6be;
}
h1, h2, h3 {
    color: #ffffff;
}
div[data-testid="stDataFrame"] {
    border: 1px solid #293b60;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

df = pd.read_csv("final_customer_predictions.csv")

st.title("💠 FINTECH AI")
st.caption("SMART CUSTOMER CHURN INTELLIGENCE PLATFORM")

st.markdown("---")


st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Overview",
        "Customer Intelligence",
        "Risk Analytics",
        "Retention Strategy"
    ]
)

total = len(df)
churn = (df["Predicted_Churn"] == 1).sum()
not_churn = total - churn

high = (df["Risk_Category"] == "High").sum()
medium = (df["Risk_Category"] == "Medium").sum()
low = (df["Risk_Category"] == "Low").sum()

churn_rate = (churn / total * 100) if total else 0


if page == "Overview":

    st.header("Business Overview")
    st.write("AI-powered customer churn monitoring")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Predicted Churn", f"{churn:,}")
    c3.metric("Churn Prediction Rate", f"{churn_rate:.2f}%")
    c4.metric("High Risk Customers", f"{high:,}")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Risk Distribution")

        risk_data = pd.DataFrame({
            "Risk": ["Low", "Medium", "High"],
            "Customers": [low, medium, high]
        })

        fig = px.pie(
            risk_data,
            names="Risk",
            values="Customers",
            hole=0.65,
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Churn Prediction")

        churn_data = pd.DataFrame({
            "Status": ["Not Churn", "Churn"],
            "Customers": [not_churn, churn]
        })

        fig = px.bar(
            churn_data,
            x="Status",
            y="Customers",
            color="Status",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Churn Probability Distribution")

    fig = px.histogram(
        df,
        x="Churn_Probability",
        nbins=30,
        template="plotly_dark",
        color_discrete_sequence=["#55d6be"]
    )

    st.plotly_chart(fig, use_container_width=True)


elif page == "Customer Intelligence":

    st.header("Customer Intelligence Center")

    search = st.text_input("Search Customer ID")

    risk = st.selectbox(
        "Filter Risk",
        ["All", "Low", "Medium", "High"]
    )

    status = st.selectbox(
        "Filter Churn Status",
        ["All", "Churn", "Not Churn"]
    )

    filtered = df.copy()

    if search:
        filtered = filtered[
            filtered["customer_id"].astype(str).str.contains(
                search, case=False, na=False
            )
        ]

    if risk != "All":
        filtered = filtered[
            filtered["Risk_Category"] == risk
        ]

    if status == "Churn":
        filtered = filtered[filtered["Predicted_Churn"] == 1]

    elif status == "Not Churn":
        filtered = filtered[filtered["Predicted_Churn"] == 0]

    st.metric("Matching Customers", f"{len(filtered):,}")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Customer Data",
        csv,
        "customer_predictions.csv",
        "text/csv"
    )

elif page == "Risk Analytics":

    st.header("Customer Risk Intelligence")

    risk_data = (
        df.groupby("Risk_Category", observed=False)
        .agg(
            Customer_Count=("customer_id", "count"),
            Average_Probability=("Churn_Probability", "mean")
        )
        .reset_index()
    )

    st.dataframe(risk_data, use_container_width=True)

    fig = px.bar(
        risk_data,
        x="Risk_Category",
        y="Customer_Count",
        color="Risk_Category",
        template="plotly_dark",
        title="Customer Risk Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.box(
        df,
        x="Risk_Category",
        y="Churn_Probability",
        color="Risk_Category",
        template="plotly_dark",
        title="Churn Probability by Risk Category"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("High Risk Customer Monitoring")

    high_customers = df[
        df["Risk_Category"] == "High"
    ].sort_values(
        "Churn_Probability",
        ascending=False
    )

    st.dataframe(
        high_customers,
        use_container_width=True,
        hide_index=True
    )


elif page == "Retention Strategy":

    st.header("Customer Retention Center")

    st.write(
        "Suggested actions based on predicted customer risk. "
        "These are proposed business actions, not automatically executed."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Low Risk")
        st.metric("Customers", f"{low:,}")
        st.write("• Continue regular engagement")
        st.write("• Share savings tips")

    with col2:
        st.subheader("Medium Risk")
        st.metric("Customers", f"{medium:,}")
        st.write("• Send personalized reminders")
        st.write("• Review account activity")

    with col3:
        st.subheader("High Risk")
        st.metric("Customers", f"{high:,}")
        st.write("• Prioritize customer outreach")
        st.write("• Investigate payment problems")
        st.write("• Offer relevant support")

    st.markdown("---")

    st.subheader("Priority Customer List")

    priority = df[
        df["Risk_Category"] == "High"
    ].sort_values(
        "Churn_Probability",
        ascending=False
    )

    st.dataframe(
        priority.head(100),
        use_container_width=True,
        hide_index=True
    )

st.markdown("---")
st.caption("FINTECH AI | Customer Churn Intelligence | Machine Learning Project")