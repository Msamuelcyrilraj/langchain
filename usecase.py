import os
import json
from datetime import datetime, timedelta

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import httpx
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ---------------- LLM SETUP (Still kept, in case needed later) ----------------
client = httpx.Client(verify=False)

llm = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-gpt-4o",
    api_key="sk-IKiDxFyU5AJ8jQ8d7--yrA",
    http_client=client
)

embedding_model = OpenAIEmbeddings(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-text-embedding-3-large",
    api_key="sk-IKiDxFyU5AJ8jQ8d7--yrA",
    http_client=client
)

# ---------------- UI ----------------
st.set_page_config(page_title="Generative AI Inventory Forecaster", layout="wide")
st.title("Generative AI Agent — Inventory Demand Forecasting (CPG Distribution)")

uploaded_file = st.file_uploader("Upload your inventory data file", type=["csv", "xlsx"])

# ---------------- FILE LOAD ----------------
if uploaded_file:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.write("🔍 **Preview Data**:")
    st.dataframe(df.head())

    required = ["product_id", "product_name", "units_sold", "current_stock"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        st.error(f"❌ Missing columns: {missing}")
        st.stop()

    # FORECASTING
    st.subheader("📈 Forecasting Demand")

    forecast_results = []
    for product_id, product_data in df.groupby("product_id"):
        product_data = product_data.reset_index(drop=True)
        product_data["t"] = range(1, len(product_data) + 1)

        model = LinearRegression()
        model.fit(product_data[["t"]], product_data["units_sold"])

        next_t = len(product_data) + 1
        predicted_demand = max(0, model.predict([[next_t]])[0])

        current_stock = df[df["product_id"] == product_id]["current_stock"].iloc[-1]
        reorder_qty = max(0, predicted_demand - current_stock)

        forecast_results.append({
            "product_id": product_id,
            "product_name": product_data["product_name"].iloc[0],
            "predicted_demand_next_period": round(predicted_demand),
            "current_stock": int(current_stock),
            "recommended_reorder_qty": round(reorder_qty)
        })

    forecast_df = pd.DataFrame(forecast_results)



    # ---------------- OUTPUT DISPLAY ----------------
    st.subheader("📊 Forecast Report (Expected Output)")
    st.dataframe(forecast_df)



    st.download_button(
        label="⬇️ Download Report JSON",
        data=json.dumps(forecast_results, indent=2),
        file_name="forecast_report.json",
        mime="application/json"
    )


    #graph plotting

    WC_count  =  df.groupby("Weather Condition")["product_id"].count().reset_index()
    WC_count.columns = ["Weather Condition","Count"]

    st.subheader("Category wise product count")

    st.write(WC_count)

    graph_type  = st.selectbox("select the graph you want", ["bar-graph","pie-graph"])

    fig,ax = plt.subplots()
    if graph_type == "bar-graph":
        ax.bar(WC_count["Weather Condition"], WC_count["Count"])
        ax.set_xlabel("Weather Condition")
        ax.set_ylabel("Count")
    else:
        ax.pie(WC_count["Count"], labels=WC_count["Weather Condition"], startangle=90)
        ax.set_title("Product per category")

    st.pyplot(fig)



