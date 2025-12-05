import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components
from datetime import date

from backend.db.db_utils import get_connection
from backend.ml.demand_forecast import moving_average_forecast
from backend.ml.alerts import generate_low_stock_alerts
from backend.rag.ops_copilot import answer_ops_question

# ----------------- PAGE CONFIG -----------------
st.set_page_config(page_title="Retail Ops Intelligence", layout="wide", initial_sidebar_state="expanded")

# ----------------- GLOBAL CSS / THEME -----------------
st.markdown(
    """
    <style>
    /* Page container */
    .block-container { padding: 1.25rem 2.5rem; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1116 0%, #111217 100%);
        color: #e6eef8;
    }
    .css-1d391kg { padding-top: 0.6rem; } /* small top padding override */

    /* Header */
    .header {
        display:flex;
        align-items:center;
        gap:16px;
        margin-bottom: 16px;
    }
    .app-title {
        font-size:32px;
        font-weight:800;
        color:#ffffff;
        margin:0;
    }
    .app-sub {
        color:#9aa7bf;
        margin:0;
        font-size:14px;
    }

    /* KPI card */
    .kpi-card {
        background: linear-gradient(180deg, #171724 0%, #11121a 100%);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.04);
        box-shadow: 0 6px 18px rgba(0,0,0,0.5);
    }
    .kpi-value { font-size:28px; font-weight:700; color:#76b9ff; }
    .kpi-label { font-size:12px; color:#9aa7bf; }

    /* Card spacing */
    .card { background:#0f1116; padding:20px; border-radius:12px; border:1px solid rgba(255,255,255,0.03); }

    /* Streamlit default widgets adjustments */
    div.stButton > button { border-radius:10px; padding:10px 18px; }
    .small-muted { color:#9aa7bf; font-size:13px; }

    /* table style inside streamlit (limited control) */
    .stDataFrame table { border-collapse: collapse; }

    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------- SMALL 3D ANIMATION (Three.js embed) -----------------
threejs_html = r"""
<div id="threejs-container" style="width:100%;height:260px;"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r152/three.min.js"></script>
<script>
const container = document.getElementById('threejs-container');
const width = container.clientWidth;
const height = container.clientHeight;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, width/height, 0.1, 1000);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setSize(width, height);
container.appendChild(renderer.domElement);

const geometry = new THREE.BoxGeometry(1.6,1.6,1.6);
const material = new THREE.MeshStandardMaterial({ color: 0x4C8BF5, metalness:0.6, roughness:0.3 });
const cube = new THREE.Mesh(geometry, material);
scene.add(cube);

const light1 = new THREE.DirectionalLight(0xffffff, 0.9);
light1.position.set(5,10,7);
scene.add(light1);
const light2 = new THREE.AmbientLight(0xffffff, 0.4);
scene.add(light2);

camera.position.z = 4;

function animate() {
    requestAnimationFrame(animate);
    cube.rotation.x += 0.006;
    cube.rotation.y += 0.01;
    renderer.render(scene, camera);
}
animate();

window.addEventListener('resize', ()=> {
  const w = container.clientWidth; const h = container.clientHeight;
  renderer.setSize(w,h); camera.aspect = w/h; camera.updateProjectionMatrix();
});
</script>
"""

# ----------------- SIDEBAR -----------------
with st.sidebar:
    col_sidebar_top = st.container()
    with col_sidebar_top:
        st.markdown("<div style='display:flex;align-items:center;gap:12px'>"
                    "<div style='font-size:22px;font-weight:800;color:#fff'>🛒 Retail Ops Intelligence</div>"
                    "</div>", unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio(
        "Go to",
        [
            "Store Overview",
            "Inventory & Alerts",
            "Incidents & Store Health",
            "Demand Forecasting",
            "Customer Segmentation",
            "Ops Copilot (AI)"
        ],
        index=0
    )
    st.markdown("---")
    components.html(threejs_html, height=260)
    st.markdown("---")
    st.markdown("<div class='small-muted'>Built with Python · Streamlit · Groq LLM</div>", unsafe_allow_html=True)

# ----------------- DB HELPERS -----------------
def get_store_list():
    conn = get_connection()
    if not conn:
        return pd.DataFrame()
    df = pd.read_sql("SELECT store_id, store_name FROM stores ORDER BY store_id;", conn)
    conn.close()
    return df

def get_product_list():
    conn = get_connection()
    if not conn:
        return pd.DataFrame()
    df = pd.read_sql("SELECT product_id, product_name FROM products ORDER BY product_id;", conn)
    conn.close()
    return df

# ----------------- PAGE: STORE OVERVIEW -----------------
if page == "Store Overview":
    st.markdown("<div class='header'><h1 class='app-title'>🏬 Store Overview</h1></div>", unsafe_allow_html=True)

    conn = get_connection()
    if not conn:
        st.error("Could not connect to database.")
    else:
        with st.spinner("Loading KPIs and charts..."):
            df_total = pd.read_sql("""
                SELECT SUM(total_amount) as total_sales,
                       COUNT(*) as total_txns
                FROM sales_transactions;
            """, conn)

            df_store = pd.read_sql("""
                SELECT s.store_name,
                       SUM(t.total_amount) as store_sales,
                       COUNT(*) as txns
                FROM sales_transactions t
                JOIN stores s ON t.store_id = s.store_id
                GROUP BY s.store_name
                ORDER BY store_sales DESC;
            """, conn)

            df_daily = pd.read_sql("""
                SELECT DATE(txn_timestamp) as sale_date,
                       SUM(total_amount) as sales
                FROM sales_transactions
                GROUP BY DATE(txn_timestamp)
                ORDER BY sale_date;
            """, conn)
            conn.close()

        # KPIs
        k1, k2, k3 = st.columns([1.8,1,1])
        with k1:
            st.markdown(f"""
                <div class='kpi-card'>
                    <div class='kpi-label'>Total Sales (₹)</div>
                    <div class='kpi-value'>{int(df_total['total_sales'].iloc[0]):,}</div>
                    <div class='small-muted'>Period: All time (demo data)</div>
                </div>
            """, unsafe_allow_html=True)
        with k2:
            st.markdown(f"""
                <div class='kpi-card'>
                    <div class='kpi-label'>Total Transactions</div>
                    <div class='kpi-value'>{int(df_total['total_txns'].iloc[0]):,}</div>
                </div>
            """, unsafe_allow_html=True)
        with k3:
            avg_txn = 0
            try:
                avg_txn = df_total['total_sales'].iloc[0] / df_total['total_txns'].iloc[0]
            except:
                avg_txn = 0
            st.markdown(f"""
                <div class='kpi-card'>
                    <div class='kpi-label'>Avg Transaction (₹)</div>
                    <div class='kpi-value'>{avg_txn:,.0f}</div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("### Sales by Store")
        fig_store = px.bar(df_store, x="store_name", y="store_sales",
                           text="store_sales", labels={"store_name":"Store","store_sales":"Sales"},
                           title=None)
        fig_store.update_layout(margin=dict(l=0,r=0,t=10,b=0), height=380, paper_bgcolor="rgba(0,0,0,0)")
        fig_store.update_traces(marker_color='#4C8BF5')
        st.plotly_chart(fig_store, use_container_width=True)

        st.markdown("### Daily Sales Trend")
        fig_daily = px.line(df_daily, x="sale_date", y="sales", labels={"sale_date":"Date","sales":"Sales"})
        fig_daily.update_layout(margin=dict(l=0,r=0,t=10,b=0), height=300)
        st.plotly_chart(fig_daily, use_container_width=True)

        with st.expander("Show raw tables"):
            st.dataframe(df_store)
            st.dataframe(df_daily)

# ----------------- PAGE: INVENTORY & ALERTS -----------------
elif page == "Inventory & Alerts":
    st.markdown("<h1 style='font-weight:800'>📦 Inventory Intelligence & Alerts</h1>", unsafe_allow_html=True)

    threshold = st.slider("Low-stock threshold", min_value=5, max_value=200, value=20, key="low_stock_th")
    st.write(f"Current threshold: **{threshold} units**")

    if st.button("Generate Low-Stock Alerts"):
        with st.spinner("Generating alerts..."):
            df_low = generate_low_stock_alerts(threshold)
            if df_low is None or df_low.empty:
                st.success("No low-stock items detected ✅")
            else:
                st.warning("Low-stock items detected:")
                st.dataframe(df_low)

    conn = get_connection()
    if not conn:
        st.error("DB connection failed.")
    else:
        df_inv = pd.read_sql("""
            SELECT i.store_id, s.store_name, i.product_id, p.product_name,
                   i.on_hand_qty, i.on_order_qty
            FROM inventory_snapshots i
            JOIN stores s ON i.store_id = s.store_id
            JOIN products p ON i.product_id = p.product_id
            WHERE i.snapshot_date = (SELECT MAX(snapshot_date) FROM inventory_snapshots)
            ORDER BY s.store_name, p.product_name;
        """, conn)
        conn.close()

        st.markdown("### Latest Inventory Snapshot")
        st.dataframe(df_inv)

        fig_inv = px.bar(df_inv, x="product_name", y="on_hand_qty", color="store_name",
                         labels={"on_hand_qty":"On-hand qty","product_name":"Product"},
                         title="On-hand quantity by product & store")
        fig_inv.update_layout(height=350)
        st.plotly_chart(fig_inv, use_container_width=True)

# ----------------- PAGE: INCIDENTS & HEALTH -----------------
elif page == "Incidents & Store Health":
    st.markdown("<h1 style='font-weight:800'>🚨 Incidents & Store Health</h1>", unsafe_allow_html=True)

    conn = get_connection()
    if not conn:
        st.error("DB connection failed.")
    else:
        df_inc_store = pd.read_sql("""
            SELECT s.store_name,
                   COUNT(*) as total_incidents,
                   AVG(TIMESTAMPDIFF(HOUR, created_at, resolved_at)) as avg_resolution_hours
            FROM incidents i
            JOIN stores s ON i.store_id = s.store_id
            GROUP BY s.store_name;
        """, conn)

        df_recent = pd.read_sql("""
            SELECT i.incident_id, s.store_name, i.created_at, i.resolved_at,
                   i.incident_type, i.severity, i.status
            FROM incidents i
            JOIN stores s ON i.store_id = s.store_id
            ORDER BY i.created_at DESC
            LIMIT 50;
        """, conn)
        conn.close()

        st.markdown("### Store Health Summary")
        st.dataframe(df_inc_store)

        st.markdown("### Recent Incidents (Last 50)")
        st.dataframe(df_recent)

# ----------------- PAGE: DEMAND FORECASTING -----------------
elif page == "Demand Forecasting":
    st.markdown("<h1 style='font-weight:800'>📈 Demand Forecasting (Moving Average)</h1>", unsafe_allow_html=True)

    stores_df = get_store_list()
    products_df = get_product_list()

    if stores_df.empty or products_df.empty:
        st.error("No stores or products found in DB.")
        st.stop()

    store_name = st.selectbox("Select Store", stores_df["store_name"])
    product_name = st.selectbox("Select Product", products_df["product_name"])
    horizon = st.slider("Forecast Horizon (days)", 3, 30, 7)

    store_id = int(stores_df.loc[stores_df["store_name"] == store_name, "store_id"].iloc[0])
    product_id = int(products_df.loc[products_df["product_name"] == product_name, "product_id"].iloc[0])

    if st.button("Run Forecast"):
        with st.spinner("Running forecast..."):
            hist_df, forecast_df = moving_average_forecast(store_id, product_id, window=7, horizon=horizon)

            if hist_df is None or hist_df.empty:
                st.error("Not enough data to forecast for this store/product.")
            else:
                tab_hist, tab_forecast = st.tabs(["📉 Historical Demand", "🔮 Forecast"])
                with tab_hist:
                    st.markdown("**Historical daily demand**")
                    st.plotly_chart(px.line(hist_df, x="sale_date", y="qty", title="Historical Demand"), use_container_width=True)
                with tab_forecast:
                    st.markdown("**Forecasted demand**")
                    st.dataframe(forecast_df)
                    figf = px.line(forecast_df, x="sale_date", y="forecast_qty", title="Forecast")
                    st.plotly_chart(figf, use_container_width=True)

# ----------------- PAGE: CUSTOMER SEGMENTATION -----------------
elif page == "Customer Segmentation":
    st.markdown("<h1 style='font-weight:800'>👥 Customer Segmentation (RFM + KMeans)</h1>", unsafe_allow_html=True)
    st.markdown("Compute customer segments using Recency, Frequency & Monetary value.")

    k = st.slider("Number of segments (K)", min_value=2, max_value=8, value=4)
    run_btn = st.button("Run Segmentation")

    if run_btn:
        with st.spinner("Computing RFM and clustering..."):
            try:
                from backend.ml.customer_segmentation import compute_rfm
                rfm_df, cluster_summary, sil = compute_rfm(k=k)
            except Exception as e:
                st.error(f"Segmentation error: {e}")
                rfm_df = pd.DataFrame()
                cluster_summary = pd.DataFrame()
                sil = None

        if rfm_df is None or rfm_df.empty:
            st.info("No customer data found or segmentation failed.")
        else:
            st.success("Segmentation completed.")
            if sil is not None:
                st.markdown(f"**Silhouette Score:** {sil:.3f}")
            else:
                st.markdown("**Silhouette Score:** N/A")

            st.markdown("### Cluster Summary")
            st.dataframe(cluster_summary)

            # Pie - distribution
            seg_counts = rfm_df.groupby("segment_name")["customer_id"].count().reset_index().rename(columns={"customer_id":"count"})
            fig = px.pie(seg_counts, names="segment_name", values="count", title="Customer Segment Distribution")
            st.plotly_chart(fig, use_container_width=True)

            # Scatter: recency vs monetary (log)
            rfm_df["monetary_log"] = np.log1p(rfm_df["monetary"])
            fig2 = px.scatter(rfm_df, x="recency", y="monetary", color="segment_name",
                              hover_data=["customer_id","frequency","monetary"],
                              labels={"recency":"Recency (days)","monetary":"Monetary (₹)"},
                              title="Recency vs Monetary (colored by segment)")
            st.plotly_chart(fig2, use_container_width=True)

            st.markdown("### Top customers in each segment")
            with st.expander("Show top customers per segment"):
                for seg in sorted(rfm_df["segment"].unique()):
                    name = rfm_df.loc[rfm_df["segment"]==seg, "segment_name"].iloc[0]
                    st.markdown(f"**Segment: {name} (id={seg})**")
                    top = rfm_df[rfm_df["segment"]==seg].sort_values("monetary", ascending=False).head(10)
                    st.dataframe(top[["customer_id","recency","frequency","monetary","segment_name"]])

# ----------------- PAGE: OPS COPILOT (AI) -----------------
elif page == "Ops Copilot (AI)":
    st.markdown("<h1 style='font-weight:800'>🤖 Ops Copilot (AI)</h1>", unsafe_allow_html=True)
    st.markdown("Ask any operations question. Copilot will use recent sales, incidents and inventory context to answer.")

    q = st.text_area("Your question", height=150, placeholder="E.g. Why did sales drop yesterday? Which store needs attention?")

    if st.button("Ask Copilot"):
        if not q.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Analyzing — this may take a few seconds..."):
                try:
                    answer = answer_ops_question(q)
                except Exception as e:
                    answer = f"AI Error: {e}"
                st.markdown("### AI Response")
                st.markdown(answer)

# ----------------- FOOTER -----------------
st.markdown("---")
st.markdown("<div style='display:flex;justify-content:space-between;color:#8892a6;font-size:13px;'>"
            "<div>Retail Ops Intelligence • Demo</div>"
            "<div>Data: synthetic demo • UI: Streamlit + Plotly</div>"
            "</div>", unsafe_allow_html=True)
