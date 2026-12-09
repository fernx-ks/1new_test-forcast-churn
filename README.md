import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Sales & Churn AI", layout="wide")

# ---------- โหลดข้อมูล (cache ไว้ ไม่ต้องอ่านไฟล์ใหม่ทุกครั้งที่กดปุ่ม) ----------
@st.cache_data
def load_data():
    hist = pd.read_csv("sales_history.csv", index_col=0, parse_dates=True)["amount"]
    fc = pd.read_csv("sales_forecast.csv", index_col=0, parse_dates=True)
    wl = pd.read_csv("watchlist.csv")
    return hist, fc, wl

@st.cache_resource
def load_model():
    return joblib.load("churn_model_v1.joblib")

hist, fc, wl = load_data()
bundle = load_model()

page = st.sidebar.radio("เมนู", ["ภาพรวมพยากรณ์ยอดขาย", "ลูกค้าเสี่ยงหาย", "อธิบายโมเดล"])
st.sidebar.caption(f"ข้อมูลถึงวันที่ {bundle['trained_until']}")

# ---------- หน้า 1: พยากรณ์ยอดขาย ----------
if page == "ภาพรวมพยากรณ์ยอดขาย":
    st.title("พยากรณ์ยอดขายรายวัน")
    days = st.slider("แสดงพยากรณ์ล่วงหน้า (วัน)", 3, len(fc), 7)
    f = fc.iloc[:days]
    h = hist.iloc[-60:]  # ยอดจริงย้อนหลัง 60 วัน

    c1, c2, c3 = st.columns(3)
    c1.metric(f"ยอดรวมคาดการณ์ {days} วัน", f"{f['พยากรณ์'].sum():,.0f}")
    c2.metric("ยอดจริง 7 วันล่าสุด", f"{hist.iloc[-7:].sum():,.0f}")
    c3.metric("เฉลี่ยต่อวัน (พยากรณ์)", f"{f['พยากรณ์'].mean():,.0f}")

    fig = go.Figure()
    fig.add_scatter(x=h.index, y=h.values, name="ยอดจริง")
    fig.add_scatter(x=f.index, y=f["สูงสุด"], line=dict(width=0), showlegend=False)
    fig.add_scatter(x=f.index, y=f["ต่ำสุด"], fill="tonexty", line=dict(width=0),
                    name="ช่วงประมาณ 80%")
    fig.add_scatter(x=f.index, y=f["พยากรณ์"], name="พยากรณ์")
    fig.update_layout(height=450, yaxis_title="ยอดขาย")
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(f[["วัน", "พยากรณ์", "ต่ำสุด", "สูงสุด"]], use_container_width=True)
    st.info("พยากรณ์ใช้ Holt-Winters ไม่รวมผลวันหยุดเทศกาล ควรเชื่อถือ 7 วันแรกมากกว่าช่วงหลัง")

# ---------- หน้า 2: ลูกค้าเสี่ยง ----------
elif page == "ลูกค้าเสี่ยงหาย":
    st.title("ลูกค้าประจำที่เสี่ยงหาย")
    wl["เหลืออีก (วัน)"] = (bundle["churn_days"] - wl["recency"]).clip(lower=0)

    top_n = st.slider("จำนวนลูกค้าที่แสดง", 5, len(wl), min(20, len(wl)))
    min_p = st.slider("ความเสี่ยงขั้นต่ำ", 0.30, 0.60, 0.30, 0.01)
    view = wl[wl["churn_prob"] >= min_p].head(top_n)

    st.metric("จำนวนลูกค้าในรายชื่อ", len(view))
    st.dataframe(
        view[["customer", "recency", "เหลืออีก (วัน)", "frequency", "monetary",
              "churn_prob", "value_at_risk"]]
        .rename(columns={"customer": "รหัสลูกค้า", "recency": "ไม่ซื้อมา (วัน)",
                         "frequency": "ซื้อกี่ครั้ง", "monetary": "ยอดสะสม",
                         "churn_prob": "ความเสี่ยง", "value_at_risk": "ดัชนีมูลค่าเสี่ยง"})
        .style.format({"รหัสลูกค้า": "{:.0f}", "ยอดสะสม": "{:,.0f}",
                       "ความเสี่ยง": "{:.2f}", "ดัชนีมูลค่าเสี่ยง": "{:,.0f}"}),
        use_container_width=True)
    st.download_button("ดาวน์โหลดเป็น CSV", view.to_csv(index=False).encode("utf-8-sig"),
                       "watchlist.csv", "text/csv")
    st.caption("ความเสี่ยงใช้เรียงลำดับความสำคัญ ไม่ใช่เปอร์เซ็นต์ที่แม่นยำ")

# ---------- หน้า 3: อธิบายโมเดล ----------
else:
    st.title("อธิบายโมเดล")
    imp = pd.Series(bundle["model"].feature_importances_, index=bundle["features"])
    st.subheader("ฟีเจอร์ที่โมเดล churn ใช้มากที่สุด")
    st.bar_chart(imp.sort_values())

    st.subheader("ผล Backtest ยอดขาย (WAPE เฉลี่ย 4 ช่วง)")
    st.table(pd.DataFrame({"โมเดล": ["XGBoost", "Holt-Winters", "Seasonal Naive"],
                           "WAPE %": [30.0, 32.6, 35.9]}))
    st.subheader("ผลโมเดล Churn (ชุดทดสอบ)")
    st.table(pd.DataFrame({"โมเดล": ["Random Forest", "XGBoost", "Logistic Regression"],
                           "AUC": [0.803, 0.800, 0.790]}))
    st.warning("ข้อมูลตัวอย่างคือ Online Retail II (UK) ใช้พิสูจน์แนวคิด "
               "เมื่อเชื่อม POS จริงต้องเทรนใหม่ด้วยข้อมูลของบริษัท")
