import joblib
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Prediksi Kelulusan",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load pipeline + metadata
@st.cache_resource
def load_assets():
    pipeline_path = "Models/pipeline_kelulusan.pkl"
    meta_path = "Models/meta_kelulusan.pkl"

    try:
        pipeline = joblib.load(pipeline_path)
        meta = joblib.load(meta_path)
        return pipeline, meta
    except Exception as e:
        st.error(f"Gagal memuat model. Error: {e}")
        st.stop()

pipeline, meta_raw = load_assets()

def normalize_meta(meta_dict: dict):
    if "all_num_cols" in meta_dict:
        return {
            "key_num": meta_dict["key_num_features"],
            "key_cat": meta_dict["key_cat_features"],
            "all_num": meta_dict["all_num_cols"],
            "all_cat": meta_dict["all_cat_cols"],
            "num_defaults": meta_dict["num_defaults"],
            "cat_defaults": meta_dict["cat_defaults"],
            "cat_options": meta_dict.get("cat_options", {}),
        }
    return {}

M = normalize_meta(meta_raw)

# Input dataframe
def build_input_df(user_inputs: dict, meta_norm: dict) -> pd.DataFrame:
    row = {}
    for c in meta_norm["all_num"]:
        row[c] = float(user_inputs.get(c, meta_norm["num_defaults"].get(c, 0.0)))
    for c in meta_norm["all_cat"]:
        row[c] = str(user_inputs.get(c, meta_norm["cat_defaults"].get(c, "")))
    return pd.DataFrame([row])

# Feature Importance
def get_feature_importance_from_pipeline(pipeline_obj, top_n=15) -> pd.DataFrame:
    try:
        model = pipeline_obj.named_steps.get("model", None)
        pre = pipeline_obj.named_steps.get("preprocess", None)
        if model is None or pre is None: return pd.DataFrame()

        coef = model.coef_.ravel()
        try:
            feature_names = pre.get_feature_names_out()
        except Exception:
            feature_names = [f"feature_{i}" for i in range(len(coef))]

        min_len = min(len(feature_names), len(coef))
        df = pd.DataFrame({
            "feature": feature_names[:min_len],
            "coef": coef[:min_len],
            "abs_coef": np.abs(coef[:min_len]),
            "odds_ratio": np.exp(coef[:min_len])
        }).sort_values("abs_coef", ascending=False).head(top_n)
        return df
    except Exception: return pd.DataFrame()

# Top Contributions
def get_top_contributions(pipeline_obj, input_df: pd.DataFrame, top_n=10):
    try:
        pre = pipeline_obj.named_steps["preprocess"]
        model = pipeline_obj.named_steps["model"]
        X = pre.transform(input_df)
        if hasattr(X, "toarray"): X = X.toarray()
        coef = model.coef_.ravel()
        contrib = (X[0] * coef)
        try:
            names = pre.get_feature_names_out()
        except Exception:
            names = np.array([f"feature_{i}" for i in range(len(coef))])

        df = pd.DataFrame({"feature": names, "contrib": contrib})
        df["abs"] = np.abs(df["contrib"])
        df = df.sort_values("abs", ascending=False).head(top_n)
        df["arah"] = np.where(df["contrib"] >= 0, "Positif (Naik)", "Negatif (Turun)")
        return df[["feature", "contrib", "arah"]]
    except Exception: return pd.DataFrame()

# Sidebar
def pretty(col):
    return col.replace("_", " ").title()

st.sidebar.header("Input Data Siswa")
st.sidebar.info("Silakan isi semua parameter di bawah ini untuk hasil prediksi yang akurat.")

with st.sidebar.expander("Pengaturan Lanjutan"):
    threshold = st.slider("Ambang Batas Kelulusan", 0.30, 0.90, 0.70, 0.01)
    show_what_if = st.toggle("Aktifkan What-If Analysis", value=True)

user_inputs = {}

with st.sidebar.form("input_form"):

    st.markdown("### Data Numerik")
    for col in M["all_num"]:
        default_val = float(M["num_defaults"].get(col, 0.0))
        step_val = 0.5 if "hours" in col or "score" in col else 1.0

        user_inputs[col] = st.number_input(
            pretty(col),
            value=default_val,
            step=step_val
        )

    st.divider()

    st.markdown("### Data Kategori")
    for col in M["all_cat"]:
        options = M["cat_options"].get(col, [])
        if not options:
            options = [str(M["cat_defaults"].get(col, ""))]

        default_val = str(M["cat_defaults"].get(col, options[0] if options else ""))
        idx = options.index(default_val) if default_val in options else 0

        user_inputs[col] = st.selectbox(
            pretty(col),
            options=options,
            index=idx
        )

    st.markdown("---")
    submitted = st.form_submit_button("Hitung Prediksi", type="primary")

# Main Layout
st.title("Dashboard Prediksi Kelulusan")
st.markdown("Aplikasi ini menggunakan **Logistic Regression** untuk memprediksi potensi kelulusan siswa.")

tab1, tab2, tab3 = st.tabs(["Hasil Prediksi", "Faktor Penentu", "Informasi Model"])

# Tab 1
with tab1:
    input_df = build_input_df(user_inputs, M)

    if "pred" not in st.session_state:
        st.session_state.pred = None
        st.session_state.prob = None

    if submitted:
        try:
            prob = float(pipeline.predict_proba(input_df)[:, 1][0])
            pred = int(prob >= threshold)
            st.session_state.pred = pred
            st.session_state.prob = prob
        except Exception as e:
            st.error(f"Terjadi error: {e}")

    prob = st.session_state.prob if st.session_state.prob is not None else 0.0
    pred = st.session_state.pred

    # KPI
    col_kpi1, col_kpi2, col_kpi3 = st.columns(3)

    with col_kpi1:
        st.metric("Probabilitas Lulus", f"{prob*100:.1f}%", f"{(prob - threshold)*100:+.1f}% (vs Ambang)")

    with col_kpi2:
        status_label = "LULUS" if pred == 1 else "BERISIKO GAGAL"
        st.metric("Status Prediksi", status_label)

    with col_kpi3:
        st.metric("Ambang Batas", f"{threshold*100:.0f}%")

    st.divider()

    col_res_left, col_res_right = st.columns([1.5, 1])

    with col_res_left:
        if st.session_state.pred is not None:
            if pred == 1:
                st.success("### Siswa diprediksi LULUS")
                st.write("Profil siswa menunjukkan performa yang baik.")
            else:
                st.error("### Peringatan: Siswa Berisiko GAGAL")
                st.write("Diperlukan intervensi segera pada jam belajar atau kehadiran.")

            st.markdown("#### Kontribusi Fitur (Personal)")
            st.caption("Faktor-faktor di bawah ini adalah yang paling mempengaruhi skor siswa ini:")

            contrib_df = get_top_contributions(pipeline, input_df, top_n=10)
            if not contrib_df.empty:
                st.dataframe(contrib_df, use_container_width=True, hide_index=True)

        else:
            st.info("Silakan isi data di Sidebar")

        with st.expander("Lihat Data Input"):
            st.dataframe(input_df, use_container_width=True)

    with col_res_right:
        st.subheader("Visualisasi Probabilitas")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%"},
            title={"text": "Peluang Lulus"},
            gauge={
                "axis": {"range": [0, 100]},
                "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75, "value": threshold * 100},
            }
        ))
        fig.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        # What-If
        if show_what_if and submitted:
            st.markdown("#### Simulasi Sederhana")
            var_sim = st.selectbox("Coba ubah variabel:", M["all_num"], index=0)

            base = input_df.copy()
            center = float(base[var_sim].iloc[0])
            xs = np.linspace(max(0, center - 5), center + 5, 40)

            probs_sim = []
            for v in xs:
                tmp = base.copy()
                tmp[var_sim] = v
                try:
                    p = float(pipeline.predict_proba(tmp)[:, 1][0])
                except:
                    p = np.nan
                probs_sim.append(p)

            fig_w = px.line(x=xs, y=probs_sim, labels={'x': pretty(var_sim), 'y': 'Peluang Lulus'})
            fig_w.add_vline(x=center, line_dash="dash", line_color="red", annotation_text="Saat Ini")
            fig_w.update_layout(height=250, margin=dict(l=20, r=20, t=10, b=20))
            st.plotly_chart(fig_w, use_container_width=True)

# Tab 2
with tab2:
    st.subheader("Analisis Koefisien Model (Global)")
    st.write("Grafik ini menunjukkan variabel mana yang secara umum paling penting menurut model.")

    imp = get_feature_importance_from_pipeline(pipeline, top_n=20)
    if not imp.empty:
        fig2 = px.bar(imp.sort_values("coef"), x="coef", y="feature", orientation="h",
                      color="coef", color_continuous_scale="RdBu")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("Feature importance tidak tersedia.")

# Tab 3
with tab3:
    st.json(M["cat_options"])