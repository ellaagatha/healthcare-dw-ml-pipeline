import streamlit as st
import sqlite3
import pandas as pd
import plotly.express as px
import joblib
import os

# Page Configuration
st.set_page_config(
    page_title="Healthcare Data Warehouse & Outcome Analytics",
    page_icon="🏥",
    layout="wide"
)

DB_PATH = os.path.join("data", "processed", "dw_patient_outcome.db")
MODEL_PATH = "model_readmission.pkl"

@st.cache_data
def load_data():
    if not os.path.exists(DB_PATH):
        return None
    conn = sqlite3.connect(DB_PATH)
    query = """
    SELECT
        f.fact_key,
        f.patient_length_of_stay,
        f.patient_waittime,
        f.patient_sat_score,
        f.bed_occupancy_rate,
        f.is_readmitted,
        f.discharge_status,
        p.gender,
        p.age,
        p.race,
        h.ward,
        h.hospital_name,
        d.disease_name,
        d.referral_department,
        t.year,
        t.month_name
    FROM fact_patient_outcome f
    LEFT JOIN dim_patient p ON f.dim_patient_key = p.dim_patient_key
    LEFT JOIN dim_hospital h ON f.dim_hospital_key = h.dim_hospital_key
    LEFT JOIN dim_diagnosis d ON f.dim_diagnosis_key = d.dim_diagnosis_key
    LEFT JOIN dim_time t ON f.dim_time_admission_key = t.dim_time_key
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

st.title("🏥 Healthcare Data Warehouse & Patient Outcome Analytics")
st.markdown(
    "Interactive analytics dashboard and patient *readmission* risk prediction powered by a **Star Schema** Data Warehouse."
)

df = load_data()

if df is None:
    st.error(
        f"Database `{DB_PATH}` not found. Please run `python etl.py` first "
        "to build the Data Warehouse from the raw dataset in `data/raw/`."
    )
    st.stop()

# Sidebar Filters
st.sidebar.header("Data Warehouse Filters")
selected_years = st.sidebar.multiselect(
    "Select Year:",
    options=sorted(df["year"].dropna().unique()),
    default=sorted(df["year"].dropna().unique())
)
selected_wards = st.sidebar.multiselect(
    "Select Ward:",
    options=sorted(df["ward"].dropna().unique()),
    default=sorted(df["ward"].dropna().unique())
)

df_filtered = df[df["year"].isin(selected_years) & df["ward"].isin(selected_wards)]

# Main Navigation Tabs
tab1, tab2 = st.tabs(["📊 Executive Dashboard (BI)", "🤖 Readmission Risk Predictor (ML)"])

with tab1:
    # KPI Metrics
    col1, col2, col3, col4 = st.columns(4)
    total_patients = len(df_filtered)
    pct_readmission = (df_filtered["is_readmitted"].mean() * 100) if total_patients > 0 else 0
    avg_los = df_filtered["patient_length_of_stay"].mean() if total_patients > 0 else 0
    avg_occ = df_filtered["bed_occupancy_rate"].mean() if total_patients > 0 else 0

    col1.metric("Total Patients", f"{total_patients:,}")
    col2.metric("Readmission Rate", f"{pct_readmission:.2f}%")
    col3.metric("Avg. Length of Stay", f"{avg_los:.1f} Days")
    col4.metric("Avg. Bed Occupancy", f"{avg_occ:.1f}%")

    st.divider()

    # Visualization Row 1
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Patient Discharge Status Distribution")
        status_df = df_filtered["discharge_status"].value_counts().reset_index()
        status_df.columns = ["Discharge Status", "Patient Count"]
        fig_status = px.bar(
            status_df, x="Discharge Status", y="Patient Count", color="Discharge Status",
            text_auto=True, color_discrete_sequence=["#2E7D32", "#C62828", "#2E6DA4"]
        )
        fig_status.update_layout(showlegend=False)
        st.plotly_chart(fig_status, use_container_width=True)

    with c2:
        st.subheader("Patient Readmission Proportion")
        readm_df = df_filtered["is_readmitted"].map({1: "Readmitted", 0: "Not Readmitted"}).value_counts().reset_index()
        readm_df.columns = ["Status", "Count"]
        fig_pie = px.pie(
            readm_df, names="Status", values="Count", hole=0.35,
            color="Status", color_discrete_map={"Not Readmitted": "#2E7D32", "Readmitted": "#C62828"}
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Visualization Row 2
    c3, c4 = st.columns(2)

    with c3:
        st.subheader("Top 8 Diseases by Readmission Rate (%)")
        disease_df = (
            df_filtered.groupby("disease_name")
            .agg(total_cases=("fact_key", "count"), total_readmissions=("is_readmitted", "sum"))
            .reset_index()
        )
        disease_df["pct_readmission"] = (disease_df["total_readmissions"] / disease_df["total_cases"]) * 100
        top8_disease = disease_df.sort_values("pct_readmission", ascending=False).head(8)

        fig_disease = px.bar(
            top8_disease.sort_values("pct_readmission", ascending=True),
            x="pct_readmission", y="disease_name", orientation="h",
            text=top8_disease.sort_values("pct_readmission", ascending=True)["pct_readmission"].round(2).astype(str) + "%",
            labels={"pct_readmission": "Readmission Rate (%)", "disease_name": "Disease"},
            color_discrete_sequence=["#2E6DA4"]
        )
        st.plotly_chart(fig_disease, use_container_width=True)

    with c4:
        st.subheader("Annual Patient Outcome Trends")
        trend_df = (
            df_filtered.groupby(["year", "discharge_status"])
            .size()
            .reset_index(name="Patient Count")
        )
        fig_trend = px.line(
            trend_df, x="year", y="Patient Count", color="discharge_status", markers=True,
            labels={"year": "Year", "discharge_status": "Discharge Status"},
            color_discrete_map={"Recovered": "#2E7D32", "Transferred": "#2E6DA4", "Deceased": "#C62828"}
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    # Visualization Row 3
    st.subheader("Patient Outcomes by Referral Department")
    dept_df = (
        df_filtered.groupby(["referral_department", "discharge_status"])
        .size()
        .reset_index(name="Patient Count")
    )
    fig_dept = px.bar(
        dept_df, x="referral_department", y="Patient Count", color="discharge_status",
        barmode="group",
        labels={"referral_department": "Referral Department", "discharge_status": "Discharge Status"},
        color_discrete_map={"Recovered": "#2E7D32", "Transferred": "#2E6DA4", "Deceased": "#C62828"}
    )
    st.plotly_chart(fig_dept, use_container_width=True)

with tab2:
    st.subheader("Patient Readmission Risk Simulation")
    st.markdown(
        "This module uses a **Random Forest** classifier trained on joined fact and dimension tables from the Data Warehouse."
    )

    artifact = load_model()
    if artifact is None:
        st.warning(
            f"Model `{MODEL_PATH}` not found. Please run `python train_model.py` first."
        )
    else:
        pipeline = artifact["pipeline"]
        cats = artifact["categories"]

        with st.form("prediction_form"):
            f1, f2, f3 = st.columns(3)
            with f1:
                age = st.number_input("Patient Age (Years)", min_value=0, max_value=110, value=45)
                gender = st.selectbox("Gender", cats["gender"])
                ward = st.selectbox("Hospital Ward", cats["ward"])
            with f2:
                disease = st.selectbox("Disease Diagnosis", cats["disease_name"])
                dept = st.selectbox("Referral Department", cats["referral_department"])
                los = st.slider("Length of Stay (Days)", 1, 30, 15)
            with f3:
                waittime = st.slider("Service Wait Time (Minutes)", 10, 180, 65)
                sat_score = st.slider("Patient Satisfaction Score", 100, 1600, 850)
                occupancy = st.slider("Bed Occupancy Rate (%)", 0.0, 200.0, 80.0)

            submitted = st.form_submit_button("Predict Readmission Risk")

        if submitted:
            input_data = pd.DataFrame([{
                "age": age,
                "gender": gender,
                "ward": ward,
                "disease_name": disease,
                "referral_department": dept,
                "patient_length_of_stay": los,
                "patient_waittime": waittime,
                "patient_sat_score": sat_score,
                "bed_occupancy_rate": occupancy
            }])

            prob = pipeline.predict_proba(input_data)[0][1]
            pred = pipeline.predict(input_data)[0]

            st.divider()
            if pred == 1:
                st.error(f"⚠️ **High Readmission Risk** (Probability: **{prob:.1%}**)")
                st.write("Recommendation: Patient requires intensive post-discharge monitoring and early follow-up scheduling.")
            else:
                st.success(f"✅ **Low Readmission Risk** (Probability: **{prob:.1%}**)")
                st.write("Recommendation: Patient may be discharged following standard clinical protocols.")
