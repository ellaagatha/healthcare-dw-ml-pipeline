# 🏥 Healthcare Data Warehouse & Patient Outcome Analytics

This project implements an end-to-end data pipeline covering **ETL (Extract, Transform, Load)**, **Star Schema** dimensional modeling in SQLite, an **Interactive Analytics Dashboard**, and **Machine Learning-based Patient Readmission Risk Prediction** built with Streamlit.

> **Methodological Note:** The dataset used in this project is a synthetic healthcare dataset sourced from Kaggle. Consequently, outcome distributions (such as *Recovered*, *Transferred*, and *Deceased*) appear relatively uniform. The primary focus of this portfolio project is demonstrating clean Data Warehouse architecture, modular ETL engineering, and downstream analytical/predictive integration.

---

## 🏗️ System Architecture

1. **Extract (`etl.ipynb`)**: Extracts raw clinical and operational data from `data/raw/Healthcare Data Analysis for Readmission.csv`.
2. **Transform (`etl.ipynb`)**: Performs data cleansing (multi-format date parsing, deduplication), categorical attribute standardization, and feature engineering (`bed_occupancy_rate`, `outcome_code`, `is_readmitted`).
3. **Load & Dimensional Modeling (`etl.ipynb`)**: Populates a **Star Schema** database at `data/processed/dw_patient_outcome.db` consisting of:
   - **Fact Table**: `fact_patient_outcome`
   - **Dimension Tables**: `dim_patient`, `dim_hospital`, `dim_doctor`, `dim_diagnosis`, and `dim_time`
4. **Predictive Modeling (`train_readmission_model.ipynb`)**: Queries integrated data via SQL `JOIN` operations across fact and dimension tables in `data/processed/` to train a **Random Forest** classifier for readmission risk prediction.
5. **Interactive Web App (`app.py`)**: Delivers executive KPIs, interactive Plotly visualizations, and real-time ML inference within a unified Streamlit interface.

---

## 📂 Repository Structure

```text
├── data/
│   ├── raw/
│   │   └── Healthcare Data Analysis for Readmission.csv  # Raw dataset (ETL input)
│   └── processed/
│       └── dw_patient_outcome.db                         # Processed Data Warehouse (SQLite Star Schema)
├── etl.ipynb                    # ETL pipeline and Star Schema builder (Jupyter Notebook)
├── train_readmission_model.ipynb # Machine Learning training notebook for readmission prediction
├── app.py                       # Interactive Streamlit dashboard & ML inference app
├── model_readmission.pkl        # Saved ML model artifact & metadata (generated after training)
├── requirements.txt             # Python dependencies
└── README.md                    # Main project documentation
```

---

## 🚀 Getting Started Locally

1. **Clone the repository and navigate to the project directory:**
   ```bash
   git clone <your-repository-url>
   cd <repository-folder-name>
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare the raw dataset:**
   Place `Healthcare Data Analysis for Readmission.csv` inside the `data/raw/` directory.

4. **Run the ETL Pipeline to build the Data Warehouse:**
   Open and run all cells in etl.ipynb (using Jupyter Notebook, JupyterLab, or VS Code).
   Or execute via terminal:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace etl.ipynb
   ```
   *Output: Generates `data/processed/dw_patient_outcome.db`.*

5. **Train the Machine Learning Model:**
   Open and run all cells in train_readmission_model.ipynb.
   Or execute via terminal:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace train_readmission_model.ipynb
   ```
   *Output: Saves the trained model artifact as `model_readmission.pkl`.*

6. **Launch the Interactive Streamlit App:**
   ```bash
   streamlit run app.py
   ```
