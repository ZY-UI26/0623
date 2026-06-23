import streamlit as st
import pandas as pd
import os
from incremental_updater import IncrementalUpdater

# ==================== CONFIGURATION ====================
MODEL_DIR = "models"
HISTORY_CS = "data/history_cs.xlsx"
HISTORY_FS = "data/history_fs.xlsx"
HISTORY_SS = "data/history_ss.xlsx"

BUFFER_SIZE = 200
UPDATE_THRESHOLD = 50
LEARNING_RATE = 0.03
ITERATIONS = 100
CAT_FEATURES = []

FEATURE_NAMES = [
    'Day', 'Cement', 'Water', 'Gravel', 'Sand', 'SCM',
    'CNTs', 'CN', 'SiO2', 'PVA', 'TS(PVA)', 'L/D(PVA)',
    'SF', 'TS(SF)', 'L/D(SF)', 'SP'
]

# ==================== LOAD UPDATERS ====================
@st.cache_resource
def load_updaters():
    cs_updater = IncrementalUpdater(
        model_path=os.path.join(MODEL_DIR, "cs_model.cbm"),
        buffer_size=BUFFER_SIZE,
        update_threshold=UPDATE_THRESHOLD,
        history_db_path=HISTORY_CS,
        cat_features=CAT_FEATURES,
        learning_rate=LEARNING_RATE,
        iterations=ITERATIONS
    )
    fs_updater = IncrementalUpdater(
        model_path=os.path.join(MODEL_DIR, "fs_model.cbm"),
        buffer_size=BUFFER_SIZE,
        update_threshold=UPDATE_THRESHOLD,
        history_db_path=HISTORY_FS,
        cat_features=CAT_FEATURES,
        learning_rate=LEARNING_RATE,
        iterations=ITERATIONS
    )
    ss_updater = IncrementalUpdater(
        model_path=os.path.join(MODEL_DIR, "ss_model.cbm"),
        buffer_size=BUFFER_SIZE,
        update_threshold=UPDATE_THRESHOLD,
        history_db_path=HISTORY_SS,
        cat_features=CAT_FEATURES,
        learning_rate=LEARNING_RATE,
        iterations=ITERATIONS
    )
    return cs_updater, fs_updater, ss_updater

# ==================== PAGE LAYOUT ====================
st.set_page_config(
    page_title="Multi-Scale Fiber Reinforced Concrete Strength Prediction & Incremental Learning",
    layout="wide"
)

# 主标题 + 副标题（另起一行，加括号，黑色，字号稍大）
st.markdown("""
# 🧪 Multi-Scale Fiber Reinforced Concrete Strength Prediction System
<h5 style='margin-top: -8px; font-weight: normal; color: #000000;'>(with Incremental Learning)</h5>
""", unsafe_allow_html=True)

cs_updater, fs_updater, ss_updater = load_updaters()

# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("📊 System Status")
    st.write(f"**Buffer Size**: {BUFFER_SIZE}")
    st.write(f"**Update Threshold**: {UPDATE_THRESHOLD}")
    st.write(f"**Current Buffer Records**: {len(cs_updater.buffer)}")
    
    st.divider()
    st.write("**Historical Data Totals**")
    if cs_updater.history_df is not None:
        st.write(f"- Compressive (CS): {len(cs_updater.history_df)} records")
    else:
        st.write("- Compressive (CS): Not loaded")
    
    if fs_updater.history_df is not None:
        st.write(f"- Flexural (FS): {len(fs_updater.history_df)} records")
    else:
        st.write("- Flexural (FS): Not loaded")
    
    if ss_updater.history_df is not None:
        st.write(f"- Splitting (SS): {len(ss_updater.history_df)} records")
    else:
        st.write("- Splitting (SS): Not loaded")
    
    st.divider()
    st.write("**Model Paths**")
    st.write(f"- Compressive: {cs_updater.model_path}")
    st.write(f"- Flexural: {fs_updater.model_path}")
    st.write(f"- Splitting: {ss_updater.model_path}")

# ==================== MAIN TABS ====================
tab1, tab2, tab3 = st.tabs(["📈 Prediction", "📥 Add New Data", "📚 Historical Data"])

# ---------- Tab 1: Prediction ----------
with tab1:
    st.header("🔮 Input Features for Strength Prediction")
    with st.form("predict_form"):
        cols = st.columns(4)
        inputs = {}
        for i, f in enumerate(FEATURE_NAMES):
            inputs[f] = cols[i % 4].number_input(f, value=0.0, step=0.1, format="%.2f")
        predict_btn = st.form_submit_button("🚀 Predict Strengths", type="primary", use_container_width=True)
    
    if predict_btn:
        X_new = pd.DataFrame([inputs])
        try:
            cs_pred = cs_updater.predict(X_new)[0]
            fs_pred = fs_updater.predict(X_new)[0]
            ss_pred = ss_updater.predict(X_new)[0]
            st.success("✅ Prediction Complete!")
            col3, col4, col5 = st.columns(3)
            col3.metric("Compressive Strength (MPa)", f"{cs_pred:.2f}")
            col4.metric("Flexural Strength (MPa)", f"{fs_pred:.2f}")
            col5.metric("Splitting Tensile (MPa)", f"{ss_pred:.2f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ---------- Tab 2: Add New Data ----------
with tab2:
    st.header("➕ Add New Sample")
    
    st.info("""
    📝 **Instructions**: Enter the feature values and **only fill in the strengths you have measured**.  
    Leave **0** for unmeasured strengths — the system will only update the corresponding model(s).
    """)
    
    with st.form("add_data_form"):
        cols = st.columns(4)
        new_inputs = {}
        for i, f in enumerate(FEATURE_NAMES):
            new_inputs[f] = cols[i % 4].number_input(f, value=0.0, step=0.1, format="%.2f", key=f"new_{f}")
        
        st.subheader("Measured Strengths")
        c1, c2, c3 = st.columns(3)
        cs_actual = c1.number_input("Compressive Strength (CS)", value=0.0, step=0.1, format="%.2f")
        fs_actual = c2.number_input("Flexural Strength (FS)", value=0.0, step=0.1, format="%.2f")
        ss_actual = c3.number_input("Splitting Tensile (SS)", value=0.0, step=0.1, format="%.2f")
        
        submitted = st.form_submit_button("📥 Add & Trigger Update", type="primary", use_container_width=True)
    
    if submitted:
        new_row_dict = {**new_inputs, 'CS': cs_actual, 'FS': fs_actual, 'SS': ss_actual}
        new_row = pd.DataFrame([new_row_dict])
        
        submitted_targets = []
        
        try:
            if cs_actual > 0:
                cs_updater.add_data(new_row, target_col='CS')
                cs_updater.save_history(HISTORY_CS)
                submitted_targets.append("CS")
            
            if fs_actual > 0:
                fs_updater.add_data(new_row, target_col='FS')
                fs_updater.save_history(HISTORY_FS)
                submitted_targets.append("FS")
            
            if ss_actual > 0:
                ss_updater.add_data(new_row, target_col='SS')
                ss_updater.save_history(HISTORY_SS)
                submitted_targets.append("SS")
            
            if submitted_targets:
                st.success(f"✅ Data added successfully for: {', '.join(submitted_targets)}")
                st.info(f"Current buffer: {len(cs_updater.buffer)} records (CS)")
                if len(submitted_targets) < 3:
                    st.info("💡 Only measured strengths were submitted. Unmeasured strengths (0) were ignored.")
            else:
                st.warning("⚠️ No strength data entered. Please enter at least one measured strength (> 0).")
                
        except Exception as e:
            st.error(f"Failed to add data: {e}")

# ---------- Tab 3: Historical Data ----------
with tab3:
    st.header("📚 Historical Data Viewer")
    
    option = st.selectbox(
        "Select target to view",
        ["Compressive Strength (CS)", "Flexural Strength (FS)", "Splitting Tensile (SS)"]
    )
    
    if option == "Compressive Strength (CS)":
        df = cs_updater.history_df
        label = "CS"
    elif option == "Flexural Strength (FS)":
        df = fs_updater.history_df
        label = "FS"
    else:
        df = ss_updater.history_df
        label = "SS"
    
    if df is not None:
        st.dataframe(df, use_container_width=True)
        st.caption(f"Total: {len(df)} records ({label})")
        if st.button("🔄 Refresh Data"):
            st.rerun()
    else:
        st.warning(f"Historical data for {label} not found. Please check file path.")

st.divider()
st.caption("💡 Incremental update logs are output to the console (terminal). Check there for detailed training progress.")