
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CYBERGUARD | Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "decision_tree.pkl"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.pkl"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
FINAL_COMPARISON_PATH = REPORTS_DIR / "final_model_comparison.csv"

# ============================================================
# 3. NSL-KDD FEATURE NAMES
# ============================================================

ALL_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]

FEATURE_COLUMNS = ALL_COLUMNS[:41]

# ============================================================
# 4. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at top right, #102b50 0%, transparent 35%),
        linear-gradient(135deg, #07111f, #0b1728 55%, #07111f);
    color: #e8f1ff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071426, #0b1c32);
    border-right: 1px solid #183b60;
}

[data-testid="stSidebar"] * {
    color: #dceaff;
}

.main-title {
    font-size: 38px;
    font-weight: 850;
    color: #42baff;
    letter-spacing: 1px;
    margin-bottom: 4px;
}

.subtitle {
    color: #9db8d8;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #42baff;
    font-size: 23px;
    font-weight: 750;
    margin-top: 22px;
    margin-bottom: 15px;
}

.info-card {
    background: linear-gradient(145deg, #10243b, #0c1b2e);
    border: 1px solid #1e4267;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 16px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.18);
}

.metric-card {
    background: linear-gradient(145deg, #102a47, #0d1d32);
    border: 1px solid #1d5684;
    border-radius: 13px;
    padding: 18px;
    text-align: center;
}

.metric-value {
    font-size: 29px;
    font-weight: 800;
    color: #42baff;
}

.metric-label {
    color: #a9c1dc;
    font-size: 13px;
    margin-top: 5px;
}

.info-text {
    color: #c4d5e9;
    font-size: 14px;
    line-height: 1.8;
}

.small-label {
    color: #42baff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.status-dot {
    color: #35df9a;
    font-weight: bold;
}

div.stButton > button {
    background: linear-gradient(90deg, #0879c9, #19a9ee);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1599ed, #42baff);
    color: white;
    border: none;
}

.stDownloadButton > button {
    background: #123b5e;
    color: white;
    border: 1px solid #267ab2;
    border-radius: 8px;
}

hr {
    border-color: #24415f;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def section_heading(title):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def info_card(title, description):
    st.markdown(f"""
    <div class="info-card">
        <div style="font-size:18px;font-weight:750;color:#42baff;">
            {title}
        </div>
        <div class="info-text" style="margin-top:10px;">
            {description}
        </div>
    </div>
    """, unsafe_allow_html=True)


def load_csv_if_available(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def show_project_credits():

    section_heading("Project Credits")

    with st.container(border=True):

        st.caption("DEVELOPED BY")
        st.markdown("## Suraj Kumar")
        st.write("B.Tech CSE (Data Science)")
        st.write("Government Engineering College Munger")

        st.divider()

        st.caption("INTERNSHIP INSTITUTION")
        st.markdown("### MNNIT Allahabad")
        st.write(
            "Motilal Nehru National Institute of Technology Allahabad"
        )

        st.divider()

        st.caption("MENTOR / SUPERVISOR")
        st.markdown("### Dr. Indu Dohre")

        st.divider()

        st.caption("PROJECT TYPE")
        st.write("7th Semester Online Internship Project")

# ============================================================
# 6. LOAD MODEL AND PREPROCESSOR
# ============================================================

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found: {PREPROCESSOR_PATH}"
        )

    loaded_model = joblib.load(MODEL_PATH)
    loaded_preprocessor = joblib.load(PREPROCESSOR_PATH)

    return loaded_model, loaded_preprocessor


try:
    model, preprocessor = load_artifacts()
    artifacts_loaded = True
    load_error = None

except Exception as error:
    model = None
    preprocessor = None
    artifacts_loaded = False
    load_error = str(error)


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center;padding:15px 0 20px;">
        <div style="font-size:42px;">🛡️</div>
        <div style="font-size:24px;font-weight:900;color:#42baff;">
            CYBERGUARD
        </div>
        <div style="font-size:11px;color:#91aac7;letter-spacing:2px;">
            INTRUSION DETECTION SYSTEM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Select Page",
        [
            "Overview",
            "Project Journey",
            "Model Analytics",
            "Threat Detection",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    if artifacts_loaded:
        st.markdown("""
        <div class="info-card">
            <span class="status-dot">●</span> Model Loaded
            <br>
            <span style="color:#9db8d8;font-size:12px;">
                Decision Tree Classifier
            </span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error("Model files not loaded")

    st.markdown("""
    <div style="font-size:11px;color:#829bb8;text-align:center;">
        7th Semester Online Internship Project
        <br><br>
        Developed by Suraj Kumar
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown(
        '<div class="main-title">CYBERGUARD</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Machine Learning Framework for Intrusion Detection in Cyber Networks'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <div class="small-label">PROJECT OVERVIEW</div>
        <h2 style="color:#ffffff;margin-top:8px;">
            Intelligent Network Threat Detection
        </h2>
        <div class="info-text">
            This project uses machine learning techniques to classify
            network traffic as normal or potentially malicious.
            It uses the NSL-KDD dataset and a trained Decision Tree
            classification model to identify suspicious network activity.
        </div>
    </div>
    """, unsafe_allow_html=True)

    section_heading("Dataset Statistics")

    cols = st.columns(4)

    with cols[0]:
        metric_card("Training Records", "125,973")

    with cols[1]:
        metric_card("Testing Records", "22,544")

    with cols[2]:
        metric_card("Input Features", "41")

    with cols[3]:
        metric_card("Classification", "Binary")

    section_heading("How the System Works")

    workflow_cols = st.columns(4)

    workflow = [
        ("01", "Dataset", "NSL-KDD network traffic data"),
        ("02", "Preprocessing", "Scaling and categorical encoding"),
        ("03", "Machine Learning", "Decision Tree classification"),
        ("04", "Prediction", "Normal or attack traffic")
    ]

    for col, item in zip(workflow_cols, workflow):
        with col:
            info_card(
                f"{item[0]} | {item[1]}",
                item[2]
            )

    section_heading("Detection Categories")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="info-card">
            <div style="font-size:22px;color:#35df9a;font-weight:800;">
                NORMAL TRAFFIC
            </div>
            <div class="info-text">
                Network activity classified by the model as normal
                based on the input features.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="info-card">
            <div style="font-size:22px;color:#ff6b7a;font-weight:800;">
                ATTACK TRAFFIC
            </div>
            <div class="info-text">
                Network activity classified by the model as an attack.
                Further investigation may be required.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.caption(
        "This dashboard predicts from NSL-KDD-style feature data. "
        "It is not a live network monitoring system."
    )
    show_project_credits()


# ============================================================
# PAGE 2: PROJECT JOURNEY
# ============================================================

elif page == "Project Journey":

    st.markdown(
        '<div class="main-title">PROJECT JOURNEY</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'How the project was planned, developed, trained and presented'
        '</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # PROJECT DEVELOPER
    # --------------------------------------------------------

    section_heading("Project Developer")

    with st.container(border=True):

        st.markdown("## Suraj Kumar")

        st.markdown(
            "**B.Tech - Computer Science and Engineering "
            "(Data Science)**"
        )

        st.write("Government Engineering College Munger")

        st.caption("7th Semester | Online Internship Project")

        st.divider()

        st.write(
            "I developed this project as part of my 7th semester "
            "online internship."
        )

        st.write(
            "The project focuses on applying machine learning "
            "techniques to network intrusion detection using "
            "the NSL-KDD dataset."
        )

        st.write(
            "My contributions include dataset exploration, "
            "data preprocessing, machine learning model development, "
            "model evaluation, hyperparameter tuning and building "
            "an interactive Streamlit dashboard."
        )

    # --------------------------------------------------------
    # INTERNSHIP DETAILS
    # --------------------------------------------------------

    section_heading("Internship Details")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.caption("INTERNSHIP INSTITUTION")

            st.markdown("### MNNIT Allahabad")

            st.write(
                "Motilal Nehru National Institute of "
                "Technology Allahabad"
            )

    with col2:

        with st.container(border=True):

            st.caption("MENTOR / SUPERVISOR")

            st.markdown("### Dr. Indu Dohre")

            st.write("Internship Project Mentor")

    with st.container(border=True):

        st.caption("PROJECT TYPE")

        st.markdown(
            "**7th Semester Online Internship Project**"
        )

    # --------------------------------------------------------
    # PROJECT OBJECTIVE
    # --------------------------------------------------------

    section_heading("Project Objective")

    with st.container(border=True):

        st.markdown("### Main Objective")

        st.write(
            "To develop a machine learning-based framework "
            "that can analyse network traffic features and "
            "classify traffic into normal and attack categories."
        )

    # --------------------------------------------------------
    # DEVELOPMENT WORKFLOW
    # --------------------------------------------------------

    section_heading("Development Workflow")

    journey = [
        (
            "Day 1 — Environment Setup and Dataset Inspection",
            "Set up the Python environment, downloaded the "
            "NSL-KDD dataset and inspected its dimensions, "
            "features and labels."
        ),
        (
            "Day 2 — Exploratory Data Analysis",
            "Explored traffic distribution, attack categories, "
            "numerical features and feature relationships."
        ),
        (
            "Day 3 — Data Preprocessing",
            "Separated numerical and categorical features, "
            "applied StandardScaler and OneHotEncoder, and "
            "prepared the training and testing datasets."
        ),
        (
            "Day 4 — Model Training",
            "Trained Logistic Regression, Decision Tree and "
            "Random Forest classification models."
        ),
        (
            "Day 5 — Model Evaluation",
            "Compared model accuracy, precision, recall, "
            "F1-score and confusion matrices."
        ),
        (
            "Day 6 — Hyperparameter Tuning",
            "Applied GridSearchCV to tune the Decision Tree "
            "model and compared its performance with the "
            "original model."
        ),
        (
            "Day 7 — Dashboard Development",
            "Developed an interactive Streamlit dashboard "
            "for model analytics and CSV-based threat prediction."
        )
    ]

    for day_title, description in journey:

        with st.container(border=True):

            st.markdown(f"### {day_title}")

            st.write(description)

    # --------------------------------------------------------
    # TECHNOLOGY STACK
    # --------------------------------------------------------

    section_heading("Technology Stack")

    technologies = [
        ("Programming Language", "Python"),
        ("Data Processing", "Pandas, NumPy"),
        ("Data Visualization", "Matplotlib, Seaborn, Plotly"),
        ("Machine Learning", "Scikit-learn"),
        ("Model Storage", "Joblib"),
        ("Dashboard Development", "Streamlit"),
        ("Dataset", "NSL-KDD")
    ]

    tech_df = pd.DataFrame(
        technologies,
        columns=["Area", "Technology"]
    )

    st.dataframe(
        tech_df,
        hide_index=True,
        width="stretch"
    )

    # --------------------------------------------------------
    # LEARNING OUTCOMES
    # --------------------------------------------------------

    section_heading("Learning Outcomes")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### Technical Learning")

            st.write(
                "Dataset analysis, data preprocessing, feature "
                "encoding, machine learning model training, "
                "model evaluation, hyperparameter tuning and "
                "dashboard development."
            )

    with col2:

        with st.container(border=True):

            st.markdown("### Project Development")

            st.write(
                "Understanding how a complete machine learning "
                "workflow moves from raw data to a trained model "
                "and an interactive prediction interface."
            )


# ============================================================
# PAGE 3: MODEL ANALYTICS
# ============================================================

elif page == "Model Analytics":

    st.markdown(
        '<div class="main-title">MODEL ANALYTICS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Evaluation and comparison of machine learning models'
        '</div>',
        unsafe_allow_html=True
    )

    if not artifacts_loaded:
        st.error(f"Cannot load model artifacts: {load_error}")

    comparison_df = load_csv_if_available(MODEL_COMPARISON_PATH)
    final_df = load_csv_if_available(FINAL_COMPARISON_PATH)

    if comparison_df is not None:

        section_heading("Initial Model Comparison")

        metric_columns = [
            col for col in
            ["Accuracy", "Precision", "Recall", "F1 Score"]
            if col in comparison_df.columns
        ]

        if "Model" in comparison_df.columns and metric_columns:

            chart_df = comparison_df.melt(
                id_vars="Model",
                value_vars=metric_columns,
                var_name="Metric",
                value_name="Score"
            )

            fig = px.bar(
                chart_df,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                title="Machine Learning Model Performance",
                template="plotly_dark",
                text_auto=".3f"
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dceaff"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        st.dataframe(
            comparison_df,
            hide_index=True,
            width="stretch"
        )

    else:
        st.warning(
            "model_comparison.csv was not found in the reports folder."
        )

    if final_df is not None:

        section_heading("Final Model Comparison")

        st.dataframe(
            final_df,
            hide_index=True,
            width="stretch"
        )

        metric_columns = [
            col for col in
            ["Accuracy", "Precision", "Recall", "F1 Score"]
            if col in final_df.columns
        ]

        if "Model" in final_df.columns and metric_columns:

            final_chart = final_df.melt(
                id_vars="Model",
                value_vars=metric_columns,
                var_name="Metric",
                value_name="Score"
            )

            fig = px.bar(
                final_chart,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                title="Original vs Tuned Model",
                template="plotly_dark",
                text_auto=".3f"
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dceaff"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

    else:
        st.warning(
            "final_model_comparison.csv was not found in the reports folder."
        )

    # CONFUSION MATRIX IMAGES

    section_heading("Confusion Matrix Analysis")

    confusion_images = [
        "decision_tree_confusion_heatmap.png",
        "logistic_regression_confusion_heatmap.png",
        "random_forest_confusion_heatmap.png"
    ]

    image_cols = st.columns(3)

    for col, image_name in zip(image_cols, confusion_images):

        image_path = REPORTS_DIR / image_name

        with col:

            if image_path.exists():
                st.image(
                    str(image_path),
                    caption=image_name.replace(
                        "_", " "
                    ).replace(".png", ""),
                    width="stretch"
                )
            else:
                st.caption(f"{image_name} not available.")

    st.caption(
        "Metrics are based on the model evaluation files "
        "generated during this project."
    )


# ============================================================
# PAGE 4: THREAT DETECTION
# ============================================================

elif page == "Threat Detection":

    st.markdown(
        '<div class="main-title">THREAT DETECTION</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload NSL-KDD-style network traffic features for prediction'
        '</div>',
        unsafe_allow_html=True
    )

    if not artifacts_loaded:
        st.error(f"Model artifacts are unavailable: {load_error}")

    else:

        st.markdown("""
        <div class="info-card">
            <div class="small-label">PREDICTION ENGINE</div>
            <h3 style="color:#ffffff;">Decision Tree Classifier</h3>
            <div class="info-text">
                Upload a CSV file containing the 41 NSL-KDD input features.
                The system will preprocess the data and classify each record
                as Normal or Attack.
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload network traffic CSV",
            type=["csv"],
            help="Upload a CSV with 41 feature columns or the "
                 "original 43 NSL-KDD columns."
        )

        if uploaded_file is not None:

            try:

                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file)

                # Detect headerless NSL-KDD files.
                if (
                    len(df.columns) == 41
                    and not set(FEATURE_COLUMNS).issubset(set(df.columns))
                ):
                    uploaded_file.seek(0)
                    df = pd.read_csv(
                        uploaded_file,
                        header=None
                    )
                    df.columns = FEATURE_COLUMNS

                elif (
                    len(df.columns) == 43
                    and not set(ALL_COLUMNS).issubset(set(df.columns))
                ):
                    uploaded_file.seek(0)
                    df = pd.read_csv(
                        uploaded_file,
                        header=None
                    )
                    df.columns = ALL_COLUMNS

                # Remove target and difficulty from original dataset.
                if len(df.columns) == 43:
                    df = df.drop(
                        columns=["label", "difficulty"],
                        errors="ignore"
                    )

                if len(df.columns) != 41:
                    st.error(
                        f"Expected 41 features, but received "
                        f"{len(df.columns)} columns."
                    )

                else:

                    missing_features = [
                        feature for feature in FEATURE_COLUMNS
                        if feature not in df.columns
                    ]

                    if missing_features:
                        st.error(
                            "Required features are missing: "
                            + ", ".join(missing_features)
                        )

                    else:

                        input_df = df[FEATURE_COLUMNS].copy()

                        if input_df.empty:
                            st.warning(
                                "The uploaded CSV contains no records."
                            )

                        else:

                            st.success(
                                "CSV uploaded and validated successfully."
                            )

                            section_heading("Uploaded Dataset Preview")

                            st.write(
                                f"Total records: **{len(input_df):,}**"
                            )

                            st.dataframe(
                                input_df.head(10),
                                width="stretch"
                            )

                            if st.button(
                                "RUN THREAT DETECTION",
                                width="stretch"
                            ):

                                with st.spinner(
                                    "Analysing network traffic..."
                                ):

                                    processed_data = (
                                        preprocessor.transform(input_df)
                                    )

                                    predictions = model.predict(
                                        processed_data
                                    )

                                    results_df = input_df.copy()

                                    results_df["Prediction"] = np.where(
                                        predictions == 1,
                                        "Attack",
                                        "Normal"
                                    )

                                    normal_count = int(
                                        np.sum(predictions == 0)
                                    )

                                    attack_count = int(
                                        np.sum(predictions == 1)
                                    )

                                    st.session_state[
                                        "prediction_results"
                                    ] = results_df

                                    st.session_state[
                                        "normal_count"
                                    ] = normal_count

                                    st.session_state[
                                        "attack_count"
                                    ] = attack_count

                                    st.session_state[
                                        "total_count"
                                    ] = len(predictions)

                            # Display stored results.
                            if "prediction_results" in st.session_state:

                                results_df = st.session_state[
                                    "prediction_results"
                                ]

                                normal_count = st.session_state[
                                    "normal_count"
                                ]

                                attack_count = st.session_state[
                                    "attack_count"
                                ]

                                total_count = st.session_state[
                                    "total_count"
                                ]

                                section_heading("Detection Results")

                                result_cols = st.columns(3)

                                with result_cols[0]:
                                    metric_card(
                                        "Total Records",
                                        f"{total_count:,}"
                                    )

                                with result_cols[1]:
                                    metric_card(
                                        "Normal Records",
                                        f"{normal_count:,}"
                                    )

                                with result_cols[2]:
                                    metric_card(
                                        "Attack Records",
                                        f"{attack_count:,}"
                                    )

                                chart_df = pd.DataFrame({
                                    "Traffic Type": [
                                        "Normal", "Attack"
                                    ],
                                    "Records": [
                                        normal_count, attack_count
                                    ]
                                })

                                fig = px.pie(
                                    chart_df,
                                    names="Traffic Type",
                                    values="Records",
                                    hole=0.55,
                                    title="Network Traffic Distribution",
                                    template="plotly_dark"
                                )

                                fig.update_layout(
                                    paper_bgcolor="rgba(0,0,0,0)",
                                    font_color="#dceaff"
                                )

                                st.plotly_chart(
                                    fig,
                                    width="stretch"
                                )

                                section_heading("Prediction Output")

                                st.dataframe(
                                    results_df,
                                    width="stretch"
                                )

                                csv_data = results_df.to_csv(
                                    index=False
                                ).encode("utf-8")

                                st.download_button(
                                    label="Download Prediction Results",
                                    data=csv_data,
                                    file_name="cyberguard_predictions.csv",
                                    mime="text/csv",
                                    width="stretch"
                                )

                                st.caption(
                                    "Predictions are model outputs and "
                                    "should be reviewed before making "
                                    "security decisions."
                                )

            except Exception as error:
                st.error(
                    f"Unable to process the uploaded CSV: {error}"
                )


# ============================================================
# PAGE 5: ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">ABOUT THE PROJECT</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Understanding the problem, dataset and machine learning approach'
        '</div>',
        unsafe_allow_html=True
    )

    section_heading("Project Information")

    info_card(
        "Project Title",
        "ML Framework for Intrusion Detection in Cyber Networks"
    )

    info_card(
        "Project Domain",
        "Cybersecurity, Network Security and Machine Learning"
    )

    info_card(
        "Dataset",
        "NSL-KDD — a dataset containing network connection records "
        "used for intrusion detection research."
    )

    info_card(
        "Problem Statement",
        "Network systems can experience malicious activities such as "
        "unauthorised access and denial-of-service attempts. This project "
        "explores the use of machine learning to classify network traffic "
        "as normal or attack traffic."
    )

    section_heading("Machine Learning Models")

    models_info = [
        (
            "Logistic Regression",
            "A classification algorithm used as a baseline model."
        ),
        (
            "Decision Tree",
            "A tree-based model that learns decision rules from data."
        ),
        (
            "Random Forest",
            "An ensemble model that combines multiple decision trees."
        ),
        (
            "Tuned Decision Tree",
            "A Decision Tree model whose hyperparameters were "
            "selected using GridSearchCV."
        )
    ]

    for title, description in models_info:
        info_card(title, description)

    section_heading("System Limitations")

    info_card(
        "Dataset-Based Prediction",
        "The current dashboard works with NSL-KDD-style feature data. "
        "It does not directly capture live network packets or analyse "
        "PCAP files."
    )

    info_card(
        "Binary Classification",
        "The current prediction pipeline classifies records as Normal "
        "or Attack. It does not identify the exact attack family."
    )

    info_card(
        "Research and Educational Use",
        "The project demonstrates a machine learning workflow for "
        "network intrusion detection. Predictions should not be treated "
        "as a replacement for a production security monitoring system."
    )
    show_project_credits()
    
