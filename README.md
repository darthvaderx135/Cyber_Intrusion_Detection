# 🛡️ CyberGuard – ML Framework for Intrusion Detection in Cyber Networks

<p align="center">
  <strong>A Machine Learning-Based Network Intrusion Detection System</strong>
</p>

<p align="center">
  <a href="https://cyberintrusiondetection-suraj.streamlit.app/">🚀 Live Dashboard</a> |
  <a href="https://github.com/darthvaderx135/Cyber_Intrusion_Detection">💻 GitHub Repository</a>
</p>

---

## 📌 Project Overview

**CyberGuard** is a Machine Learning-based Network Intrusion Detection System (NIDS) developed to identify potentially malicious network traffic.

The project uses the **NSL-KDD dataset** to train and evaluate machine learning classification models. It classifies network traffic into two categories:

- **Normal (0):** Legitimate network traffic.
- **Attack (1):** Potentially malicious or intrusive network traffic.

The project also includes an interactive Streamlit dashboard that allows users to explore model performance and upload network traffic datasets for intrusion predictions.

## 🎯 Project Objectives

- Understand and analyze network traffic datasets.
- Perform exploratory data analysis (EDA).
- Preprocess numerical and categorical network features.
- Develop machine learning models for intrusion detection.
- Evaluate and compare different classification algorithms.
- Improve model performance through hyperparameter tuning.
- Build an interactive dashboard for network traffic prediction.

## 🗂️ Dataset

**Dataset:** NSL-KDD

The NSL-KDD dataset is a benchmark dataset used for research in network intrusion detection.

| Dataset | Records |
|---|---:|
| Training dataset | 125,973 |
| Testing dataset | 22,544 |
| Input features | 41 |
| Training labels | 2 |
| Training attack/normal categories | 23 distinct original labels |

The original attack labels are converted into binary classes:

- Normal → 0
- All attack categories → 1

## ⚙️ Project Workflow

1. **Environment Setup & Data Inspection** – Set up the Python environment and inspect the dataset.
2. **Exploratory Data Analysis** – Analyze traffic distribution, attack categories and feature relationships.
3. **Data Preprocessing** – Apply StandardScaler to numerical features and OneHotEncoder to categorical features.
4. **Model Training** – Train Logistic Regression, Decision Tree and Random Forest classifiers.
5. **Model Evaluation** – Compare accuracy, precision, recall, F1-score and confusion matrices.
6. **Hyperparameter Tuning** – Apply GridSearchCV to optimize the Decision Tree classifier.
7. **Dashboard Development** – Build an interactive Streamlit application for model analytics and CSV-based predictions.

## 🤖 Machine Learning Models

Three classification algorithms were trained and evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

An additional tuned Decision Tree model was developed using GridSearchCV.

### Model Performance

Results on the NSL-KDD official test dataset:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 75.46% | 91.70% | 62.56% | 74.37% |
| Decision Tree | **79.11%** | **95.67%** | 66.31% | **78.33%** |
| Random Forest | 77.67% | 96.90% | 62.78% | 76.20% |
| Tuned Decision Tree | 78.26% | 92.59% | **67.19%** | 77.87% |

**Best balanced model:** Original Decision Tree Classifier, based on its highest accuracy and F1-score among the four evaluated models.

The tuned Decision Tree achieved slightly higher recall, but lower accuracy, precision and F1-score.

## 📊 Dashboard Features

The Streamlit dashboard includes five main sections:

- **Overview:** Project summary and key dataset information.
- **Project Journey:** Development process, internship details and technologies used.
- **Model Analytics:** Model comparison, performance metrics and evaluation visualizations.
- **Threat Detection:** Upload a compatible CSV file and generate normal/attack predictions.
- **About Project:** Project information, objectives and credits.

## 📸 Dashboard Preview

### Overview
![Overview](screenshots/overview.png)

### Model Analytics
![Model Analytics](screenshots/model_analytics.png)

### Threat Detection
![Threat Detection](screenshots/threat_detection.png)

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Web Framework | Streamlit |
| Dataset | NSL-KDD |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
Cyber_Intrusion_Detection/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
│
├── models/
│   ├── decision_tree.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── tuned_decision_tree.pkl
│   └── preprocessor.pkl
│
├── reports/
│   ├── traffic_distribution.png
│   ├── attack_categories.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.csv
│   ├── final_model_comparison.csv
│   └── evaluation reports and confusion matrices
│
├── src/
│   ├── inspect_data.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── tune_model.py
│   └── final_evaluation.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 💻 Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the repository

```bash
git clone https://github.com/darthvaderx135/Cyber_Intrusion_Detection.git
```

### 2. Navigate to the project directory

```bash
cd Cyber_Intrusion_Detection
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser, usually at:

```text
http://localhost:8501
```

## 🔍 Threat Detection – How to Use

1. Open the live dashboard.
2. Navigate to the **Threat Detection** section.
3. Upload a compatible NSL-KDD-style CSV file.
4. Generate predictions.
5. View the number of normal and attack records.
6. Download the prediction results.

**Note:** The dashboard expects the 41 NSL-KDD input features, or a compatible 43-column NSL-KDD file containing the label and difficulty columns. It does not currently support live network monitoring, PCAP analysis or arbitrary raw network traffic.

## 👨‍💻 Project Developer

**Suraj Kumar**

B.Tech – Computer Science and Engineering (Data Science)  
Government Engineering College Munger  
7th Semester

## 🎓 Internship Details

- **Institution:** Motilal Nehru National Institute of Technology (MNNIT), Allahabad
- **Mentor / Supervisor:** Dr. Indu Dohre
- **Project Type:** 7th Semester Online Internship Project

## 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Data cleaning and exploratory data analysis.
- Feature engineering and preprocessing pipelines.
- Training and evaluating classification algorithms.
- Hyperparameter optimization using GridSearchCV.
- Model serialization and deployment.
- Building interactive applications using Streamlit.
- Managing projects using Git and GitHub.

## ⚠️ Limitations

- The system performs binary classification rather than predicting individual attack names.
- Predictions depend on NSL-KDD-compatible input features.
- The system is not a live intrusion detection or network monitoring solution.
- Performance on unseen real-world network traffic may differ from benchmark test results.

## 🔮 Future Improvements

- Implement multi-class attack classification.
- Integrate real-time network traffic monitoring.
- Add PCAP file analysis.
- Explore advanced machine learning and deep learning algorithms.
- Improve detection of previously unseen attacks.
- Add downloadable detailed security analysis reports.

## 🌐 Project Links

- **Live Dashboard:** https://cyberintrusiondetection-suraj.streamlit.app/
- **GitHub Repository:** https://github.com/darthvaderx135/Cyber_Intrusion_Detection

---

<p align="center">
  <strong>CyberGuard – Machine Learning for Network Security</strong>
  <br>
  Developed by Suraj Kumar
</p>