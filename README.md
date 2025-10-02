# OCD Patient Dataset — ML & Data Analysis

This project explores the **OCD Patient Demographics & Clinical Data** dataset using Python (Jupyter notebooks), Scikit-learn, and visualizations. The analysis includes data preprocessing, exploratory data analysis, feature engineering, and machine learning modeling to understand patterns and predict treatment outcomes for OCD patients.

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

##  Dataset Overview

The dataset contains demographic and clinical information for 1500 OCD patients with 17 features including:

- **Demographics**: Age, Gender, Ethnicity, Marital Status, Education Level
- **Clinical Data**: OCD Diagnosis Date, Duration of Symptoms, Previous Diagnoses, Family History of OCD
- **Symptom Profile**: Obsession Type, Compulsion Type, Y-BOCS Scores (Obsessions & Compulsions)
- **Comorbidities**: Depression Diagnosis, Anxiety Diagnosis
- **Treatment**: Medications

##  Project Structure

```
ocd_analysis_project/
├─ notebooks/
│ ├─ 01-data_overview.ipynb        # Initial data exploration
│ ├─ 02-eda.ipynb                  # Exploratory data analysis
│ ├─ 03-preprocessing_and_features.ipynb  # Data cleaning and feature engineering
│ ├─ 04-modeling.ipynb             # Machine learning models
│ ├─ 05-report.ipynb               # Final analysis report
├─ src/
│ ├─ data.py                      # Data loading and saving functions
│ ├─ features.py                  # Feature engineering functions
│ ├─ main.py                      # Main execution script
│ ├─ models.py                    # Machine learning model functions
├─ environment/
│ ├─ requirements.txt             # Python dependencies
│ ├─ requirements-dev.txt         # Development dependencies
├─ reports/                       # Summary reports and exported results
│ ├─ deployment_guide.md          # Deployment instructions
├─ outputs/
│ ├─ figures/                     # Exported charts and visualizations
├─ tests/                         # Unit tests
├─ .github/
│ ├─ workflows/                   # GitHub Actions workflows
├─ .gitignore                     # Git ignore file
├─ setup.py                       # Package setup file
├─ Dockerfile                     # Docker configuration
├─ docker-compose.yml             # Docker Compose configuration
└─ README.md
```

## 🔍 Analysis Pipeline

### 1. Data Overview (`01-data_overview.ipynb`)
- Load raw dataset
- Initial data inspection
- Check data types and missing values
- Basic statistical summary

### 2. Exploratory Data Analysis (`02-eda.ipynb`)
- Distribution analysis of key variables
- Correlation analysis
- Visualization of demographic patterns
- Identification of outliers and anomalies

### 3. Preprocessing & Feature Engineering (`03-preprocessing_and_features.ipynb`)
- Handle missing values
- Encode categorical variables
- Convert date columns to numeric format
- Save processed dataset

### 4. Modeling (`04-modeling.ipynb`)
- Train/test split
- Random Forest classifier implementation
- Model evaluation and metrics
- Confusion matrix analysis

### 5. Report (`05-report.ipynb`)
- Generate summary statistics
- Create visualizations
- Compile key findings
- Export results

## 🧠 Key Findings

- **Age Distribution**: Patients range from 18-75 years with a mean age of approximately 47 years
- **Gender Distribution**: Nearly equal distribution between male and female patients
- **Symptom Profile**: Various obsession and compulsion types identified with corresponding severity scores
- **Comorbidities**: Significant correlation between OCD and depression/anxiety diagnoses
- **Treatment Patterns**: Multiple medication types used with varying effectiveness

##  Machine Learning Results

- **Model**: Random Forest Classifier
- **Target Variable**: Medications (prediction of treatment type)
- **Performance**: [Results from modeling notebook]

## 🚀 Deployment

This project can be deployed in multiple ways:

### Local Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ocd-patient-project
   ```

2. Install required dependencies:
   ```bash
   pip install -r environment/requirements.txt
   ```

3. Run Jupyter notebooks:
   ```bash
   jupyter notebook
   ```

4. Or run the complete analysis pipeline directly:
   ```bash
   python src/main.py
   ```

### Docker Deployment

1. Build and run with Docker:
   ```bash
   docker build -t ocd-analysis .
   docker run -it --rm ocd-analysis
   ```

2. Or use Docker Compose:
   ```bash
   docker-compose up
   ```

### Cloud Deployment

See the detailed [Deployment Guide](reports/deployment_guide.md) for instructions on deploying to:
- Google Colab
- AWS SageMaker
- Azure Machine Learning
- As a web application

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ocd-patient-project
   ```

2. Install required dependencies:
   ```bash
   pip install -r environment/requirements.txt
   ```

3. Run Jupyter notebooks:
   ```bash
   jupyter notebook
   ```

4. Or run the complete analysis pipeline directly:
   ```bash
   python src/main.py
   ```

##  Requirements

- Python 3.8+
- Jupyter Notebook
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- powerBI

##  Data Dictionary

| Column Name | Description |
|-------------|-------------|
| Patient ID | Unique identifier for each patient |
| Age | Patient age in years |
| Gender | Patient gender (Male/Female) |
| Ethnicity | Patient ethnicity |
| Marital Status | Current marital status |
| Education Level | Highest education level achieved |
| OCD Diagnosis Date | Date when OCD was diagnosed |
| Duration of Symptoms (months) | Duration of OCD symptoms in months |
| Previous Diagnoses | Any previous mental health diagnoses |
| Family History of OCD | Whether patient has family history of OCD |
| Obsession Type | Type of obsessive thoughts |
| Compulsion Type | Type of compulsive behaviors |
| Y-BOCS Score (Obsessions) | Obsession severity score (0-40) |
| Y-BOCS Score (Compulsions) | Compulsion severity score (0-40) |
| Depression Diagnosis | Whether patient has depression diagnosis |
| Anxiety Diagnosis | Whether patient has anxiety diagnosis |
| Medications | Type of medications prescribed |

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.