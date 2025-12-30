# End-To-End Machine Learning Project  
**Using Git · DVC · MLflow · DAGsHub**

## 🚀 Overview

This repository demonstrates a complete **end-to-end machine learning pipeline** using the modern MLOps stack:

- **Git** for version control  
- **DVC (Data Version Control)** for data & model versioning  
- **MLflow** for experiment tracking  
- **DAGsHub** as a collaborative platform to manage code, data, metrics, models, and experiments  

This setup ensures reproducibility, traceability, and collaboration for ML workflows — especially important in data-centric projects.

## 🔗 **DAGsHub Project:**  
https://dagshub.com/shivammitra11/machinelearningpipeline 

## Data Pipeline

<img width="1818" height="844" alt="Screenshot 2025-12-30 212024" src="https://github.com/user-attachments/assets/f61a2872-8cf1-4f61-b8be-02263d7b88ce" />

## 🧠 Features

✔ Modular project structure  
✔ Data versioning with DVC  
✔ Experiment tracking with MLflow  
✔ Integration with DAGsHub for unified ML workflow  
✔ Reproducible pipelines with dependency tracking  
✔ Easy setup & extensible for new models


## 📂 Repository Structure
```
├── data/ # Dataset (tracked by DVC)
├── src/ # Source code (data processing, training, evaluation)
├── models/ # Saved models (DVC-tracked)
├── dvc.yaml # DVC pipeline stages
├── params.yaml # Hyperparameters configuration
├── MLproject # MLflow project file
├── README.md # Project documentation
├── requirements.txt # Python dependencies
└── .gitignore # Ignored files
```

## 🔧 Prerequisites

Make sure the following are installed:

- Python 3.8+
- Git  
- DVC (v3.x)  
- MLflow  
- DAGsHub account

You can install dependencies with:
```pip install -r requirements.txt```

## 📌 Getting Started
1. Clone repository:
  ```bash
  git clone https://github.com/ShivamMitra/End-To-End-ML-Project-Using-Git-DVC-MLFLOW-DAGSHUB.git
  cd End-To-End-ML-Project-Using-Git-DVC-MLFLOW-DAGSHUB
  ```
2. Initialize DVC & configure remote storage:
  ```bash
  dvc init
  dvc remote add -d dagshub s3://dagshub/<your-dagshub-remote>
  dvc push
  ```
Tip: Configure DAGsHub as both a Git and DVC remote for seamless tracking. 


## 📊 Using MLflow for Experiment Tracking
Run experiments:
  ```
  mlflow run .
  ```
Or start the MLflow UI to visualize runs:
  ```
  mlflow ui
  ```
Then connect the UI to your DAGsHub MLflow tracking server:
  ```
  export MLFLOW_TRACKING_URI=https://dagshub.com/<username>/<repo>.mlflow
  mlflow ui
  ```
This enables experiment metrics, parameters & artifacts to be visualized directly in DAGsHub. 


## 📈 DVC Pipeline
To execute the entire pipeline:
  ```
  dvc repro
  ```
This will:

- Process raw data
- Train model
- Evaluate & log metrics
- Save & version artifacts

Only changed stages are re-run, making experiments efficient. 
Medium

## 🧪 Reproduce Results
Complete reproducibility is possible by syncing:
  ```
  git pull
  dvc pull
  ```
This ensures you have the exact code, data, and model artifacts required to reproduce experiments.

## 🗂 Workflow Summary
- Component	Purpose
- Git	Code versioning
- DVC	Data & model versioning
- MLflow	Track experiments
- DAGsHub	Collaborative ML platform

Together they deliver a modern MLOps pipeline with traceability and auditability. 
DagsHub

## 📦 Deployment (Optional)
For deployment, you can containerize the model (e.g., via Docker), or expose a REST API using FastAPI/Flask and serve the model — tracked and versioned via DAGsHub.

## 🤝 Contributing
Contributions are welcome! Please:
- Fork this project
- Create a new branch
- Submit a pull request
Make sure to add tests and update documentation where appropriate.

## 📝 License
This project is licensed under the MIT License.
