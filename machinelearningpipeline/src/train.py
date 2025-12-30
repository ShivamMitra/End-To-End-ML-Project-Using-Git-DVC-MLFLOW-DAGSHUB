import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from mlflow.models import infer_signature
import os
import dagshub
import mlflow
from sklearn.model_selection import train_test_split, GridSearchCV
from urllib.parse import urlparse

# Initialize DagsHub tracking
dagshub.init(repo_owner='shivammitra11', repo_name='machinelearningpipeline', mlflow=True)

def hyperparameter_tuning(X_train, y_train, param_grid):
    rf = RandomForestClassifier()
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
    grid_search.fit(X_train, y_train)
    return grid_search

## Load parameters from params.yaml
params = yaml.safe_load(open("params.yaml"))["train"]

def train(data_path, model_path, random_state, n_estimators, max_depth):
    data = pd.read_csv(data_path)
    X = data.drop(columns=["Outcome"])
    y = data['Outcome']

    # Set the experiment name
    mlflow.set_experiment("Model Training Experiment")

    with mlflow.start_run() as run:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=random_state
        )
        
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        
        grid_search = hyperparameter_tuning(X_train, y_train, param_grid)
        best_model = grid_search.best_estimator_

        y_pred = best_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        signature = infer_signature(X_train, y_pred)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_params(grid_search.best_params_)

        cm = confusion_matrix(y_test, y_pred)
        cr = classification_report(y_test, y_pred)
        mlflow.log_text(str(cm), "confusion_matrix.txt")
        mlflow.log_text(cr, "classification_report.txt")

        # Define a consistent name for the model artifact folder
        artifact_path = "model"
        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        # FIXED: Explicitly log model and then register using the SAME artifact path
        if tracking_url_type_store != 'file':
            # 1. Log the model to the specified path
            mlflow.sklearn.log_model(
                sk_model=best_model, 
                artifact_path=artifact_path, 
                signature=signature
            )
            
            # 2. Register model using the full runs:/ URI
            run_id = run.info.run_id
            model_uri = f"runs:/{run_id}/{artifact_path}"
            
            print(f"Registering model from URI: {model_uri}")
            mlflow.register_model(model_uri, "Best Model")
        else:
            mlflow.sklearn.log_model(best_model, artifact_path, signature=signature)

        # FIXED: Local saving (Safe from NameError)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(best_model, f)

        # Log the local pickle file as an artifact for redundancy
        mlflow.log_artifact(model_path, artifact_path="local_model_backup") 

        print(f"Run {run.info.run_id} completed successfully.")

if __name__ == "__main__":
    train(params['data'], params['model'], params['random_state'], params['n_estimators'], params['max_depth'])

