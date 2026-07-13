import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def run_training_pipeline():

    print("Step 1: Loading Dataset...")
    df = pd.read_csv("data/loan_approval_dataset.csv")

    # Remove extra spaces
    df.columns = df.columns.str.strip()

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].str.strip()

    print("Step 2: Preparing Data...")

    # Features and Target
    X = df.drop(columns=["loan_id", "loan_status"])
    y = df["loan_status"]

    # Clean target column
    y = y.astype(str).str.strip().str.lower()

    # Encode target
    y = y.map({
        "approved": 0,
        "rejected": 1
    })

    if y.isnull().sum() > 0:
        print("Error: Unknown values found in loan_status")
        print(df["loan_status"].unique())
        return

    # Encode categorical columns
    le = LabelEncoder()

    for col in ["education", "self_employed"]:
        X[col] = X[col].astype(str).str.strip()
        X[col] = le.fit_transform(X[col])

    print("Step 3: Splitting Dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Step 4: Scaling Features...")

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Step 5: Training Models...\n")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss")
    }

    best_model = None
    best_accuracy = 0

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        print(f"{name} Accuracy : {accuracy*100:.2f}%")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model

    print("\nBest Accuracy :", best_accuracy*100)

    print("\nClassification Report\n")

    print(classification_report(y_test,
                                best_model.predict(X_test)))

    os.makedirs("models", exist_ok=True)

    joblib.dump(best_model,
                "models/loan_model.joblib")

    joblib.dump(scaler,
                "models/scaler.joblib")

    print("\nModel Saved Successfully!")

if __name__ == "__main__":
    run_training_pipeline()