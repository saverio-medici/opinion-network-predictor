import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def train():
    df = pd.read_csv("../data/dataset.csv").fillna(0)
    
    X = df.drop(columns=['sim_id', 'target_echo_chamber', 'topology'], errors='ignore')
    y = df['target_echo_chamber']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Addestramento Random Forest...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    print("\nRisultati sul Test Set:")
    print(classification_report(y_test, model.predict(X_test)))
    
    out_dir = Path("../models")
    out_dir.mkdir(exist_ok=True)
    joblib.dump(model, out_dir / "rf_model.pkl")
    print("Modello salvato in models/rf_model.pkl")

if __name__ == "__main__":
    train()