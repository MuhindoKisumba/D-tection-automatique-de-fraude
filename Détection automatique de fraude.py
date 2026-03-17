############################################################
# FRAUD DETECTION SYSTEM - ADVANCED
############################################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from datetime import datetime

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

############################################################
# CONFIGURATION
############################################################

class Config:
    DATA_PATH = "transactions.csv"
    OUTPUT = "fraud_output"

    AMOUNT_THRESHOLD = 10000
    FREQUENCY_THRESHOLD = 5
    ANOMALY_CONTAMINATION = 0.03
    CLUSTERS = 3

############################################################
# UTILITIES
############################################################

def log(msg):
    print(f"[{datetime.now()}] {msg}")

def ensure_folder():
    if not os.path.exists(Config.OUTPUT):
        os.makedirs(Config.OUTPUT)

############################################################
# LOAD DATA
############################################################

def load_data():
    log("Loading data...")
    df = pd.read_csv(Config.DATA_PATH)

    # Format attendu :
    # user_id, amount, timestamp, location

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df

############################################################
# FEATURE ENGINEERING
############################################################

def feature_engineering(df):

    log("Creating features...")

    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.day

    # fréquence de transaction par utilisateur
    freq = df.groupby("user_id")["user_id"].transform("count")
    df["transaction_count"] = freq

    # montant moyen utilisateur
    avg_amount = df.groupby("user_id")["amount"].transform("mean")
    df["avg_amount"] = avg_amount

    return df

############################################################
# RULE-BASED FRAUD
############################################################

def rule_based_detection(df):

    log("Rule-based detection...")

    conditions = (
        (df["amount"] > Config.AMOUNT_THRESHOLD) |
        (df["transaction_count"] > Config.FREQUENCY_THRESHOLD) |
        (df["hour"] < 5)
    )

    df["rule_fraud"] = conditions.astype(int)

    return df

############################################################
# ANOMALY DETECTION (ML)
############################################################

def anomaly_detection(df):

    log("ML anomaly detection...")

    features = df[["amount", "hour", "transaction_count", "avg_amount"]]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    model = IsolationForest(
        contamination=Config.ANOMALY_CONTAMINATION,
        random_state=42
    )

    df["anomaly_score"] = model.fit_predict(X_scaled)

    # -1 = anomalie
    df["ml_fraud"] = (df["anomaly_score"] == -1).astype(int)

    return df

############################################################
# CLUSTERING
############################################################

def clustering(df):

    log("Clustering...")

    features = df[["amount", "transaction_count", "avg_amount"]]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    model = KMeans(n_clusters=Config.CLUSTERS, random_state=42)

    df["cluster"] = model.fit_predict(X_scaled)

    return df

############################################################
# RISK SCORING
############################################################

def risk_scoring(df):

    log("Risk scoring...")

    df["risk_score"] = (
        df["rule_fraud"] * 0.5 +
        df["ml_fraud"] * 0.5
    )

    df["risk_level"] = pd.cut(
        df["risk_score"],
        bins=[-1, 0.2, 0.5, 1],
        labels=["LOW", "MEDIUM", "HIGH"]
    )

    return df

############################################################
# REPORT
############################################################

def generate_report(df):

    log("Generating report...")

    summary = {
        "total_transactions": len(df),
        "fraud_detected": int(df["ml_fraud"].sum()),
        "high_risk": int((df["risk_level"] == "HIGH").sum())
    }

    with open(os.path.join(Config.OUTPUT, "report.json"), "w") as f:
        json.dump(summary, f, indent=4)

    df.to_csv(os.path.join(Config.OUTPUT, "fraud_results.csv"), index=False)

############################################################
# VISUALIZATION
############################################################

def visualize(df):

    log("Generating plots...")

    plt.figure()
    sns.histplot(df["amount"], kde=True)
    plt.savefig(os.path.join(Config.OUTPUT, "amount_dist.png"))
    plt.close()

    plt.figure()
    sns.countplot(x="risk_level", data=df)
    plt.savefig(os.path.join(Config.OUTPUT, "risk_levels.png"))
    plt.close()

############################################################
# MAIN
############################################################

def main():

    ensure_folder()

    df = load_data()
    df = feature_engineering(df)

    df = rule_based_detection(df)
    df = anomaly_detection(df)
    df = clustering(df)
    df = risk_scoring(df)

    generate_report(df)
    visualize(df)

    log("Fraud detection completed.")

############################################################

if __name__ == "__main__":
    main()
