import pandas as pd
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, roc_auc_score,
                              confusion_matrix, classification_report)
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
with open("data/train_test_split.pkl", "rb") as f:
    (X_train, X_test, y_train, y_test,
     X_train_scaled, X_test_scaled,
     scaler, feature_cols) = pickle.load(f)

def evaluate_model(name, model, X_tr, X_te, y_tr, y_te):
    print(f"\n{'='*40}")
    print(f"Training: {name}")
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1] if hasattr(model, 'predict_proba') else None

    acc  = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred)
    rec  = recall_score(y_te, y_pred)
    f1   = f1_score(y_te, y_pred)
    auc  = roc_auc_score(y_te, y_prob) if y_prob is not None else 0.0

    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {auc:.4f}")
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_te, y_pred)
    print(f"  TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"  FN={cm[1][0]}  TP={cm[1][1]}")
    return {'Model': name, 'Accuracy': acc, 'Precision': prec,
            'Recall': rec, 'F1': f1, 'ROC_AUC': auc, 'trained_model': model}

results = []

# Model 1: Logistic Regression (uses scaled features)
lr = LogisticRegression(max_iter=1000, random_state=42)
results.append(evaluate_model("Logistic Regression", lr,
               X_train_scaled, X_test_scaled, y_train, y_test))

# Model 2: SVM (uses scaled features)
svm = SVC(probability=True, random_state=42, kernel='rbf')
results.append(evaluate_model("SVM (RBF Kernel)", svm,
               X_train_scaled, X_test_scaled, y_train, y_test))

# Model 3: Random Forest (does not need scaling)
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
results.append(evaluate_model("Random Forest", rf,
               X_train, X_test, y_train, y_test))

# Model 4: LightGBM (does not need scaling)
lgbm = lgb.LGBMClassifier(n_estimators=100, random_state=42,
                           verbose=-1, n_jobs=-1)
results.append(evaluate_model("LightGBM", lgbm,
               X_train, X_test, y_train, y_test))

# Summary table
print("\n" + "="*60)
print("MODEL COMPARISON SUMMARY")
print("="*60)
summary = pd.DataFrame([{k: v for k, v in r.items() if k != 'trained_model'}
                         for r in results])
summary = summary.sort_values('F1', ascending=False)
print(summary.to_string(index=False))

# Save best model
best = max(results, key=lambda x: x['F1'])
print(f"\nBest Model: {best['Model']} (F1={best['F1']:.4f})")

with open("data/best_model.pkl", "wb") as f:
    pickle.dump({'model': best['trained_model'],
                 'scaler': scaler,
                 'feature_cols': feature_cols,
                 'model_name': best['Model']}, f)

summary.to_csv("data/model_results.csv", index=False)
print("Results saved to data/model_results.csv")
print("Best model saved to data/best_model.pkl")
