import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import numpy as np
import os
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
# Run from textdetector/
with open("data/train_test_split.pkl", "rb") as f:
    (X_train, X_test, y_train, y_test,
     X_train_scaled, X_test_scaled,
     scaler, feature_cols) = pickle.load(f)

with open("data/best_model.pkl", "rb") as f:
    saved = pickle.load(f)

fig, ax = plt.subplots(figsize=(8, 7))
fig.patch.set_facecolor('#F8F9FA')
ax.set_facecolor('#F8F9FA')

colors = {
    'Logistic Regression': ('#4C9BE8', '--'),
    'Random Forest':       ('#56C596', '-.'),
    'LightGBM':            ('#F4A636', ':'),
    'SVM (RBF Kernel)':    ('#E8593C', '-'),
}

print("Training all models for ROC curves...")

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_proba = lr.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, _ = roc_curve(y_test, lr_proba)
roc_auc_val = auc(fpr, tpr)
color, ls = colors['Logistic Regression']
ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2,
        label=f'Logistic Regression (AUC = {roc_auc_val:.3f})')
print(f"Logistic Regression AUC: {roc_auc_val:.4f}")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_proba = rf.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, rf_proba)
roc_auc_val = auc(fpr, tpr)
color, ls = colors['Random Forest']
ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2,
        label=f'Random Forest (AUC = {roc_auc_val:.3f})')
print(f"Random Forest AUC: {roc_auc_val:.4f}")

# LightGBM
lgbm = lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1)
lgbm.fit(X_train, y_train)
lgbm_proba = lgbm.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, lgbm_proba)
roc_auc_val = auc(fpr, tpr)
color, ls = colors['LightGBM']
ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2,
        label=f'LightGBM (AUC = {roc_auc_val:.3f})')
print(f"LightGBM AUC: {roc_auc_val:.4f}")

# SVM (best model)
best_model = saved['model']
try:
    svm_proba = best_model.predict_proba(X_test_scaled)[:, 1]
except:
    svm_proba = best_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, svm_proba)
roc_auc_val = auc(fpr, tpr)
color, ls = colors['SVM (RBF Kernel)']
ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.5,
        label=f'SVM RBF — Best (AUC = {roc_auc_val:.3f})')
print(f"SVM AUC: {roc_auc_val:.4f}")

# Diagonal baseline
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.4,
        label='Random classifier (AUC = 0.500)')

ax.fill_between([0, 1], [0, 1], alpha=0.03, color='gray')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=12, labelpad=10)
ax.set_ylabel('True Positive Rate', fontsize=12, labelpad=10)
ax.set_title('ROC Curve — All Models\nTextDetector: AI vs Human Text Detection',
             fontsize=13, fontweight='bold', pad=15)
ax.legend(loc='lower right', fontsize=10,
          framealpha=0.9, edgecolor='#CCCCCC')
ax.yaxis.grid(True, linestyle='--', alpha=0.4, color='#AAAAAA')
ax.xaxis.grid(True, linestyle='--', alpha=0.4, color='#AAAAAA')
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
save_path = 'data/charts/chart3_roc_curve.png'
plt.savefig(save_path, dpi=150,
            bbox_inches='tight', facecolor='#F8F9FA')
print(f"\nChart 3 saved: {save_path}")
plt.close()
