import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import numpy as np
import os
from sklearn.metrics import confusion_matrix, classification_report

print("Loading model and data...")
# Run from textdetector/
with open("data/best_model.pkl", "rb") as f:
    saved = pickle.load(f)

with open("data/train_test_split.pkl", "rb") as f:
    (X_train, X_test, y_train, y_test,
     X_train_scaled, X_test_scaled,
     scaler, feature_cols) = pickle.load(f)

model = saved['model']
model_name = saved['model_name']

try:
    y_pred = model.predict(X_test_scaled)
except:
    y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"Model: {model_name}")
print(f"True Negatives  (Human correctly identified): {tn}")
print(f"False Positives (Human wrongly flagged as AI): {fp}")
print(f"False Negatives (AI wrongly flagged as Human): {fn}")
print(f"True Positives  (AI correctly identified):    {tp}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Human', 'AI']))

fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor('#F8F9FA')
ax.set_facecolor('#F8F9FA')

labels = np.array([
    [f'True Negative\n{tn}\n(Human → Human)',
     f'False Positive\n{fp}\n(Human → AI)'],
    [f'False Negative\n{fn}\n(AI → Human)',
     f'True Positive\n{tp}\n(AI → AI)']
])

sns.heatmap(cm, annot=labels, fmt='', cmap='Blues',
            xticklabels=['Predicted: Human', 'Predicted: AI'],
            yticklabels=['Actual: Human', 'Actual: AI'],
            linewidths=2, linecolor='white',
            ax=ax, cbar_kws={'shrink': 0.8},
            annot_kws={'size': 10, 'weight': 'bold'})

ax.set_title(f'Confusion Matrix — {model_name}\nTextDetector Project',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Predicted Label', fontsize=11, labelpad=10)
ax.set_ylabel('Actual Label', fontsize=11, labelpad=10)
ax.tick_params(axis='both', labelsize=10)

accuracy = (tp + tn) / (tp + tn + fp + fn) * 100
fig.text(0.5, 0.01, f'Overall Accuracy: {accuracy:.2f}%',
         ha='center', fontsize=10, style='italic', color='#555555')

plt.tight_layout(rect=[0, 0.04, 1, 1])
save_path = 'data/charts/chart2_confusion_matrix.png'
plt.savefig(save_path, dpi=150,
            bbox_inches='tight', facecolor='#F8F9FA')
print(f"\nChart 2 saved: {save_path}")
plt.close()
