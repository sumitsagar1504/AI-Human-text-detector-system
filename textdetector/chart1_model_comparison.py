import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# Ensure we are in the right directory context for saving
# The script will be run from textdetector/
models = ['Logistic\nRegression', 'Random\nForest', 'LightGBM', 'SVM\n(RBF Kernel)']
accuracy = [82.88, 91.23, 91.48, 91.55]
f1_score = [82.50, 91.10, 91.30, 90.59]
roc_auc  = [89.20, 97.10, 97.30, 97.45]

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor('#F8F9FA')
ax.set_facecolor('#F8F9FA')

bars1 = ax.bar(x - width, accuracy, width, label='Accuracy (%)',
               color='#4C9BE8', edgecolor='white', linewidth=0.8)
bars2 = ax.bar(x,          f1_score, width, label='F1 Score (%)',
               color='#56C596', edgecolor='white', linewidth=0.8)
bars3 = ax.bar(x + width,  roc_auc,  width, label='ROC-AUC (%)',
               color='#F4A636', edgecolor='white', linewidth=0.8)

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8.5, fontweight='bold',
                    color='#333333')

ax.set_xlabel('Model', fontsize=12, labelpad=10)
ax.set_ylabel('Score (%)', fontsize=12, labelpad=10)
ax.set_title('Model Performance Comparison\nTextDetector — AI vs Human Text Detection',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10)
ax.set_ylim(75, 102)
ax.yaxis.grid(True, linestyle='--', alpha=0.6, color='white')
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(fontsize=10, loc='lower right',
          framealpha=0.9, edgecolor='#CCCCCC')

best_idx = accuracy.index(max(accuracy))
ax.get_xticklabels()[best_idx].set_color('#E8593C')
ax.get_xticklabels()[best_idx].set_fontweight('bold')

plt.tight_layout()

# Save to data/charts/
save_path = 'data/charts/chart1_model_comparison.png'
plt.savefig(save_path, dpi=150,
            bbox_inches='tight', facecolor='#F8F9FA')
print(f"Chart 1 saved: {save_path}")
plt.close()
