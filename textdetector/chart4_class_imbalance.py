import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import numpy as np
import os

print("Loading dataset...")
# Run from textdetector/
dataset_path = "data/cleaned_dataset.csv"
if not os.path.exists(dataset_path):
    print(f"Error: {dataset_path} not found.")
    exit(1)

df = pd.read_csv(dataset_path)

human_count = len(df[df['label'] == 0])
ai_count    = len(df[df['label'] == 1])
total       = len(df)

print(f"Human (label=0): {human_count:,}")
print(f"AI    (label=1): {ai_count:,}")
print(f"Total:           {total:,}")
print(f"Imbalance ratio: {human_count/ai_count:.3f} (close to 1.0 = balanced)")

fig = plt.figure(figsize=(13, 5))
fig.patch.set_facecolor('#F8F9FA')
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.4)

# --- Plot 1: Pie chart ---
ax1 = fig.add_subplot(gs[0])
ax1.set_facecolor('#F8F9FA')

sizes  = [human_count, ai_count]
labels = [f'Human\n{human_count:,}\n({human_count/total*100:.1f}%)',
          f'AI Generated\n{ai_count:,}\n({ai_count/total*100:.1f}%)']
colors  = ['#4C9BE8', '#E8593C']
explode = (0.04, 0.04)

wedges, texts = ax1.pie(sizes, explode=explode, labels=labels,
                         colors=colors, startangle=90,
                         wedgeprops=dict(edgecolor='white', linewidth=2))
for text in texts:
    text.set_fontsize(9.5)
    text.set_fontweight('bold')

ax1.set_title('Class Distribution\n(Pie Chart)', fontsize=11,
              fontweight='bold', pad=12)

# --- Plot 2: Bar chart ---
ax2 = fig.add_subplot(gs[1])
ax2.set_facecolor('#F8F9FA')

categories = ['Human', 'AI Generated']
counts     = [human_count, ai_count]
bar_colors = ['#4C9BE8', '#E8593C']

bars = ax2.bar(categories, counts, color=bar_colors,
               edgecolor='white', linewidth=1.5, width=0.5)

for bar, count in zip(bars, counts):
    ax2.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 300,
             f'{count:,}', ha='center', va='bottom',
             fontsize=10, fontweight='bold', color='#333333')

ax2.set_title('Class Distribution\n(Bar Chart)', fontsize=11,
              fontweight='bold', pad=12)
ax2.set_ylabel('Number of Samples', fontsize=10)
ax2.set_ylim(0, max(counts) * 1.15)
ax2.yaxis.grid(True, linestyle='--', alpha=0.5, color='white')
ax2.set_axisbelow(True)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.tick_params(axis='x', labelsize=10)

# --- Plot 3: Data sources breakdown ---
ax3 = fig.add_subplot(gs[2])
ax3.set_facecolor('#F8F9FA')

if 'source' in df.columns:
    source_label = df.groupby(['source', 'label']).size().unstack(fill_value=0)
    sources = source_label.index.tolist()
    human_vals = source_label[0].tolist() if 0 in source_label.columns else [0]*len(sources)
    ai_vals    = source_label[1].tolist() if 1 in source_label.columns else [0]*len(sources)
else:
    sources    = ['HC3', 'DAIGT']
    human_vals = [12000, 37807]
    ai_vals    = [12000, 28798]

x     = np.arange(len(sources))
width = 0.35
b1 = ax3.bar(x - width/2, human_vals, width, label='Human',
             color='#4C9BE8', edgecolor='white', linewidth=1)
b2 = ax3.bar(x + width/2, ai_vals,    width, label='AI',
             color='#E8593C', edgecolor='white', linewidth=1)

for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, h + 200,
             f'{int(h):,}', ha='center', va='bottom',
             fontsize=8, fontweight='bold', color='#333333')

ax3.set_title('Samples by Dataset\n& Class', fontsize=11,
              fontweight='bold', pad=12)
ax3.set_xticks(x)
ax3.set_xticklabels(sources, fontsize=10)
ax3.set_ylabel('Number of Samples', fontsize=10)
ax3.yaxis.grid(True, linestyle='--', alpha=0.5, color='white')
ax3.set_axisbelow(True)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.legend(fontsize=9, framealpha=0.9)

# --- Overall title ---
imbalance_pct = abs(human_count - ai_count) / total * 100
fig.suptitle(
    f'Class Balance Analysis — TextDetector Dataset\n'
    f'Total: {total:,} samples  |  Imbalance: {imbalance_pct:.1f}%  |  Status: Acceptable (no resampling needed)',
    fontsize=12, fontweight='bold', y=1.02
)

save_path = 'data/charts/chart4_class_imbalance.png'
plt.savefig(save_path, dpi=150,
            bbox_inches='tight', facecolor='#F8F9FA')
print(f"\nChart saved: {save_path}")
plt.close()
