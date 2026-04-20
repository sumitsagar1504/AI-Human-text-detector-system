import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np

fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor('#F8F9FA')
ax.set_facecolor('#F8F9FA')
ax.axis('off')

stages = [
    {
        'title': 'Raw Data',
        'lines': ['HC3: 24,322 rows', 'DAIGT: 44,868 rows', 'Total: 69,190 rows'],
        'color': '#D0E8FF', 'border': '#4C9BE8'
    },
    {
        'title': 'After Merging',
        'lines': ['Standardized format', 'text + label columns', '69,190 rows'],
        'color': '#D0F0E0', 'border': '#56C596'
    },
    {
        'title': 'After Cleaning',
        'lines': ['Removed URLs & noise', 'Removed duplicates', '90,605 rows*'],
        'color': '#FFF0CC', 'border': '#F4A636'
    },
    {
        'title': 'Feature Engineering',
        'lines': ['13 features extracted', 'Entropy, readability', 'Burstiness, vocab'],
        'color': '#FFE0D0', 'border': '#E8593C'
    },
    {
        'title': 'Model Ready',
        'lines': ['20,000 sample used', '80/20 train-test split', 'StandardScaler applied'],
        'color': '#E8D8F8', 'border': '#9B72D8'
    },
]

box_w = 160
box_h = 110
gap   = 30
start_x = 30
start_y = 60

for i, stage in enumerate(stages):
    x = start_x + i * (box_w + gap)
    y = start_y

    rect = mpatches.FancyBboxPatch(
        (x, y), box_w, box_h,
        boxstyle="round,pad=5",
        facecolor=stage['color'],
        edgecolor=stage['border'],
        linewidth=2
    )
    ax.add_patch(rect)

    ax.text(x + box_w/2, y + box_h - 18,
            stage['title'],
            ha='center', va='center',
            fontsize=11, fontweight='bold',
            color='#222222')

    ax.plot([x + 15, x + box_w - 15],
            [y + box_h - 30, y + box_h - 30],
            color=stage['border'], linewidth=1.2, alpha=0.6)

    for j, line in enumerate(stage['lines']):
        ax.text(x + box_w/2, y + box_h - 48 - j*20,
                line,
                ha='center', va='center',
                fontsize=8.5, color='#444444')

    if i < len(stages) - 1:
        arrow_x_start = x + box_w + 4
        arrow_x_end   = x + box_w + gap - 4
        arrow_y       = y + box_h / 2
        ax.annotate('',
                    xy=(arrow_x_end, arrow_y),
                    xytext=(arrow_x_start, arrow_y),
                    arrowprops=dict(arrowstyle='->', color='#888888',
                                   lw=2.0))

ax.set_xlim(0, start_x + len(stages) * (box_w + gap) - gap + 20)
ax.set_ylim(20, start_y + box_h + 50)

ax.text((start_x + len(stages) * (box_w + gap)) / 2,
        start_y + box_h + 30,
        'Data Preprocessing Pipeline — TextDetector Project',
        ha='center', va='center',
        fontsize=13, fontweight='bold', color='#222222')

ax.text(start_x + 2 * (box_w + gap) + box_w/2,
        start_y - 18,
        '* HC3 flattened: human & AI answers split into separate rows',
        ha='center', va='center',
        fontsize=8, color='#888888', style='italic')

plt.savefig('data/charts/chart5_preprocessing_pipeline.png', dpi=150,
            bbox_inches='tight', facecolor='#F8F9FA')
print("Chart saved: data/charts/chart5_preprocessing_pipeline.png")
plt.close()
