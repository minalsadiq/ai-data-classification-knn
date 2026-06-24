#   DecodeLabs Industrial Training Kit | Batch 2026
#   Project 1: Data Classification 
#   Name  : Minal Sadiq
#   Concept :KNN on Iris Dataset, Model Training + Evaluation + 7 Graphs 

# ================================================================

# INSTALL COMMAND (run once in terminal) 
# pip install scikit-learn numpy matplotlib seaborn

# IMPORTS
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.datasets        import load_iris
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.metrics         import (confusion_matrix,
                                     f1_score,
                                     accuracy_score,
                                     precision_score,
                                     recall_score,
                                     classification_report)

# ================================================================
#  SECTION 1 — LOAD DATASET
print("=" * 60)
print("     DecodeLabs | Project 2 : Data Classification")

iris   = load_iris()
X      = iris.data          # 4 features  (measurements)
y      = iris.target        # 3 labels    (flower types)
names  = iris.target_names  # ['setosa', 'versicolor', 'virginica']
colors = ['#e74c3c', '#2ecc71', '#3498db']

print("\n  STEP 1 — Dataset Loaded")
print(f"    Samples   : {X.shape[0]}")
print(f"    Features  : {X.shape[1]}  →  {iris.feature_names}")
print(f"    Classes   : {names.tolist()}")

# ================================================================
#  SECTION 2 — FEATURE SCALING
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n   STEP 2 — Feature Scaling  (StandardScaler)")
print(f"    Before → range: {X[:,0].min():.1f}  to  {X[:,0].max():.1f}")
print(f"    After  → range: {X_scaled[:,0].min():.2f}  to  {X_scaled[:,0].max():.2f}")

# ================================================================
#  SECTION 3 — TRAIN / TEST SPLIT  (80 / 20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size    = 0.2,
    random_state = 42,
    shuffle      = True
)

print("\n   STEP 3 — Train / Test Split")
print(f"    Training samples : {X_train.shape[0]}  (80 %)")
print(f"    Testing  samples : {X_test.shape[0]}   (20 %)")

# ================================================================
#  SECTION 4 — BUILD & TRAIN KNN MODEL
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

print("\n STEP 4 — KNN Model Trained  (K = 5)")

# ================================================================
#  SECTION 5 — PREDICTIONS
predictions = model.predict(X_test)

print("\n  STEP 5 — Predictions on Test Data")
print(f"    Actual    : {list(y_test[:8])}")
print(f"    Predicted : {list(predictions[:8])}")

# ================================================================
#  SECTION 6 — EVALUATION METRICS
accuracy  = accuracy_score (y_test, predictions)
f1        = f1_score       (y_test, predictions, average='weighted')
precision = precision_score(y_test, predictions, average=None)
recall    = recall_score   (y_test, predictions, average=None)
f1_each   = f1_score       (y_test, predictions, average=None)
cm        = confusion_matrix(y_test, predictions)

print("\n STEP 6 — Evaluation Results")
print("─" * 50)
print(f"    ✅  Accuracy  :  {accuracy * 100:.2f} %")
print(f"    ✅  F1 Score  :  {f1:.4f}   (1.0 = perfect)")
print("─" * 50)
print("\n Classification Report :")
print(classification_report(y_test, predictions, target_names=names))

# ================================================================
#  SECTION 7 — PREDICT A BRAND NEW FLOWER
new_flower        = np.array([[5.1, 3.5, 1.4, 0.2]])
new_flower_scaled = scaler.transform(new_flower)
result            = model.predict(new_flower_scaled)

print("\n  STEP 7 — Predict a Brand New Flower")
print("─" * 50)
print("    Sepal Length=5.1  Sepal Width=3.5")
print("    Petal Length=1.4  Petal Width=0.2")
print(f"\n     Predicted  →  {names[result[0]].upper()}")
print("─" * 50)

# ================================================================
#  SECTION 8 — ALL 7 GRAPHS
print("\n  Drawing all 7 graphs …")

plt.rcParams.update({'font.size': 11})

#  GRAPH 1 : Confusion Matrix Heatmap 
fig1, ax1 = plt.subplots(figsize=(7, 6))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=names, yticklabels=names,
            linewidths=2, linecolor='white',
            annot_kws={"size": 18, "weight": "bold"}, ax=ax1)

ax1.set_title('Graph 1 — Confusion Matrix\n(Rows = Actual  |  Cols = Predicted)',
              fontsize=14, fontweight='bold', pad=12)
ax1.set_xlabel('Predicted Label', fontsize=12)
ax1.set_ylabel('Actual Label',    fontsize=12)
plt.tight_layout()
plt.savefig('graph1_confusion_matrix.png', dpi=150, bbox_inches='tight')
print("Graph 1 — Confusion Matrix")

#  GRAPH 2 : Accuracy vs K Value 
k_range    = range(1, 21)
train_acc  = []
test_acc   = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    train_acc.append(accuracy_score(y_train, knn.predict(X_train)))
    test_acc.append (accuracy_score(y_test,  knn.predict(X_test)))

fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(k_range, train_acc, 'o-', color='#3498db',
         linewidth=2.5, markersize=7, label='Training Accuracy')
ax2.plot(k_range, test_acc,  's-', color='#e74c3c',
         linewidth=2.5, markersize=7, label='Testing Accuracy')
ax2.axvline(x=5, color='#2ecc71', linestyle='--',
            linewidth=2.2, label='K = 5  (Our Model)')
ax2.fill_between(k_range, train_acc, test_acc, alpha=0.08, color='grey')
ax2.set_title('Graph 2 — Accuracy vs K Value  (Elbow Curve)',
              fontsize=14, fontweight='bold')
ax2.set_xlabel('K Value', fontsize=12)
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.set_ylim([0.85, 1.02])
ax2.set_xticks(list(k_range))
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('graph2_accuracy_vs_k.png', dpi=150, bbox_inches='tight')
print("Graph 2 — Accuracy vs K Value")

# GRAPH 3 : Feature Distribution Box Plot
fig3, axes3 = plt.subplots(2, 2, figsize=(12, 8))
axes3 = axes3.flatten()

for i, ax in enumerate(axes3):
    data_per_class = [X[:, i][y == c] for c in range(3)]
    bp = ax.boxplot(data_per_class, patch_artist=True,
                    medianprops=dict(color='black', linewidth=2.2))
    for patch, col in zip(bp['boxes'], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.set_title(iris.feature_names[i], fontsize=12, fontweight='bold')
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel('cm', fontsize=10)
    ax.grid(True, alpha=0.3)

patches3 = [mpatches.Patch(color=c, label=n, alpha=0.75)
            for c, n in zip(colors, names)]
fig3.legend(handles=patches3, loc='upper right', fontsize=11)
fig3.suptitle('Graph 3 — Feature Distribution per Class  (Box Plot)',
              fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('graph3_boxplot.png', dpi=150, bbox_inches='tight')
print("Graph 3 — Feature Box Plot")

# GRAPH 4 : Scatter Plot — Petal Features
fig4, ax4 = plt.subplots(figsize=(9, 6))

for i, (cls, col) in enumerate(zip(names, colors)):
    mask = y == i
    ax4.scatter(X[mask, 2], X[mask, 3],
                color=col, s=90, alpha=0.85,
                edgecolors='white', linewidth=0.6, label=cls)

ax4.set_title('Graph 4 — Petal Length  vs  Petal Width\n'
              '(Notice how clearly the 3 classes separate!)',
              fontsize=14, fontweight='bold')
ax4.set_xlabel('Petal Length (cm)', fontsize=12)
ax4.set_ylabel('Petal Width  (cm)', fontsize=12)
ax4.legend(fontsize=12)
ax4.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('graph4_scatter_petal.png', dpi=150, bbox_inches='tight')
print("Graph 4 — Scatter Plot")

#  GRAPH 5 : Precision / Recall / F1 Bar Chart 
x5    = np.arange(len(names))
width = 0.25

fig5, ax5 = plt.subplots(figsize=(11, 6))
b1 = ax5.bar(x5 - width, precision, width, label='Precision',
             color='#3498db', alpha=0.88, edgecolor='white')
b2 = ax5.bar(x5,          recall,   width, label='Recall',
             color='#2ecc71', alpha=0.88, edgecolor='white')
b3 = ax5.bar(x5 + width,  f1_each,  width, label='F1 Score',
             color='#e74c3c', alpha=0.88, edgecolor='white')

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width() / 2., h + 0.01,
                 f'{h:.2f}', ha='center', va='bottom',
                 fontsize=10, fontweight='bold')

ax5.set_title('Graph 5 — Precision,  Recall  &  F1 Score  per Class',
              fontsize=14, fontweight='bold')
ax5.set_xlabel('Flower Class', fontsize=12)
ax5.set_ylabel('Score  (0 → 1)', fontsize=12)
ax5.set_xticks(x5)
ax5.set_xticklabels(names, fontsize=12)
ax5.set_ylim([0, 1.18])
ax5.legend(fontsize=12)
ax5.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('graph5_metrics_bar.png', dpi=150, bbox_inches='tight')
print("Graph 5 — Metrics Bar Chart")

#  GRAPH 6 : Class Distribution Pie + Bar 
fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(13, 5))

counts  = [np.sum(y == i) for i in range(3)]
explode = (0.05, 0.05, 0.05)

wedges, texts, autotexts = ax6a.pie(
    counts, labels=names, colors=colors,
    autopct='%1.0f%%', startangle=90,
    explode=explode, shadow=True,
    textprops={'fontsize': 12})
for at in autotexts:
    at.set_fontweight('bold')
    at.set_fontsize(13)
ax6a.set_title('Full Dataset  (150 samples)', fontsize=13, fontweight='bold')

train_counts = [np.sum(y_train == i) for i in range(3)]
test_counts  = [np.sum(y_test  == i) for i in range(3)]
bw = 0.35
idx6 = np.arange(3)
ax6b.bar(idx6 - bw/2, train_counts, bw, label='Train  80 %',
         color=colors, alpha=0.85, edgecolor='white')
ax6b.bar(idx6 + bw/2, test_counts,  bw, label='Test   20 %',
         color=colors, alpha=0.4,  edgecolor='grey', linewidth=1.2)
ax6b.set_xticks(idx6)
ax6b.set_xticklabels(names, fontsize=11)
ax6b.set_ylabel('Number of Samples', fontsize=12)
ax6b.set_title('Train vs Test Split  per Class', fontsize=13, fontweight='bold')
ax6b.legend(fontsize=11)
ax6b.grid(True, alpha=0.3, axis='y')

fig6.suptitle('Graph 6 — Class Distribution', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('graph6_class_distribution.png', dpi=150, bbox_inches='tight')
print("Graph 6 — Class Distribution")

# GRAPH 7 : Actual vs Predicted 
fig7, ax7 = plt.subplots(figsize=(15, 4))
x_pts = np.arange(len(y_test))

ax7.scatter(x_pts, y_test,      color='#2ecc71', s=130, zorder=5,
            label='Actual',    marker='o',
            edgecolors='white', linewidth=0.8)
ax7.scatter(x_pts, predictions, color='#e74c3c', s=65,  zorder=6,
            label='Predicted', marker='x', linewidths=2.5)

wrong = np.where(y_test != predictions)[0]
if len(wrong) > 0:
    ax7.scatter(wrong, y_test[wrong], color='black', s=220, zorder=7,
                label='❌ Wrong Prediction', marker='*')
else:
    ax7.text(0.5, 0.05, '🎯  Zero Wrong Predictions!',
             transform=ax7.transAxes, fontsize=12,
             ha='center', color='green', fontweight='bold')

ax7.set_yticks([0, 1, 2])
ax7.set_yticklabels(names, fontsize=11)
ax7.set_xlabel('Test Sample Index', fontsize=12)
ax7.set_title('Graph 7 — Actual  vs  Predicted  (all 30 test samples)',
              fontsize=14, fontweight='bold')
ax7.legend(fontsize=11)
ax7.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('graph7_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
print("     Graph 7 — Actual vs Predicted")

# Show all graphs
plt.show()

# ================================================================
#  FINAL SUMMARY
# ================================================================
print("\n" + "=" * 60)
print("     PROJECT 2 SUMMARY")
print("=" * 60)
print(f"   Accuracy      :  {accuracy * 100:.2f} %")
print(f"   F1 Score      :  {f1:.4f}")
print(f"   Model         :  KNN  (K = 5)")
print(f"   Dataset       :  Iris  (150 samples, 3 classes)")
print(f"   Split         :  80 % train  /  20 % test")
print(f"   Graphs Saved  :  7 PNG files in your folder")
print("=" * 60)

