import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# 1. 重新加载数据和模型（确保环境一致）
DATA_PATH = "../data/processed/elliptic_with_graph_features.csv"
df = pd.read_csv(DATA_PATH)

TRAIN_END_STEP = 34
drop_cols = ['txId', 'class', 'label', 'time_step']

# 准备测试集
X_test = df[df['time_step'] > TRAIN_END_STEP].drop(columns=drop_cols, errors='ignore')
y_test = df[df['time_step'] > TRAIN_END_STEP]['label']
# 保留原始信息以便查看 txId
test_metadata = df[df['time_step'] > TRAIN_END_STEP][['txId', 'label', 'in_degree', 'out_degree']]

# 2. 重新训练模型 (为了演示完整性，快速复现)
# 如果你有保存好的模型文件，也可以直接 load
print("Retraining model for analysis...")
X_train = df[df['time_step'] <= TRAIN_END_STEP].drop(columns=drop_cols, errors='ignore')
y_train = df[df['time_step'] <= TRAIN_END_STEP]['label']
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = xgb.XGBClassifier(
    n_estimators=100, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

# 3. 预测与错误提取
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# 将预测结果拼接到元数据上
analysis_df = test_metadata.copy()
analysis_df['pred_label'] = y_pred
analysis_df['pred_proba'] = y_proba

# 4. 提取 False Negatives (漏报：实际是1，预测是0)
fn_df = analysis_df[(analysis_df['label'] == 1) & (analysis_df['pred_label'] == 0)]
# 提取 True Positives (抓对：实际是1，预测是1)
tp_df = analysis_df[(analysis_df['label'] == 1) & (analysis_df['pred_label'] == 1)]

print("\n=== Failure Analysis Report ===")
print(f"Total Illicit Transactions: {len(tp_df) + len(fn_df)}")
print(f"Caught (TP): {len(tp_df)}")
print(f"Missed (FN): {len(fn_df)}")

# 5. 对比分析：漏掉的坏人 vs 抓住的坏人
# 看看它们在图特征上有没有区别？
print("\n--- Comparison: Mean Graph Features ---")
comparison = pd.DataFrame({
    'Caught Bad Guys (TP)': tp_df[['in_degree', 'out_degree']].mean(),
    'Missed Bad Guys (FN)': fn_df[['in_degree', 'out_degree']].mean()
})
print(comparison)

# 6. 可视化概率分布
plt.figure(figsize=(10, 6))
sns.histplot(tp_df['pred_proba'], color='green', label='Caught (TP)', alpha=0.5, bins=20)
sns.histplot(fn_df['pred_proba'], color='red', label='Missed (FN)', alpha=0.5, bins=20)
plt.axvline(0.5, color='black', linestyle='--')
plt.title("Prediction Probability Distribution: Caught vs Missed Illicit Txs")
plt.xlabel("Model Probability (Likelihood of being Illicit)")
plt.legend()
plt.show()

# 7. 输出几个典型的漏报案例 ID，方便去区块链浏览器查（虽然是匿名的）
print("\n--- Top 5 Most Confusing False Negatives (Low Prob) ---")
# 找出模型认为"最像好人"的坏人 (概率最低)
print(fn_df.sort_values('pred_proba').head(5))