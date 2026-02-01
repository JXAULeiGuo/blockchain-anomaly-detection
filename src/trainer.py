import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. 加载经过特征增强的数据
# ==========================================
DATA_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/processed/elliptic_with_graph_features.csv"
print(" 正在加载训练数据...")
df = pd.read_csv(DATA_PATH)
print(f" 数据加载完成，形状: {df.shape}")

# ==========================================
# 2. 时间序列切分 (Time-series Split)
# ==========================================
# 这是一个极其重要的步骤！
# 区块链数据是有时间顺序的。我们不能随机打乱(shuffle)。
# 策略：前35个时间步用于训练，后14个时间步用于测试 (大约 7:3 的比例)

TRAIN_END_STEP = 34

print(f"\n 正在进行时间序列切分 (训练集: time_step 1-{TRAIN_END_STEP})...")

# 训练集
X_train = df[df['time_step'] <= TRAIN_END_STEP].drop(columns=['txId', 'label', 'time_step'])
y_train = df[df['time_step'] <= TRAIN_END_STEP]['label']

# 测试集
X_test = df[df['time_step'] > TRAIN_END_STEP].drop(columns=['txId', 'label', 'time_step'])
y_test = df[df['time_step'] > TRAIN_END_STEP]['label']

print(f"训练集大小: {X_train.shape} (正样本数: {y_train.sum()})")
print(f"测试集大小: {X_test.shape} (正样本数: {y_test.sum()})")

# ==========================================
# 3. 配置与训练 XGBoost
# ==========================================
print("\n 开始训练 XGBoost 模型...")

# 自动计算 scale_pos_weight
# 公式: 负样本数量 / 正样本数量
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f" 以此处理类别不平衡，设置 scale_pos_weight = {scale_pos_weight:.2f}")

model = xgb.XGBClassifier(
    n_estimators=100,     # 树的数量
    max_depth=6,          # 树的深度，防止过拟合
    learning_rate=0.1,    # 学习率
    subsample=0.8,        # 每次训练只用80%的数据，防止过拟合
    colsample_bytree=0.8, # 每次训练只用80%的特征
    scale_pos_weight=scale_pos_weight, # 核心：让模型更关注"非法交易"
    random_state=42,
    n_jobs=-1             # 使用所有CPU核心
)

model.fit(X_train, y_train)
print(" 模型训练完成！")

# ==========================================
# 4. 模型评估 (Evaluation)
# ==========================================
print("\n模型评估报告 (测试集):")

# 预测
y_pred = model.predict(X_test)
# 预测概率 (用于计算 AUC)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# 1. 基础指标
print(classification_report(y_test, y_pred, target_names=['Legit (0)', 'Illicit (1)']))

# 2. 混淆矩阵 (Confusion Matrix)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted Legit', 'Predicted Illicit'],
            yticklabels=['Actual Legit', 'Actual Illicit'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# 3. 核心指标: Precision-Recall AUC
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
print(f" Precision-Recall AUC: {pr_auc:.4f}")
print("(PR-AUC 是不平衡数据集中最重要的指标，越接近 1 越好)")