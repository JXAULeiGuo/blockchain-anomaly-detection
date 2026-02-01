import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import os
import sys

# 配置路径
DATA_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/processed/elliptic_with_graph_features.csv"
RESULTS_DIR = "../results/figures"

# 确保结果输出目录存在
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)


def explain_model():
    print("Loading data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: File {DATA_PATH} not found.")
        return

    df = pd.read_csv(DATA_PATH)

    # 时间序列切分 (保持与训练时一致)
    TRAIN_END_STEP = 34
    drop_cols = ['txId', 'class', 'label', 'time_step']

    X_train = df[df['time_step'] <= TRAIN_END_STEP].drop(columns=drop_cols, errors='ignore')
    y_train = df[df['time_step'] <= TRAIN_END_STEP]['label']

    X_test = df[df['time_step'] > TRAIN_END_STEP].drop(columns=drop_cols, errors='ignore')
    # y_test 在解释阶段不需要，只需要 X_test 计算 SHAP

    print(f"Training model for interpretation...")
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # -------------------------------------------------------
    # 1. XGBoost 内置特征重要性 (Feature Importance)
    # -------------------------------------------------------
    print("Generating Feature Importance plot...")
    plt.figure(figsize=(10, 8))
    # type='gain' 表示特征带来的平均信息增益
    sorted_idx = model.feature_importances_.argsort()
    # 为了展示清晰，只画出最重要的前 20 个特征
    top_20_idx = sorted_idx[-20:]

    plt.barh(X_train.columns[top_20_idx], model.feature_importances_[top_20_idx])
    plt.xlabel("XGBoost Feature Importance (Gain)")
    plt.title("Top 20 Important Features")

    save_path_imp = os.path.join(RESULTS_DIR, "feature_importance.png")
    plt.tight_layout()
    plt.savefig(save_path_imp)
    print(f"Saved: {save_path_imp}")
    plt.close()

    # -------------------------------------------------------
    # 2. SHAP 值分析 (SHAP Values) - 深度解释
    # -------------------------------------------------------
    print("Calculating SHAP values (this may take a minute)...")

    # 使用 TreeExplainer 加速计算
    explainer = shap.TreeExplainer(model)

    # 为了速度，只计算测试集前 1000 个样本的 SHAP 值
    # 如果机器性能足够，可以去掉切片 [:1000]
    shap_values = explainer.shap_values(X_test.iloc[:1000])

    # 绘制 SHAP Summary Plot (蜂群图)
    plt.figure()
    shap.summary_plot(shap_values, X_test.iloc[:1000], show=False)

    save_path_shap = os.path.join(RESULTS_DIR, "shap_summary.png")
    plt.tight_layout()
    plt.savefig(save_path_shap)
    print(f"Saved: {save_path_shap}")
    plt.close()

    print("Interpretation complete.")


if __name__ == "__main__":
    explain_model()