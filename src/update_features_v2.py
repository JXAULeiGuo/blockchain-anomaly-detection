import pandas as pd
import numpy as np

# 路径配置
INPUT_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/processed/elliptic_with_graph_features.csv"
OUTPUT_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/processed/elliptic_with_graph_features.csv"  # 覆盖原文件


def add_contextual_features():
    print(f" Loading data from {INPUT_PATH}...")
    df = pd.read_csv(INPUT_PATH)

    print(" Adding Scheme A: Contextual Features...")

    # 1. 计算每个时间步(Time Step)的均值和标准差
    # feat_0 通常代表交易金额
    step_stats = df.groupby('time_step')['feat_0'].agg(['mean', 'std']).reset_index()
    step_stats.columns = ['time_step', 'step_mean', 'step_std']

    # 2. 合并统计数据
    df = df.merge(step_stats, on='time_step', how='left')

    # 3. 构造新特征
    # Z-score: 这笔金额相对于当前时间步的偏离程度
    df['amount_zscore'] = (df['feat_0'] - df['step_mean']) / (df['step_std'] + 1e-6)
    # Ratio: 这笔金额是平均值的多少倍
    df['amount_ratio'] = df['feat_0'] / (df['step_mean'] + 1e-6)

    # 4. 清理中间列
    df = df.drop(columns=['step_mean', 'step_std'])

    print(f" Features added. New shape: {df.shape}")
    print("   (Added: amount_zscore, amount_ratio)")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f" Saved updated data to {OUTPUT_PATH}")


if __name__ == "__main__":
    add_contextual_features()