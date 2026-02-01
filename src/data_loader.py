import pandas as pd

# ==========================================
# 配置路径 (根据你的项目结构调整)
# ==========================================
# 假设脚本在 notebooks 目录下，数据在 ../data/raw 下
DATA_PATH_FEATURES = "/Users/zhongshan/blockchain-anomaly-detection/data/raw/elliptic_txs_features.csv"
DATA_PATH_CLASSES = "/Users/zhongshan/blockchain-anomaly-detection/data/raw/elliptic_txs_classes.csv"


def load_and_preprocess_data():
    print("正在加载数据...")

    # 1. 加载 标签 (Classes)
    # 包含两列: txId (交易ID), class (类别: 1=非法, 2=合法, unknown=未知)
    df_classes = pd.read_csv(DATA_PATH_CLASSES)

    # 2. 加载 特征 (Features)
    # 注意：源文件没有表头 (Header)，我们需要手动指定
    # 第0列是 txId，第1列是 time_step，后面是165个匿名特征
    df_features = pd.read_csv(DATA_PATH_FEATURES, header=None)

    # 3. 给特征表重命名列名
    # 生成列名: ['txId', 'time_step', 'feat_0', 'feat_1', ..., 'feat_164']
    col_names = ['txId', 'time_step'] + [f'feat_{i}' for i in range(165)]
    df_features.columns = col_names

    print(f"原始特征加载完成，形状: {df_features.shape}")
    print(f"原始标签加载完成，形状: {df_classes.shape}")

    # 4. 合并数据 (Merge)
    # 根据 'txId' 把标签拼接到特征表后面
    print("正在合并表格...")
    df_merged = pd.merge(df_features, df_classes, on="txId", how="left")

    # 5. 数据清洗 (Cleaning)
    # 坑点：'class' 列里的数据是字符串类型的 "1", "2", "unknown"

    # 5.1 移除 'unknown' 标签的数据
    # 在有监督学习中，我们通常只训练确定的黑/白样本
    df_clean = df_merged[df_merged['class'] != "unknown"].copy()

    # 5.2 标签映射 (Label Mapping) 为 XGBoost 可读格式
    # 原始定义: '1' = 非法 (Illicit), '2' = 合法 (Licit)
    # 转换目标: 1 = 异常 (Positive Class), 0 = 正常 (Negative Class)
    df_clean['label'] = df_clean['class'].map({'1': 1, '2': 0})

    # 删除原始的 'class' 列，只留数字型的 'label'
    df_clean = df_clean.drop(columns=['class'])

    print("\n" + "=" * 30)
    print("数据预处理完成！")
    print(f"最终数据形状: {df_clean.shape}")
    print(f"非法交易(Label=1): {df_clean[df_clean['label'] == 1].shape[0]} 笔")
    print(f"合法交易(Label=0): {df_clean[df_clean['label'] == 0].shape[0]} 笔")
    print("=" * 30)

    return df_clean


# ==========================================
# 执行并查看结果
# ==========================================
if __name__ == "__main__":
    df = load_and_preprocess_data()

    # 简单看一眼前5行
    print("\n数据预览 (前5行):")
    print(df.head())

    # 保存一下清洗后的中间版数据 (可选，方便下次直接读)
    # df.to_csv("../data/processed/clean_elliptic.csv", index=False)