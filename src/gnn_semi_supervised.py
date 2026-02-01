import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
import os
import time

# 路径配置
RAW_FEATURE_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/raw/elliptic_txs_features.csv"
RAW_CLASS_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/raw/elliptic_txs_classes.csv"
EDGE_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/raw/elliptic_txs_edgelist.csv"
MODEL_PATH = "/Users/zhongshan/blockchain-anomaly-detection/models/gat_semi_model.pth"

# 确保模型目录存在
if not os.path.exists("../models"):
    os.makedirs("../models")


class GAT(torch.nn.Module):
    def __init__(self, num_features, num_classes):
        super(GAT, self).__init__()
        # 使用多头注意力 (heads=4)
        self.conv1 = GATConv(num_features, 32, heads=4, dropout=0.5)
        # 输出层 heads=1
        self.conv2 = GATConv(32 * 4, num_classes, heads=1, concat=False, dropout=0.5)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)


def load_all_data():
    print("Loading ALL data (including Unknowns)...")

    # 1. 加载所有 Class 数据
    df_classes = pd.read_csv(RAW_CLASS_PATH)
    # 2. 加载所有 Feature 数据 (注意无表头)
    df_features = pd.read_csv(RAW_FEATURE_PATH, header=None)
    col_names = ['txId', 'time_step'] + [f'feat_{i}' for i in range(165)]
    df_features.columns = col_names

    # 3. 合并
    df_all = pd.merge(df_features, df_classes, on="txId", how="left")

    # 4. 处理标签：Unknown设为 -1 (在mask中过滤掉)
    # 映射: '1'(Illicit)->1, '2'(Licit)->0, 'unknown'->-1
    label_map = {'1': 1, '2': 0, 'unknown': -1}
    df_all['label'] = df_all['class'].map(label_map).fillna(-1)

    print(f"Total Nodes: {len(df_all)}")
    print(f"Labeled Nodes: {len(df_all[df_all['label'] != -1])}")

    return df_all


def train_semi_supervised():
    start_time = time.time()

    # === 1. 构建全量图 ===
    df_all = load_all_data()

    # 映射 txId 到 0...N 索引
    unique_ids = df_all['txId'].values
    id_map = {id: i for i, id in enumerate(unique_ids)}

    print("Loading Edges...")
    df_edges = pd.read_csv(EDGE_PATH)
    # 过滤掉不存在的边
    df_edges = df_edges[df_edges['txId1'].isin(unique_ids) & df_edges['txId2'].isin(unique_ids)]

    src = df_edges['txId1'].map(id_map).values
    dst = df_edges['txId2'].map(id_map).values
    edge_index = torch.tensor(np.array([src, dst]), dtype=torch.long)

    # 准备特征 X
    feature_cols = [f'feat_{i}' for i in range(165)]  # 使用原始的165维特征
    x = torch.tensor(df_all[feature_cols].values, dtype=torch.float)
    y = torch.tensor(df_all['label'].values, dtype=torch.long)

    # === 2. 创建半监督 Masks ===
    # 训练集: Time <= 34 AND Label != -1 (有标签)
    train_mask = (df_all['time_step'] <= 34) & (df_all['label'] != -1)
    # 验证集: Time > 34 AND Label != -1
    val_mask = (df_all['time_step'] > 34) & (df_all['label'] != -1)

    train_mask_t = torch.tensor(train_mask.values, dtype=torch.bool)
    val_mask_t = torch.tensor(val_mask.values, dtype=torch.bool)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.train_mask = train_mask_t
    data.val_mask = val_mask_t

    # === 3. 训练配置 ===
    # Mac MPS 加速
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = GAT(num_features=165, num_classes=2).to(device)
    data = data.to(device)

    # 类别权重 (只针对有标签的数据计算)
    y_train = y[train_mask]
    weight = torch.tensor([1.0, 9.0]).to(device)  # 简单加权
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

    print("Starting Semi-Supervised Training...")
    best_loss = float('inf')
    patience = 50
    patience_counter = 0

    for epoch in range(1001):  # 增加 Epochs 到 1000
        model.train()
        optimizer.zero_grad()
        out = model(data)

        # 关键点：Loss 只在 train_mask 上计算，但图卷积用到了全图信息！
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask], weight=weight)
        loss.backward()
        optimizer.step()

        # 验证
        model.eval()
        with torch.no_grad():
            out_val = model(data)
            val_loss = F.nll_loss(out_val[data.val_mask], data.y[data.val_mask], weight=weight)

        if epoch % 20 == 0:
            print(f'Epoch {epoch:4d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f}')

        # Early Stopping
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"Semi-Supervised Model saved to {MODEL_PATH}")
    print(f"Total Time: {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    train_semi_supervised()