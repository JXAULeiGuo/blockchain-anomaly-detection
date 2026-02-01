import os

# --- 1. 强制禁用 Mac MPS 加速，只用 CPU (放在所有 torch 引用之前) ---
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import torch

# 强制让 torch 认为 MPS 不可用
if hasattr(torch.backends, 'mps'):
    torch.backends.mps.is_available = lambda: False

import pandas as pd
import numpy as np
import xgboost as xgb
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from sklearn.metrics import average_precision_score
import time

# ==========================================
# 配置路径
# ==========================================
RAW_FEATURE_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/raw/elliptic_txs_features.csv"
RAW_CLASS_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/raw/elliptic_txs_classes.csv"
EDGE_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/raw/elliptic_txs_edgelist.csv"
MODEL_PATH = "/Users/zhongshan/blockchain-anomaly-detection/models/gat_semi_model.pth"
PROCESSED_PATH = "/Users/zhongshan/blockchain-anomaly-detection/data/processed/elliptic_with_graph_features.csv"
TRAIN_END_STEP = 34


# ==========================================
# GAT 模型定义
# ==========================================
class GAT(torch.nn.Module):
    def __init__(self, num_features, num_classes):
        super(GAT, self).__init__()
        self.conv1 = GATConv(num_features, 32, heads=4, dropout=0.5)
        self.conv2 = GATConv(32 * 4, num_classes, heads=1, concat=False, dropout=0.5)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)


def get_gat_predictions():
    print("[1/3] Generating GAT predictions on FULL graph...")
    print("   -> Step 1: Loading Classes CSV...")
    df_classes = pd.read_csv(RAW_CLASS_PATH)

    print("   -> Step 2: Loading Features CSV (Float32 optimized)...")
    # 优化内存：直接读取为 float32
    df_features = pd.read_csv(RAW_FEATURE_PATH, header=None, dtype=np.float32)
    col_names = ['txId', 'time_step'] + [f'feat_{i}' for i in range(165)]
    df_features.columns = col_names

    print("   -> Step 3: Merging DataFrames...")
    # 转换 txId 类型以匹配 (int64)
    df_features['txId'] = df_features['txId'].astype(np.int64)
    df_all = pd.merge(df_features, df_classes, on="txId", how="left")

    print("   -> Step 4: Building Graph Edges...")
    unique_ids = df_all['txId'].values
    id_map = {id: i for i, id in enumerate(unique_ids)}

    df_edges = pd.read_csv(EDGE_PATH)
    # 过滤无效边
    df_edges = df_edges[df_edges['txId1'].isin(unique_ids) & df_edges['txId2'].isin(unique_ids)]

    src = df_edges['txId1'].map(id_map).values
    dst = df_edges['txId2'].map(id_map).values

    print("   -> Step 5: Converting to PyTorch Tensors (CPU)...")
    # 显式使用 numpy 转换
    edge_index_np = np.array([src, dst])
    edge_index = torch.tensor(edge_index_np, dtype=torch.long)

    feature_cols = [f'feat_{i}' for i in range(165)]
    x_np = df_all[feature_cols].values
    x = torch.tensor(x_np, dtype=torch.float)

    print("   -> Step 6: Initializing Model...")
    device = torch.device('cpu')  # 强制 CPU
    model = GAT(num_features=165, num_classes=2).to(device)

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return None

    print(f"   -> Step 7: Loading Weights from {MODEL_PATH}...")
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    print("   -> Step 8: Running Inference (Forward Pass)...")
    data = Data(x=x, edge_index=edge_index).to(device)

    with torch.no_grad():
        out = model(data)
        probs = torch.exp(out)[:, 1].numpy()

    print("   -> Inference Complete.")
    return pd.DataFrame({'txId': df_all['txId'], 'gnn_prob': probs})


def run_evaluation():
    # 1. 获取 GAT 预测
    try:
        df_gnn = get_gat_predictions()
    except Exception as e:
        print(f"\nCRITICAL ERROR in GAT Inference: {e}")
        return

    # 2. 运行 XGBoost
    print("\n[2/3] Running XGBoost and Aligning...")
    df = pd.read_csv(PROCESSED_PATH)

    train_mask = df['time_step'] <= TRAIN_END_STEP
    test_mask = df['time_step'] > TRAIN_END_STEP

    drop_cols = ['txId', 'class', 'label', 'time_step']
    X = df.drop(columns=drop_cols, errors='ignore')
    y = df['label']

    scale_pos_weight = (y[train_mask] == 0).sum() / (y[train_mask] == 1).sum()
    clf = xgb.XGBClassifier(n_estimators=100, max_depth=6, scale_pos_weight=scale_pos_weight, n_jobs=-1,
                            random_state=42)
    clf.fit(X[train_mask], y[train_mask])

    X_test = X[test_mask]
    y_test = y[test_mask]
    ids_test = df.loc[test_mask, 'txId']

    xgb_probs = clf.predict_proba(X_test)[:, 1]

    df_res = pd.DataFrame({
        'txId': ids_test.values,
        'label': y_test.values,
        'xgb_prob': xgb_probs
    })

    # 3. 融合
    print("[3/3] Calculating Final Scores...")
    df_res = pd.merge(df_res, df_gnn, on='txId', how='left')
    # 填充缺失值
    df_res['gnn_prob'] = df_res['gnn_prob'].fillna(df_res['xgb_prob'])

    xgb_preds = df_res['xgb_prob'].values
    gnn_preds = df_res['gnn_prob'].values
    final_preds = xgb_preds.copy()

    # 门控策略：在不确定区间引入 GAT
    uncertain_mask = (xgb_preds > 0.2) & (xgb_preds < 0.8)
    final_preds[uncertain_mask] = 0.7 * xgb_preds[uncertain_mask] + 0.3 * gnn_preds[uncertain_mask]

    ap_xgb = average_precision_score(df_res['label'], xgb_preds)
    ap_gnn = average_precision_score(df_res['label'], gnn_preds)
    ap_ens = average_precision_score(df_res['label'], final_preds)

    print("\n" + "=" * 45)
    print("      SEMI-SUPERVISED EXPERIMENT RESULTS      ")
    print("=" * 45)
    print(f"XGBoost Only (Baseline): {ap_xgb:.4f}")
    print(f"GAT (Semi-Supervised):   {ap_gnn:.4f}")
    print(f"Gated Ensemble (Final):  {ap_ens:.4f}")

    corr = np.corrcoef(xgb_preds, gnn_preds)[0, 1]
    print(f"\nModel Correlation: {corr:.4f}")


if __name__ == "__main__":
    run_evaluation()