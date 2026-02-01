文件主题：
在一周的时间学习跑区块链的实验，给出一个行动计划，目前做的领域是区块链网络的异常检测，
技术选型是xgboost（可以是其他或者加上其他算法/模型进行）

7天冲刺计划：
核心策略
数据集： 不要自己爬取数据（耗时），直接使用学术界经典的公开数据集（如 Elliptic 或 Ethereum Fraud Detection Dataset）。

特征工程： 这是成败关键。XGBoost 处理表格数据很强，但区块链本质是图结构，你需要手动提取图特征。

模型对比： 以 XGBoost 为主，引入 LightGBM（速度更快）或 Isolation Forest（无监督）作为对比。

第一阶段：数据准备与理解 (Day 1-2)
Day 1: 确定问题与获取数据
目标：下载数据集并理解其业务含义。

行动：

选择数据集（二选一）：

Elliptic Data Set (比特币)：最经典的图分类数据集。包含20万+节点（交易），标记为“非法（Illicit）”、“合法（Licit）”或“未知”。特征已经匿名化。

Ethereum Fraud Detection Dataset (以太坊)：Kaggle上有多个版本，针对账户是否存在欺诈行为。

环境搭建：安装 Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib/Seaborn。

数据加载：编写脚本读取 CSV，查看数据基本信息（行数、列数、标签分布）。

关键点：注意**类别不平衡（Class Imbalance）**问题。通常非法交易只占极小比例（<10%），这决定了后续必须使用特定的评估指标。

Day 2: 探索性数据分析 (EDA)
目标：通过可视化理解数据分布，发现异常模式。

行动：

分布分析：画出正负样本的比例。

相关性热力图：查看哪些匿名特征与“非法”标签相关性最高。

时间序列分析：如果数据集包含时间戳（Time step），观察非法交易是否集中在特定时间段。

数据清洗：处理缺失值（如有），处理无穷大数值。

第二阶段：特征工程与模型构建 (Day 3-4)
Day 3: 特征工程 (Feature Engineering) —— 重中之重
由于 XGBoost 不能直接处理“图（Graph）”结构，你需要把图的拓扑信息转化为表格特征。

目标：让模型“看见”交易网络及其邻居的信息。

行动：

基础特征：交易金额、交易费用、Gas Price（如果是以太坊）。

图拓扑特征 (手动提取)：

度（Degree）：该节点的入度（收钱次数）和出度（转钱次数）。

邻居聚合：邻居节点的平均交易金额、邻居中“非法”节点的比例（如果部分已知）。

环路检测：是否存在短时间内 A->B->C->A 的洗钱回路（可选，较复杂）。

时间特征：交易频率、距离上一次交易的时间间隔。

Day 4: 构建 XGBoost 基线模型
目标：跑通第一个模型，得到基准分数。

行动：

数据切分：注意！ 区块链数据具有时间属性，严禁使用随机切分 (Random Split)，否则会发生未来数据泄露。请使用时间序列切分 (Time-based Split)（例如前80%的时间步做训练，后20%做测试）。

模型训练：

Python

import xgboost as xgb
# 针对不平衡数据，设置 scale_pos_weight
model = xgb.XGBClassifier(
    objective='binary:logistic',
    scale_pos_weight=9, # 假设负样本是正样本的9倍
    max_depth=6,
    learning_rate=0.1
)
model.fit(X_train, y_train)
初步评估：查看 Accuracy（准确率）。提示：准确率通常很高但无意义，不要被它骗了。

第三阶段：优化、对比与解释 (Day 5-6)
Day 5: 评估优化与模型对比
目标：使用正确的指标，并尝试超越 XGBoost。

行动：

核心指标：

Precision-Recall AUC (PR-AUC)：这是针对不平衡数据的黄金指标。

F1-Score：综合精确率和召回率。

Confusion Matrix：看清楚模型把多少坏人漏掉了（False Negative）。

模型对比：

LightGBM：尝试用 LightGBM 跑同样的数据，对比训练速度和精度。

Isolation Forest (孤立森林)：尝试无监督方法。假设没有标签，看能否通过异常分数（Anomaly Score）筛出那些非法交易。

调参：使用 GridSearch 或 Optuna 对 XGBoost 进行超参数微调。

Day 6: 模型解释性 (Explainability)
在区块链安全领域，你必须告诉业务方“为什么”你认为这笔交易是异常的。

目标：打开黑盒。

行动：

Feature Importance：打印 XGBoost 的特征重要性排序，找出最关键的特征（是金额大？还是频繁转账？）。

SHAP Values：使用 shap 库。它可以针对单笔交易给出解释。例如：“这笔交易被判定为洗钱，主要因为它在短时间内进行了高频小额转账。”

第四阶段：复盘与产出 (Day 7)
Day 7: 撰写报告与总结
目标：沉淀知识，形成可展示的成果。

行动：

整理代码：将 Jupyter Notebook 整理干净，添加注释。

撰写实验报告：

问题定义。

数据处理与特征工程思路。

模型对比结果（表格形式：XGBoost vs LightGBM）。

关键发现（例如：发现非法交易更倾向于拥有高入度）。

下一步思考：如果时间允许，思考如何引入 GNN (图神经网络)，如 GCN 或 GAT，这是目前学术界处理此类问题的 SOTA (State-of-the-art) 方法。
类别,工具/库,用途
数据处理,"Pandas, NumPy",表格数据清洗与聚合
机器学习,"Scikit-learn, XGBoost, LightGBM",模型训练与评估
可视化,"Matplotlib, Seaborn",数据分布分析
模型解释,SHAP,解释模型预测原因
图处理(可选),NetworkX,提取网络拓扑特征

需要注意的坑 (Tips)
数据泄露 (Data Leakage)：再次强调，切分训练集/测试集时，一定要按时间顺序切分。不要把未来的交易信息拿来预测过去。

标签缺失：很多区块链数据集有大量“Unknown”标签。初学者建议先扔掉 Unknown，只做有监督学习（Illicit vs Licit）。进阶做法是用半监督学习处理 Unknown。

过拟合：树模型容易过拟合，务必使用 Early Stopping。

目录结果已经准备好：
blockchain-anomaly-detection/   <-- 项目根目录
│
├── 📂 data/                    <-- 数据存放区（严禁上传到GitHub）
│   ├── raw/                    <-- 原始数据 (如 Elliptic.csv)，永远不要修改它
│   └── processed/              <-- 清洗后、提取了图特征的中间数据 (train.csv, test.csv)
│
├── 📂 notebooks/               <-- Jupyter Notebooks，用于快速实验和可视化
│   ├── 01_eda_distribution.ipynb      <-- 数据分布、正负样本比例、关联分析
│   ├── 02_graph_feature_extract.ipynb <-- 核心：提取度、邻居聚合等图特征
│   ├── 03_xgboost_training.ipynb      <-- 训练模型、调参
│   └── 04_model_evaluation.ipynb      <-- 绘制混淆矩阵、PR曲线、SHAP分析
│
├── 📂 src/                     <-- 源代码（将Notebook里的核心代码封装成函数）
│   ├── __init__.py
│   ├── data_loader.py          <-- 数据加载脚本（处理时间切分）
│   ├── features.py             <-- 特征工程脚本（这是你项目的核心资产）
│   ├── trainer.py              <-- 封装 XGBoost 训练逻辑
│   └── utils.py                <-- 通用工具（如评估指标计算函数）
│
├── 📂 models/                  <-- 保存训练好的模型文件
│   └── xgb_baseline_v1.json    <-- XGBoost 模型文件
│
├── 📂 results/                 <-- 存放输出的图表和报告
│   ├── figures/                <-- 特征重要性图、PR曲线图
│   └── errors/                 <-- 预测错误的案例分析（Bad Cases）
│
├── requirements.txt            <-- 依赖包列表 (xgboost, pandas, shap, networkx...)
└── README.md                   <-- 项目说明书 (记录你的实验思路和结论)


关键文件说明
为了让你能在7天内高效产出，我解释一下几个关键文件应该写什么：

1. notebooks/02_graph_feature_extract.ipynb (最关键的实验场)
用途：因为原始数据可能只有“交易金额”和“时间”，XGBoost 看不懂图结构。你必须在这里做实验，把“图”变成“表”。

内容：

引入 networkx 库构建图。

计算每个节点的 in_degree (入度) 和 out_degree (出度)。

计算邻居的平均交易额（例如：我的邻居是不是都是大额交易？）。

将这些新特征 merge 回原本的 DataFrame。

2. src/features.py (整理后的代码)
用途：当你在 Notebook 里测试好特征提取逻辑后，把代码复制粘贴到这里整理成函数。这样你的 Notebook 3 就会很干净。
3. models/ (版本控制)
用途：你可能会尝试很多次参数。不要覆盖之前的模型。

命名建议：使用 算法_日期_版本.json 的格式，例如：

xgb_baseline_20231024.json

xgb_tuned_maxdepth8_20231025.json

lgbm_comparison_20231026.txt