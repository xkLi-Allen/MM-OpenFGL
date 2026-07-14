# GFT (Graph Foundation Model with Transferable Tree Vocabulary) for Federated Learning

本实现将GFT方法应用于联邦图学习场景。

## 概述

GFT通过预训练encoder和向量量化(VQ)模块来学习可迁移的图表示,然后在下游任务中使用这些预训练组件进行节点分类等任务。

### 主要组件

1. **预训练阶段** (`trainers/gft.py` - `GFTTrainer.pretrain()`)
   - 训练encoder和VQ模块
   - 使用多个重构损失:特征重构、拓扑重构、拓扑-语义重构、语义重构
   - 保存预训练模型到 `pretrain_model_path/clients_{num_clients}/`

2. **下游任务阶段** (`flcore/gft/client.py` 和 `server.py`)
   - 加载预训练的encoder和VQ
   - 使用两种预测方式:
     - **Prototype-based**: 使用VQ codes计算类原型,通过相似度进行分类
     - **Linear-based**: 使用线性分类器直接分类
   - 最终预测 = `(1 - trade_off) * proto_pred + trade_off * lin_pred`

## 使用方法

### 1. 配置参数

在配置文件中添加GFT相关参数:

```yaml
# 基本参数
fl_algorithm: gft
train_mode: gft

# 预训练参数
pretrain_model_path: "./pretrained_models"
force_pretrain: false  # 是否强制重新预训练

# GFT下游任务参数
no_proto_clf: false  # 是否禁用prototype-based分类
no_lin_clf: false    # 是否禁用linear-based分类
lambda_proto: 1.0    # prototype loss权重
lambda_act: 1.0      # activation loss权重
use_z_in_predict: false  # 在预测时使用原始embeddings而非codes
trade_off: 0.5       # prototype和linear预测的权衡参数
```

### 2. 运行训练

```bash
python main.py --config configs/your_gft_config.yaml
```

## 工作流程

1. **初始化** (`GFTTrainer.__init__`)
   - 创建VQ模块和预训练模型
   - 如果预训练模型不存在,执行预训练
   - 将预训练模型注入到clients和server

2. **预训练** (`GFTTrainer.pretrain`)
   - 在联邦学习设置下进行模型预训练
   - 每轮采样clients进行本地训练
   - Server聚合更新后的模型参数
   - 保存最佳模型

3. **下游任务训练** (`GFTClient.execute`)
   - 从训练数据计算类原型
   - 对每个epoch:
     - 前向传播获取embeddings
     - 计算prototype loss (如果启用)
     - 计算activation loss (如果启用)
     - 反向传播更新encoder和decoder

4. **联邦聚合** (`GFTServer.execute`)
   - 聚合encoder参数
   - 聚合linear decoder参数(如果启用)

## 参考

- 原始论文: [GFT: Graph Foundation Model with Transferable Tree Vocabulary](https://github.com/Zehong-Wang/GFT)
- 本实现将GFT扩展到联邦图学习场景

## 文件结构

```
mm_openfgl/
├── trainers/
│   └── gft.py                    # GFT训练器,包含预训练逻辑
├── flcore/
│   └── gft/
│       ├── __init__.py
│       ├── client.py             # GFT客户端,下游任务训练
│       └── server.py             # GFT服务器,参数聚合
└── model/
    ├── gft.py                    # GFT预训练模型
    └── vq.py                     # 向量量化模块
```
