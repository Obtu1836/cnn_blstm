# CNN-BiLSTM Time Series Imputation

本项目是一个基于 PyTorch 实现的时间序列数据补全方案。采用 **CNN + BiLSTM** 的混合网络结构，通过掩码训练（Masked Training）策略，使模型能够根据缺失值前后的上下文信息，自动填充（插值）时间序列中的空缺数据。

## 🚀 项目功能
- **混合模型架构**：结合了 CNN（局部特征提取）和 BiLSTM（长短期双向时序建模）。
- **掩码训练机制**：训练时随机模拟数据缺失，增强模型对不同位置缺失数据的泛化补全能力。
- **自动窗口规划**：根据数据缺失情况和连续非空段长度，自动建议最优的训练滑动窗口大小。
- **平滑预测策略**：推理时通过多偏移量采样并取平均值，减少预测结果的波动。

## 📂 文件结构
```text
.
├── net.py          # 网络模型定义 (CNN + BiLSTM)
├── train.py        # 训练流程控制 (Trainer 类)
├── predict.py      # 模型推理与结果生成 (Predictor 类)
├── utils.py        # 数据预处理、Loader 构建及滑动窗口计算工具
├── dataset.csv     # 示例数据集 (CSV 格式)
└── best.pt         # 训练完成保存的模型权重
```

## 🛠️ 模型架构
模型主要由三部分组成：
1. **CNN 层**：使用 `Conv1d` 提取多维时序在每个时间点上的特征表示。
2. **BiLSTM 层**：双向循环神经网络，同时获取时序的前向（Past）和后向（Future）依赖。
3. **全连接层**：将提取的深度时序特征映射回预测目标值。

## 📊 使用方法

### 1. 环境准备
确保已安装以下依赖：
```bash
pip install torch pandas numpy scikit-learn rich matplotlib
```

### 2. 模型训练
在 [train.py](train.py) 中配置数据集路径和列名，运行训练：
```python
# 示例配置
df = pd.read_csv('dataset.csv').iloc[:, 1:]
trainer = Trainer(device='cuda', df=df, col_name='a01') # col_name 为需要补全的列
trainer.fit(epochs=200, batch_size=64, cnn_hidden=128, lstm_hidden=256)
```

### 3. 数据补全 (预测)
在 [predict.py](predict.py) 中载入模型并对缺失段进行预测：
```python
# Predictor 会自动寻找 col_name 中的缺失值进行填充
predictor = Predictor(df, net, scaler, win_size=64)
results = predictor.predict_all_miss(df, 'a01')
```

## 💡 训练核心技巧
- **Masking 策略**：在训练阶段，程序会随机生成长度为窗口 1/4 到 1/2 的缺失块，并将对应位置设为 `0`（由于数据已标准化，`0` 即代表均值），强制模型学习利用周围非缺失点来恢复该区域。
- **损失函数**：仅针对被遮盖（Masked）的区域计算 `MSELoss`，确保模型专注于学习“填充”能力。

## 📈 效果验证
训练过程中生成的 `best.pt` 包含了模型权重以及 `StandardScaler` 归一化参数。建议通过 [predict.py](predict.py) 中的绘图逻辑对比真实值与补全值的拟合程度。

## 个人评价

最终生成的图片里 表明模型学习到了数据分布的规律 从画出缺失数据的线条中 可以看到线条的
起伏状态十分接近未缺失数据的线条 表明该模型具有一定的能力
缺点：1 存在跳空的现象 表明衔接的并不是非常顺滑 需要加入更多的措施 比如补偿措施 或者 更多的多窗口偏移 
     2 经多次 在不同位置实验 在数据波动大的地方 各种指标相对较好 在数据平缓的地方
      验证指标相对差   