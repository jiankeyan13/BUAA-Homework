# 英文虚假新闻二分类 · BiLSTM 实验代码与复现指南

基于 Khan 等（2021）Combined Corpus，使用 PyTorch 实现 BiLSTM 文本分类，并在 4 张 RTX 4090 D 上完成了数据清洗策略、序列截断方式、模型结构及训练样本规模的系统对比实验。

## 目录结构

- `data_utils.py`: 分片文本级拼接（保留首片表头、保留跨片换行、按列名解析，校验 79,522 / 7,011 条）、4 种清洗与分词模式、仅在训练集拟合的词表（Vocabulary）与序列编码器
- `model.py`: PyTorch 版 BiLSTM 模型（`last` 作者原版基线 / `pool` 掩码均值+最大池化 / `attn` 加性注意力）
- `prepare_data.py`: 数据合并校验、数据集 EDA 统计与分词缓存生成
- `train_eval.py`: 单组实验训练、验证集早停与学习率调度、完整测试集评估（Accuracy / Macro-F1 / ROC-AUC / 混淆矩阵）
- `run_batch1.sh`: 第一批 4 张 GPU 并行运行 4 种数据清洗方式对比实验
- `run_batch2.sh`: 第二批 4 张 GPU 分两波并行运行 8 组截断长度、模型结构与样本规模对比实验
- `plot_figures.py`: 生成全部 6 张矢量 PDF 图表（`figures/*.pdf`）并汇总 `results/all_experiments_summary.csv`

## 复现运行命令

```bash
cd bilstm_fakenews

# 1. 同步 uv 环境（首次运行）
uv sync

# 2. 合并分片、校验条数（79,522 / 7,011）并生成数据统计与分词缓存
uv run python prepare_data.py

# 3. 运行最佳单模型（推荐主实验：Alpha Clean + BiLSTM-Pool + L=500 Head+Tail，种子 42）
CUDA_VISIBLE_DEVICES=0 uv run python train_eval.py \
  --exp-name exp7_len500_headtail \
  --clean-mode alpha_clean --arch pool --dropout 0.3 \
  --max-len 500 --truncation head_tail --epochs 12 --patience 4 --seed 42

# 4. 或一键在 4 张 GPU 上并行复现全部 12 组对比实验
bash run_batch1.sh
bash run_batch2.sh

# 5. 生成报告用全部矢量 PDF 图表与汇总表
uv run python plot_figures.py
```
