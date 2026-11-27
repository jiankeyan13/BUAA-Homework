# 英文虚假新闻二分类 · 课程包

使用 Khan 等（2021）的 Combined Corpus，从下表任选一个模型，参考作者源码完成一个训练和评估流程。实验步骤、指标和提交要求见 [大作业说明书（Word）](大作业说明书.docx)。 [论文](https://arxiv.org/pdf/1905.04749)

| 位置 | 内容 |
| --- | --- |
| `data/Combined_Corpus/Train/` | 训练集，29 个原始 CSV 分片 |
| `data/Combined_Corpus/Test/` | 测试集，4 个原始 CSV 分片 |
| `Codes/` | 作者仓库的原始代码与相关文件，保留原目录结构 |

## 可选模型与源码入口

| 模型 | Combined Corpus 对应源码 |
| --- | --- |
| 朴素贝叶斯 | [Unigram](Codes/Traditional_ML_based_Methods/6_NaiveBayes__Unigram/3_combined__unigram/n_gram__combined.py) · [Bigram](Codes/Traditional_ML_based_Methods/7_NaiveBayes__Bigram/3_combined__bigram/n_gram__combined.py) |
| 线性 SVM | [词汇统计特征版](Codes/Traditional_ML_based_Methods/1_SVM_Lexical/3_combined__lexical/svm_train.py) |
| 1D CNN | [模型定义](Codes/Neural_Network_based_Methods/CNN/CNN_Create_Model.py) · [训练入口](Codes/Neural_Network_based_Methods/CNN/cnn_Combined_Corpus.py) |
| LSTM | [模型定义](Codes/Neural_Network_based_Methods/LSTM/LSTM_Create_Model.py) · [训练入口](Codes/Neural_Network_based_Methods/LSTM/lstm_Combined_Corpus.py) |
| BiLSTM | [模型定义](Codes/Neural_Network_based_Methods/Bi_LSTM/Bi_LSTM_Create_Model.py) · [训练入口](Codes/Neural_Network_based_Methods/Bi_LSTM/Bi_LSTM_Combined_Corpus.py) |

## 如何开始

1. 按说明书分别合并 `Train` 和 `Test` 的分片，从原始 CSV 自行实现数据处理。核对训练集为 79,522 条、测试集为 7,011 条。`Statement` 是正文，`Label` 中 `0` 表示假，`1` 表示真。
2. 阅读所选模型的源码。传统模型可用 scikit-learn，神经模型可用当前版本的 Keras 或 PyTorch 移植。部分作者脚本使用旧版 API，或依赖预先合并的 CSV、特征表或 pickle。请把所选模型接入自己处理的数据。使用 TF-IDF 或词表时，仅在训练数据上拟合。
3. 使用发布的测试集评估，按说明书提交代码、运行命令和报告。

代码与数据取自作者仓库的固定提交 `aa17a5a3ec98b1dd3a8ecc54587cda6ac2809264`。 [作者 GitHub 仓库](https://github.com/JunaedYounusKhan51/FakeNewsDetection/tree/aa17a5a3ec98b1dd3a8ecc54587cda6ac2809264)
