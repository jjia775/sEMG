# Size CNN开发记录

## 任务定义

- 目标：由4通道sEMG预测物体尺寸，输出单位为毫米。
- 标签：30、40、50、60、70、80 mm，共六个有序尺寸。
- 主任务：连续回归；主指标为文件级MAE，辅助报告RMSE、Median AE、R²、CCC、±5/±10 mm命中率。
- 辅助解释：将连续预测映射到最近的六个尺寸，报告Accuracy、Macro-F1和6×6混淆矩阵。
- 主模型不知道真实shape和真实size；shape只作为结果分层变量，不作为输入。

## 固定评估协议

- 数据：与此前shape统一比较完全相同的534个`SPH`文件、15名参与者、35,376个500 ms窗口。
- 外层：参与者级5折，每折12人训练、3人测试，即参与者级80%/20%。
- 固定划分：`configs/shape_grouped_12_train_3_test.json`。
- 每名参与者只出现在一个外层测试折；同一参与者的左右手、文件和窗口不会跨训练/测试集合。
- 选参和CNN epoch选择只使用外层训练参与者中的3名内部验证参与者。
- 归一化统计只由相应训练集合拟合。
- 窗口预测先在文件内取平均，再计算指标；没有把高度相关的窗口当成独立测试样本。
- 连续输出在推理时限制到物理范围30–80 mm。

## 第一轮：经典连续回归

实现：`src/semg_pipeline/run_size_classic_grouped.py`。

输入为与shape baseline相同的80维窗口特征。每个外层fold内部选择正则化或树复杂度，然后在12名训练参与者上重拟合。

| 模型 | MAE (mm) | RMSE (mm) | ±10 mm | 六档Accuracy | R² | CCC |
|---|---:|---:|---:|---:|---:|---:|
| Ridge | 12.810 | 15.569 | 42.51% | 23.22% | 0.168 | 0.373 |
| ElasticNet | **12.719** | **15.365** | 43.82% | 23.03% | **0.189** | 0.365 |
| Linear SVR | 12.954 | 15.900 | 44.19% | **24.16%** | 0.132 | **0.385** |
| Extra Trees | 13.419 | 15.750 | 39.51% | 19.85% | 0.148 | 0.249 |
| Hist Gradient Boosting | 13.274 | 15.949 | 41.76% | 21.72% | 0.127 | 0.329 |

分析：

- ElasticNet是本轮连续误差最小的模型，说明现有手工特征包含一定的近似线性尺寸趋势。
- Linear SVR的六档Accuracy最高，但其MAE并非最低；这说明“预测到最近档位”和“平均偏差多少毫米”是不同目标。
- 树模型没有获益，且预测更容易收缩到中间尺寸；当前数据量和跨参与者偏移下，增加非线性复杂度没有转化为更好的泛化。

结果目录：`artifacts/modeling/size_classic_grouped_12_3/`。

## 第二轮：MiniROCKET连续回归

实现：`src/semg_pipeline/run_size_minirocket_grouped.py`。

- 原始4通道500 ms窗口经过训练集通道归一化。
- 每个fold重新拟合5,000核MiniROCKET，再用内部验证选择Ridge alpha。
- 文件级结果：MAE 13.113 mm，RMSE 15.984 mm，±10 mm 45.88%，六档Accuracy 23.60%，R² 0.123，CCC 0.350。

分析：MiniROCKET的平均连续误差没有超过ElasticNet，但±10 mm命中率是当前最高，说明它减少了部分大偏差，同时仍存在向中间尺寸收缩的问题。

结果目录：`artifacts/modeling/size_minirocket_grouped_12_3/`。

## 第三轮：CNN Huber与Huber+CORAL

实现：`src/semg_pipeline/run_size_cnn_grouped.py`。

结构：

1. 4通道500 ms原始窗口输入小型1D CNN编码器；
2. 回归头输出一个连续毫米值，使用Huber Loss；
3. CORAL版本增加5个有序阈值任务：是否大于30/40/50/60/70 mm；
4. Huber+CORAL推理值为回归头与有序期望值的等权平均；
5. 内部验证按文件级MAE选择epoch，再从相同初始化规则在全部12名训练参与者上重训。

| CNN | MAE (mm) | RMSE (mm) | ±10 mm | 六档Accuracy | R² | CCC |
|---|---:|---:|---:|---:|---:|---:|
| Huber CNN | 13.542 | 16.571 | 43.26% | 21.35% | 0.057 | 0.335 |
| Huber+CORAL CNN | **13.099** | **15.959** | 42.51% | **23.78%** | **0.126** | **0.338** |

分析：

- CORAL使CNN的MAE改善0.443 mm、六档Accuracy改善2.43个百分点，证明显式利用尺寸顺序有效。
- Huber+CORAL仍比ElasticNet高0.380 mm MAE，暂时不是最佳连续回归模型。
- 五折选择的最佳epoch普遍较早（Huber为1–10，Huber+CORAL为1–7），因此当前结果不支持“只是训练轮数太少”的解释。
- 测试折间差异明显；例如包含P12/P11/P03的第二折对两种CNN都较困难，跨参与者分布差异仍是主要限制。
- 普通CNN第五折出现约-10.65 mm系统偏差；CORAL将其减小到约-7.35 mm，但没有完全消除参与者组偏移。

结果目录：`artifacts/modeling/size_cnn_grouped_12_3/huber/`和`artifacts/modeling/size_cnn_grouped_12_3/huber_coral/`。

## 第一轮总判断

- 如果目标是“平均误差多少毫米”，当前首选ElasticNet，MAE 12.72 mm。
- 如果目标是“尽量落在真实尺寸±10 mm内”，当前首选MiniROCKET，命中率45.88%。
- 如果限定使用单个CNN，当前首选Huber+CORAL，MAE 13.10 mm、六档Accuracy 23.78%。
- 所有模型都明显混淆相邻尺寸，并倾向预测40–70 mm中间区域；30和80 mm的召回较弱。
- 534个文件上的R²最高只有0.189，说明现阶段只能确认弱到中等的尺寸信号，尚不能认为已经得到高精度尺寸估计器。

## 下一轮待办

- [ ] 在Huber+CORAL上加入Participant GroupDRO，降低困难训练参与者被平均掉的问题。
- [ ] 加入shape辅助分类头；训练时预测shape，但推理时不向模型提供真实shape。
- [ ] 测试周期/文件级多实例回归，用有序窗口序列聚合代替简单文件平均。
- [ ] 比较保留绝对幅值的全局归一化、参与者归一化和仅训练集校准的稳健缩放。
- [ ] 单独做“已知shape”的条件回归上限；与不知道shape的主结果严格分开。
- [ ] 最终进行leave-one-size-out实验，检验模型是否能插值到训练中未见的尺寸；当前随机覆盖六档的五折不能证明这一点。

## 第四轮：直接输出六档的CNN

日期：2026-09-01。

实现：`src/semg_pipeline/run_size_classification_cnn_grouped.py`。

本轮不再先输出毫米值再取最近档位，而是让部署输出直接成为30/40/50/60/70/80 mm六档。数据、外层五折、内部验证参与者和归一化口径与前三轮完全一致。

测试模型：

1. `softmax`：六分类头，Cross-Entropy；
2. `coral`：严格单调的五阈值累计链接头，按超过0.5的阈值数量解码；
3. `hybrid`：最终档位由Softmax头输出，训练损失为`0.5 CE + 0.3 CORAL + 0.2 Huber`；
4. `hybrid_groupdro`：在联合损失上按训练参与者动态调整GroupDRO权重。

| 模型 | Accuracy | Macro-F1 | 平均相差档数 | 相差≤1档 | 相差>2档 |
|---|---:|---:|---:|---:|---:|
| Softmax CNN | 23.22% | 19.21% | 1.753 | 50.37% | 28.65% |
| CORAL档位CNN | 21.54% | 21.33% | **1.599** | **54.68%** | **24.16%** |
| CE+CORAL+Huber CNN | **24.16%** | **22.04%** | 1.659 | 54.12% | 26.78% |
| 联合CNN+GroupDRO | 23.60% | 19.97% | 1.672 | 52.62% | 27.15% |

结果分析：

- 联合CNN相对Softmax将Accuracy提高0.94个百分点、Macro-F1提高2.83个百分点，说明顺序和连续距离作为辅助监督是有效的。
- CORAL单独训练虽然Accuracy较低，但平均档位误差和大跨度错误均优于Softmax，说明它更重视“错得近”，不一定能最大化完全命中率。
- GroupDRO没有复制shape分类中的收益，相对联合CNN降低Accuracy 0.56个百分点、Macro-F1 2.07个百分点；本轮不保留。
- 联合CNN的24.16% Accuracy与此前Linear SVR回归映射结果持平，但Linear SVR的Macro-F1为22.72%、平均档位误差1.272、相差≤1档比例62.92%，整体仍更稳健。
- 因此，直接档位训练没有更新总体最佳；如果限定CNN，联合CNN成为六档Accuracy最高的CNN。
- CORAL初次检查时曾使用六个导出类别概率argmax，导致极端档位偏置；正式结果已按标准“五个累计阈值超过0.5的数量”重新选择epoch并重跑五折，旧解码结果未纳入报告。

结果目录：`artifacts/modeling/size_classification_cnn_grouped_12_3/`。

后续优先级调整：

- [x] 六分类Softmax、CORAL、联合多任务和GroupDRO首轮五折。
- [ ] 测试距离敏感的Softmax损失，例如交叉熵+Earth Mover Distance或Quadratic Weighted Kappa surrogate。
- [ ] 以Linear SVR软标签蒸馏联合CNN，目标是同时保持命中率和相邻档位稳定性。
- [ ] shape辅助头和周期/文件级序列聚合仍保留。

## 第五轮：小/中/大正式重新训练

日期：2026-09-01。

标签映射：

- `small`：30、40 mm；
- `medium`：50、60 mm；
- `large`：70、80 mm。

本轮不是简单合并已有六档预测，而是使用三档标签重新选择超参数/epoch并重训模型。所有候选继续使用相同534文件和固定参与者级五折。

### CNN重新训练

实现：`src/semg_pipeline/run_size_three_level_cnn_grouped.py`。

联合CNN损失为：

```text
Loss = 0.60 × 三分类Cross-Entropy
     + 0.25 × 两阈值有序BCE
     + 0.15 × 原始毫米Huber
```

| CNN | Accuracy | Macro-F1 | 平均组误差 | 大↔小错误 |
|---|---:|---:|---:|---:|
| 三分类Softmax | 43.82% | 42.04% | 0.717 | 15.54% |
| 两阈值Ordinal | 44.38% | 42.60% | 0.700 | 14.42% |
| **CE+Ordinal+Huber** | **46.25%** | **44.92%** | **0.669** | **13.11%** |
| 联合CNN+GroupDRO | 44.38% | 41.92% | 0.715 | 15.92% |

联合监督相对Softmax提高Accuracy 2.43个百分点、Macro-F1 2.88个百分点，并减少大↔小错误。GroupDRO再次下降，不保留。

### 经典模型三档重训

实现：`src/semg_pipeline/run_size_three_level_classic_grouped.py`。

| 模型 | Accuracy | Macro-F1 | BAcc |
|---|---:|---:|---:|
| LDA | 46.63% | 45.83% | 46.69% |
| **Logistic Regression** | **47.19%** | **46.15%** | **47.26%** |
| Linear SVM | 46.44% | 44.76% | 46.52% |
| Extra Trees | 42.13% | 41.85% | 42.17% |
| Hist Gradient Boosting | 42.51% | 42.05% | 42.56% |

三档Logistic成为新的最佳单模型。它超过未重训Linear SVR三档映射的46.63% Accuracy和45.84% Macro-F1，说明针对三档重新训练确有小幅收益。

### 概率融合

三档Logistic与联合CNN等权平均概率：Accuracy 47.38%、Macro-F1 45.92%、BAcc 47.45%。这是当前最高Accuracy，但Macro-F1低于Logistic单模型，因此：

- 最高Accuracy方案：Logistic + 联合CNN等权融合，47.38%；
- 最佳均衡单模型：Logistic Regression，Accuracy 47.19%、Macro-F1 46.15%。

### 错误分析

- Logistic的小/中/大Recall分别为62.15%、27.93%、51.69%。
- 联合CNN分别为55.37%、23.46%、60.11%。
- 融合后分别为59.89%、24.02%、58.43%。
- 三档整体准确率明显高于六档，但`medium`仍最难，模型经常把50/60 mm推向small或large。
- 当前瓶颈已从“六档相邻混淆”转变为“中间组与两端的边界重叠”。

结果目录：

- `artifacts/modeling/size_three_level_cnn_grouped_12_3/`
- `artifacts/modeling/size_three_level_classic_grouped_12_3/`
- `artifacts/modeling/size_three_level_ensemble_12_3/`
