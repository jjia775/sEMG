# Shape任务最佳模型展示说明

## 一句话结论

当前最值得展示的shape单CNN是：

```text
Size-specific MixUp 1D CNN + Participant GroupDRO
```

固定种子`20260830`在参与者级五折上的文件级Accuracy为45.51%，Macro-F1为45.39%，Balanced Accuracy为45.49%。三种子平均Accuracy为44.38%±1.00%，说明该训练方法相对原MixUp CNN存在稳定但有限的提升。

这里区分两个数字：

- 45.51%：固定种子20260830的一次完整五折结果，是当前最高的单CNN观测结果；
- 44.38%±1.00%：三个预设训练种子的均值与总体标准差，更适合作为训练方法的主结论。

不能只因为45.51%最高就事后挑选该种子作为无偏最终结果。展示时建议同时报告这两个数字。

## 任务与输入

- 任务：仅在`SPH`抓握数据中预测`cuboid / cylinder / sphere`。
- 数据：534个文件、15名参与者。
- 输入：4通道sEMG，通道为EDC、FCR、FDS、FCU。
- 窗口：500 ms，采样率1200 Hz，即每个窗口形状为`4 × 600`；步长250 ms。
- 已知条件：模型在预测shape时知道size属于30/40/50/60/70/80 mm中的哪一档，用size选择对应分类头。
- 模型不知道测试参与者身份，也没有使用测试参与者做归一化或选epoch。

## 模型结构

参数量：64,082。

```text
4 × 600 sEMG窗口
        │
Conv1D 4→32, kernel=15 + BatchNorm + ReLU + MaxPool
        │
Conv1D 32→64, kernel=9 + BatchNorm + ReLU + MaxPool
        │
Conv1D 64→128, kernel=5 + BatchNorm + ReLU + MaxPool
        │
Global Average Pooling
        │
128维窗口embedding
        │
按已知size选择6个分类头之一
        │
Dropout(0.3) + Linear 128→3
        │
P(cuboid), P(cylinder), P(sphere)
```

一个文件内所有窗口的三类概率取平均，再产生文件级shape预测。

## 训练方法为什么有效

### 同尺寸MixUp

只在相同size的训练窗口之间做MixUp，避免把不同尺寸的肌电幅值模式直接混在一起。MixUp系数来自`Beta(0.2, 0.2)`。

### Participant GroupDRO

普通训练会让容易参与者的大量窗口主导平均损失。GroupDRO按训练参与者分别计算损失，对当前高损失参与者动态提高权重，更新率为0.01，使CNN更重视难参与者。

每个外层fold都重新初始化GroupDRO权重，外层测试参与者从不参与权重更新。

## 评估协议

- 固定参与者级5折，每折12人训练、3人测试。
- 15名参与者各测试一次，同一参与者的文件、左右手和窗口不会跨训练/测试集合。
- 12名训练参与者内部再做3组参与者独立验证。
- epoch选择指标：`mean inner Macro-F1 - 0.25 × std`。
- 选定epoch后重新初始化模型，并用该fold全部12名训练参与者训练。
- 所有主指标均在文件级计算，不把高度相关的窗口当成独立测试样本。

## 固定种子20260830结果

| 指标 | 数值 |
|---|---:|
| Accuracy | 45.51% |
| Macro-F1 | 45.39% |
| Balanced Accuracy | 45.49% |
| cuboid Recall | 41.90% |
| cylinder Recall | 42.61% |
| sphere Recall | 51.96% |

混淆矩阵：

```text
True \ Pred    cuboid  cylinder  sphere
cuboid            75       52       52
cylinder          46       75       55
sphere            40       46       93
```

五个测试fold的Accuracy分别为45.37%、46.60%、44.86%、52.78%和37.96%。fold间差异较大，说明跨参与者泛化仍是主要限制。

## 三种子稳定性

| Seed | Accuracy | Macro-F1 | BAcc |
|---:|---:|---:|---:|
| 20260830 | 45.51% | 45.39% | 45.49% |
| 20260831 | 43.07% | 43.05% | 43.05% |
| 20260832 | 44.57% | 43.87% | 44.51% |
| 均值±总体标准差 | 44.38%±1.00% | 44.10%±0.97% | 44.35%±1.00% |

相对原Size-specific MixUp CNN，三种子均值提高Accuracy 1.31个百分点、Macro-F1 1.92个百分点。主要改善来自cylinder Recall由26.70%提高到三种子平均38.26%。

## 推荐展示图

![Shape GroupDRO单CNN诊断图](../../artifacts/analysis/shape_groupdro_diagnostics/seed_20260830_recommended_diagnostics.png)

图中包含行归一化混淆矩阵、类别概率分布、one-vs-rest ROC以及15名参与者×3类别Recall热力图。

## 模型与代码位置

- 模型定义：`src/semg_pipeline/cnn_models.py`中的`ShapeVariantModel("size_specific_mixup")`。
- GroupDRO训练：`src/semg_pipeline/run_shape_cnn_groupdro_grouped.py`。
- 固定种子五折checkpoint：`artifacts/modeling/shape_cnn_multigroup_groupdro_12_3/multigroup_groupdro/fold_01.pt`至`fold_05.pt`。
- 五折预测：`artifacts/modeling/shape_cnn_multigroup_groupdro_12_3/multigroup_groupdro/file_predictions.csv`。
- 三种子汇总：`artifacts/modeling/shape_cnn_multigroup_groupdro_summary/summary.json`。
- 完整方法报告：`docs/reports/phase_19_shape_cnn_multigroup_groupdro.md`。

五折结果由五个不同训练集对应的checkpoint共同产生，不能把其中某一折checkpoint称为“最终全数据模型”。如果后续需要实际部署，应先冻结训练方案和epoch规则，再用全部15名参与者重新训练一个最终checkpoint；该全数据模型不能再用现有五折测试结果评价。

## 汇报时建议这样说

> 我们在534个SPH文件上进行参与者级五折验证，每折12人训练、3人测试。模型是约6.4万参数的size-specific 1D CNN，使用同尺寸MixUp和Participant GroupDRO训练。固定种子结果为45.51% Accuracy和45.39% Macro-F1，三个训练种子的平均Accuracy为44.38%±1.00%。GroupDRO主要改善了原模型较弱的cylinder召回，但不同测试参与者组之间仍存在明显性能波动。
