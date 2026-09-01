# 六尺寸联合Shape CNN方案1–5比较报告

日期：2026-08-29

## 1. 目标与公平比较原则

在同时包含30–80 mm六种尺寸、固定SPH抓握的shape三分类任务中，逐一测试五种提升方案。五个方案首先使用相同P01–P03开发折、相同训练/验证参与者划分、小型CNN主干、随机种子和训练预算。

方案1和3在推理时需要已知size；方案2、4和5不需要真实size作为输入。

## 2. 五个方案

1. **Size embedding**：CNN时序特征与六分类size embedding拼接后预测shape。
2. **多任务学习**：共享CNN同时预测shape和size；size使用五阈值序数辅助损失，权重0.3。
3. **Size-specific heads**：共享CNN主干，六个尺寸分别使用专用shape分类头；推理时按已知size选择分类头。
4. **双表示输入**：原始训练折z-score信号与联合RMS归一化信号分别经过小型CNN，再融合预测shape。
5. **手工特征融合**：原始时序CNN与80维时域/频域/通道关系特征MLP融合；特征标准化严格在训练折拟合。

## 3. P01–P03开发折结果

| 方案 | Macro-F1 | Balanced Accuracy | 相对普通CNN Macro-F1 |
|---|---:|---:|---:|
| 普通CNN A0 | 0.345 | 0.417 | — |
| 1 Size embedding | 0.343 | 0.395 | -0.002 |
| 2 多任务 | 0.285 | 0.338 | -0.060 |
| 3 Size-specific heads | **0.381** | **0.431** | **+0.036** |
| 4 双表示 | 0.368 | 0.396 | +0.023 |
| 5 手工特征融合 | 0.312 | 0.371 | -0.033 |

开发折中方案3排名第一，方案4的Macro-F1排名第二。方案1没有超过普通CNN，方案2和5明显下降。

## 4. P04–P06确认结果

仅冻结排名前两位的方案3和4，在未参与选择的P04–P06上确认：

| 模型 | Macro-F1 | Balanced Accuracy |
|---|---:|---:|
| 普通CNN A0 | 0.300 | 0.335 |
| 方案3 Size-specific heads | **0.333** | **0.373** |
| 方案4 双表示 | 0.258 | 0.325 |

方案3继续超过普通CNN，方案4未复现开发折优势。因此只将方案3扩展到剩余九名参与者。

## 5. 方案3完整15折结果

方案3：

- 参与者平均Macro-F1：0.412。
- 参与者平均Balanced Accuracy：0.450。
- 534份文件合并Accuracy：0.448。
- 合并Macro-F1：0.445。
- 合并Balanced Accuracy：0.447。
- cuboid/cylinder/sphere召回率：0.385/0.403/0.553。

普通CNN完整15折：

- 参与者平均Macro-F1：0.360。
- 参与者平均Balanced Accuracy：0.426。
- 合并Macro-F1：0.423。
- 合并Balanced Accuracy：0.424。

方案3相对普通CNN：

- 参与者平均Macro-F1提高0.052。
- 参与者平均Balanced Accuracy提高0.023。
- 合并Macro-F1提高0.022。
- 合并Balanced Accuracy提高0.024。

方案3合并混淆矩阵（cuboid、cylinder、sphere）：

| 真实\预测 | cuboid | cylinder | sphere |
|---|---:|---:|---:|
| cuboid | 69 | 59 | 51 |
| cylinder | 56 | 71 | 49 |
| sphere | 39 | 41 | 99 |

## 6. 结果分析

### 为什么方案3最好

六尺寸扫描已经证明不同尺寸的shape可分性和混淆结构差异很大。共享主干能够利用全部534份文件学习通用sEMG表示，而尺寸专用分类头允许每个尺寸形成不同的shape决策边界，因此比单纯拼接size embedding更直接。

### 为什么其他方案没有改善

- Size embedding只提供尺寸信息，但仍要求同一个分类头拟合六种不同边界，收益有限。
- 多任务辅助损失可能迫使有限容量主干优先编码size，而不是分离shape；0.3权重也可能偏高。
- 双表示增加模型容量，但不同参与者对绝对幅值和归一化表示的依赖方向不同，确认折不稳定。
- 80维特征融合可能重复已有CNN信息，并使融合层在参与者间过拟合。

## 7. 结论与限制

方案3是五个方案中唯一通过开发折、独立确认折并完成15折后仍保持提升的策略。它是当前六尺寸联合shape分类的最佳CNN方案。

但提升幅度仍有限，完整15折Balanced Accuracy为0.447，尚不能称为高准确率模型。此外，方案3在推理时必须知道size；如果size未知，应继续研究更弱的多任务权重或先预测size再选择分类头，但会引入级联错误。

当前仅使用一个随机种子，下一步应对普通CNN和方案3分别使用至少3个随机种子重复，并进行参与者级配对差值Bootstrap，确认约0.02–0.05的提升是否稳定。

## 8. 产物

- 五方案开发折：`artifacts/modeling/shape_cnn_variants_dev3/`
- 前两方案确认折：`artifacts/modeling/shape_cnn_variants_confirm_p04_p06/`
- 方案3完整15折：`artifacts/modeling/shape_cnn_size_specific_heads_loso/`
- 完整摘要：`artifacts/modeling/shape_cnn_size_specific_heads_loso/summary.json`
