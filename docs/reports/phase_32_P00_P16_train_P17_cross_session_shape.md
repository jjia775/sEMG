# Phase 32：P00＋P16训练、P17测试的跨session Shape CNN

## 1. 目的与协议

本实验交换跨session方向，检验用P00和P16训练后对P17的泛化表现。三个编号属于同一名真实参与者的三个采集session。

使用Phase 31按平均Accuracy选出的最佳固定方案：

- 训练session：P00＋P16；
- 测试session：P17；
- 左右手分别训练两套模型；
- 输入为4通道sEMG和已知size；
- 逐窗口逐通道median/IQR Robust Scaling；
- 训练session通道Z-score；
- size-embedding GroupNorm CNN；
- 固定80 epochs，不根据P17选择epoch；
- 文件级概率平均；
- 种子20260907、20260908、20260909。

P17完整36个SPH文件只用于本次最终预测，没有参与梯度、归一化或epoch选择。P00空通道名继续通过已经验证的逻辑通道5/7/13/15映射为EDC/FCR/FDS/FCU。

## 2. 三随机种子结果

| seed | L Train Acc | L Test Acc | L Macro-F1 | R Train Acc | R Test Acc | R Macro-F1 | 合并Acc | 合并Macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20260907 | 100.00% | 55.56% | 45.24% | 88.89% | 55.56% | 44.44% | 55.56% | 45.25% |
| 20260908 | 100.00% | 61.11% | 50.38% | 88.89% | 50.00% | 41.27% | 55.56% | 46.57% |
| 20260909 | 77.78% | 61.11% | 50.38% | 88.89% | 66.67% | 53.57% | 63.89% | 51.85% |
| **均值±样本标准差** | **92.59±12.83%** | **59.26±3.21%** | **48.66±2.97%** | **88.89±0.00%** | **57.41±8.49%** | **46.43±6.39%** | **58.33±4.81%** | **47.89±3.49%** |

观察到的最高单次为seed 20260909的63.89%，但正式比较使用三种子均值58.33%，不以最大值替代均值。

## 3. 类别表现

三种子平均Recall：

- cuboid：0.00%；
- cylinder：88.89%；
- sphere：86.11%。

将三个种子的混淆矩阵相加：

| True \ Pred | cuboid | cylinder | sphere |
|---|---:|---:|---:|
| cuboid | 0 | 32 | 4 |
| cylinder | 0 | 32 | 4 |
| sphere | 0 | 5 | 31 |

三个模型均没有预测出任何cuboid。总体58.33%主要来自cylinder和sphere，而不是三类都能可靠识别。因此它高于随机水平，但仍不是均衡、可部署的三分类器。

## 4. 与反方向实验比较

| 训练 → 测试 | Accuracy | Macro-F1 | cuboid Recall | cylinder Recall | sphere Recall |
|---|---:|---:|---:|---:|---:|
| P16＋P17 → P00 | 50.00%±2.78% | 41.31%±4.62% | 19.44% | 33.33% | 97.22% |
| P00＋P16 → P17 | **58.33%±4.81%** | **47.89%±3.49%** | **0.00%** | **88.89%** | **86.11%** |

交换方向后，Accuracy提高8.33个百分点，Macro-F1提高6.58个百分点；主要原因是P17上的cylinder明显更容易识别。然而cuboid从很低进一步变为完全失败。这说明三个session之间的偏移不是简单的统一幅值变化，而是不同shape在不同日期发生了不同程度的特征变化。

## 5. 结论

P00＋P16训练、P17测试的数字高于反方向，但类别结构严重偏斜。不能只用58.33%得出“模型已经改进”的结论；正确表述应为：

> 当前Robust＋GroupNorm CNN可以在P17上较好地区分cylinder和sphere，但完全不能识别cuboid，三类平均Macro-F1只有47.89%。

P17规范文件全部通过QC和分段，因此没有证据把cuboid失败归因于损坏文件。下一步更值得做的是直接比较三个session的cuboid波形/频谱/通道分布，并核对P17 cuboid的动作执行和标签，而不是继续按总体Accuracy盲目调参。

本次P17已经被查看结果；如果继续根据P17表现修改模型，它也应视为开发测试集。最终无偏泛化仍需要新的采集session。

## 6. 产物

- `artifacts/modeling/shape_cross_session_train_P00_P16_test_P17_robust_groupnorm_seed_20260907/`
- `artifacts/modeling/shape_cross_session_train_P00_P16_test_P17_robust_groupnorm_seed_20260908/`
- `artifacts/modeling/shape_cross_session_train_P00_P16_test_P17_robust_groupnorm_seed_20260909/`
- 训练代码：`src/semg_pipeline/run_shape_cross_session_hand.py`
