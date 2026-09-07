# Phase 24：Shape Participant GroupDRO第一轮超参数调优

## 目标

在当前最佳零校准单CNN训练方法`Size-specific MixUp CNN + Participant GroupDRO`上，检验调整GroupDRO更新率和MixUp强度能否进一步提高跨参与者shape分类准确率，同时保持与既有模型完全相同的数据和外层测试划分。

## 实验协议

- 数据：534个`SPH`文件，15名参与者，cuboid/cylinder/sphere三类。
- 外层评估：固定5折，每折12名参与者训练、3名参与者测试；配置来自`configs/shape_grouped_12_train_3_test.json`。
- 内层选参：每个外层fold的12名训练参与者再划为3个参与者互斥的内部fold。
- 选模指标：`内部Macro-F1均值 - 0.25 × 内部Macro-F1标准差`。
- 外层测试参与者不参与归一化、超参数选择或epoch选择。
- 固定项：AdamW，学习率`1e-3`，weight decay `1e-4`，dropout `0.3`，batch size `256`，最多45 epochs。
- 搜索项：GroupDRO rate `{0.003, 0.01, 0.03}` × MixUp alpha `{0.1, 0.2, 0.4}`，共9组。
- 随机种子：`20260830`，与固定参数基线一致。

## 每折内部选择与外部结果

| Fold | 测试参与者 | GroupDRO rate | MixUp alpha | Epoch | Accuracy | Macro-F1 | 相对基线Accuracy | 相对基线Macro-F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | P01+P02+P08 | 0.003 | 0.4 | 31 | 37.04% | 33.52% | -8.33 pp | -9.54 pp |
| 2 | P12+P11+P03 | 0.003 | 0.2 | 5 | 46.60% | 45.68% | 0.00 pp | -0.16 pp |
| 3 | P05+P13+P04 | 0.01 | 0.4 | 21 | 40.19% | 37.97% | -4.67 pp | -6.65 pp |
| 4 | P15+P10+P06 | 0.03 | 0.2 | 9 | 56.48% | 55.91% | +3.70 pp | +5.22 pp |
| 5 | P14+P07+P09 | 0.03 | 0.2 | 31 | 39.81% | 33.77% | +1.85 pp | +0.10 pp |

## 总体比较

| 模型 | Accuracy | Macro-F1 | Balanced Accuracy |
|---|---:|---:|---:|
| 固定参数GroupDRO基线 | **45.51%** | **45.39%** | **45.49%** |
| 第一轮嵌套调参 | 44.01% | 43.20% | 43.92% |
| 变化 | -1.50 pp | -2.19 pp | -1.57 pp |

类别Recall变化：

| 类别 | 固定参数基线 | 第一轮调参 | 变化 |
|---|---:|---:|---:|
| cuboid | 41.90% | 49.16% | +7.26 pp |
| cylinder | 42.61% | 27.84% | **-14.77 pp** |
| sphere | 51.96% | 54.75% | +2.79 pp |

## 搜索行为分析

- 五折选择了四种不同组合，没有出现一个跨fold稳定占优的超参数组合。
- 按五个外层训练集平均，内部选择分数最高的两组非常接近：`rate=0.003, alpha=0.2`为0.4398，`rate=0.03, alpha=0.2`为0.4397。
- 被选中的内部得分与外部Macro-F1呈弱负相关：Pearson `r=-0.241`，Spearman `rho=-0.200`；只有5个fold，不能作显著性结论，但没有证据表明更高内部得分能预测更好的未见参与者结果。
- Fold 4显著提升，但Fold 1和Fold 3明显下降，说明12名训练参与者上的小规模内层选择仍容易受到参与者组合影响。
- 总体下降主要来自cylinder召回骤降；调参提高了cuboid/sphere召回，却破坏了原GroupDRO对困难cylinder类的改善。

## 决策

本轮未达到预设继续门槛（Accuracy至少`+0.5 pp`或Macro-F1至少`+1.0 pp`），因此：

1. 不继续第二轮学习率、weight decay和dropout网格搜索。
2. 不对本轮候选进行多随机种子扩展。
3. 继续保留固定参数GroupDRO作为最佳单CNN训练方法；首种子仍为Accuracy 45.51%、Macro-F1 45.39%，稳定主结论仍使用三种子均值44.38%/44.10%。
4. 后续若继续优化，优先考虑直接约束cylinder的类别稳健性或改进参与者域泛化，而不是扩大普通超参数网格。

## 产物

- 调参程序：`src/semg_pipeline/run_shape_groupdro_tuning_round1.py`
- 可配置GroupDRO训练程序：`src/semg_pipeline/run_shape_cnn_groupdro_grouped.py`
- 正式结果：`artifacts/modeling/shape_groupdro_tuning_round1_12_3/`
- 每折权重：`fold_01.pt`至`fold_05.pt`
- 完整搜索表：`search_results.csv`
- 文件级预测：`file_predictions.csv`
- 汇总：`summary.json`

代码修改后执行28项单元测试，全部通过。
