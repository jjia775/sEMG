# Shape任务12人训练/3人测试统一重评

创建日期：2026-08-30  
任务：仅SPH抓握，六种尺寸，预测cuboid/cylinder/sphere。  
目的：将外层15折LOSO改为5个参与者组折，每折12名参与者训练、3名参与者测试，并确保全部baseline使用完全相同的数据与折。

## 冻结外层折

使用随机种子20260830对P01–P15进行一次确定性随机排列，再连续分成五组：

| 折 | 测试参与者 | 训练参与者数 | 测试参与者数 |
|---:|---|---:|---:|
| 1 | P01、P02、P08 | 12 | 3 |
| 2 | P12、P11、P03 | 12 | 3 |
| 3 | P05、P13、P04 | 12 | 3 |
| 4 | P15、P10、P06 | 12 | 3 |
| 5 | P14、P07、P09 | 12 | 3 |

配置保存在`configs/shape_grouped_12_train_3_test.json`。每名参与者恰好作为测试参与者一次；任何参与者的左右手、文件、周期和窗口均不会跨该折训练/测试集合。

## 公平比较规则

- 所有模型使用相同534份文件与35,376个500 ms窗口。
- 经典模型在12名外层训练参与者内部选择超参数，再使用全部12名重新拟合。
- CNN在12名外层训练参与者内部保留参与者级验证集选择epoch，再用全部12名参与者从头训练固定epoch。
- 仅在三名外层测试参与者上评价；不使用测试标签选择模型、参数、epoch或集成权重。
- 主指标仍为文件级Macro-F1，同时报告Accuracy和Balanced Accuracy。

## 运行日志

状态：已完成。

## 单模型结果

所有模型使用完全相同的534个`SPH`文件、相同标签和相同5个外层fold。下表按pooled Macro-F1排序。

| 单模型 | Accuracy | Macro-F1 | Balanced Accuracy |
|---|---:|---:|---:|
| Size-specific MixUp CNN | 43.07% | 42.18% | 42.98% |
| Logistic Regression | 41.01% | 40.77% | 40.99% |
| HistGradientBoosting | 41.39% | 40.69% | 41.34% |
| Size-specific CNN | 41.57% | 40.49% | 41.49% |
| Linear SVM | 40.82% | 40.38% | 40.79% |
| Extra Trees | 40.64% | 40.33% | 40.62% |
| LDA | 40.07% | 39.88% | 40.04% |
| Ordinary CNN | 38.39% | 37.81% | 38.35% |

最佳经典模型随主指标略有不同：Accuracy和Balanced Accuracy最高的是HistGradientBoosting，Macro-F1最高的是Logistic Regression。最佳单一CNN和最佳单模型均为Size-specific MixUp CNN。

## 概率集成结果

| 集成方案 | Accuracy | Macro-F1 | Balanced Accuracy |
|---|---:|---:|---:|
| Size-specific CNN + MixUp CNN + Extra Trees | **43.82%** | **42.82%** | **43.74%** |
| Size-specific CNN + MixUp CNN + HistGradientBoosting | 42.70% | 41.73% | 42.62% |
| Ordinary CNN + Size-specific CNN + MixUp CNN + HistGradientBoosting | 41.76% | 40.74% | 41.70% |
| 两个size-specific CNN + 全部经典模型 | 41.57% | 40.67% | 41.50% |

最佳总体方案比最佳单模型提高0.75个Accuracy百分点、0.64个Macro-F1百分点。HistGradientBoosting的单模型Accuracy略高于Extra Trees，但Extra Trees与CNN的错误互补性更强，因此组成的集成更好。

## 一致性校验

统一比较脚本对8个单模型和4个集成方案进行了检查，全部满足：

- 恰好覆盖同一批534个测试文件；
- 覆盖15名参与者，每名参与者只在一个外层fold中测试；
- 每个fold的测试参与者与冻结配置一致；
- 所有模型读取到的真实标签逐文件一致；
- 指标全部由统一汇总脚本重新计算。

因此本轮排名是同数据、同split、同统计口径下的直接比较。

## 与原15折LOSO的比较

原LOSO最佳方案同样是Size-specific CNN + MixUp CNN + Extra Trees，Accuracy 45.88%、Macro-F1 45.34%、Balanced Accuracy 45.82%。本轮12/3 grouped结果分别为43.82%、42.82%、43.74%，变化为：

- Accuracy：-2.06个百分点；
- Macro-F1：-2.52个百分点；
- Balanced Accuracy：-2.09个百分点。

本次固定的12/3分组没有带来更高的泛化估计。这不代表所有12/3划分必然更差，而是说明评估结果对“哪些参与者同时处于测试组”较敏感；5个grouped folds也比15个LOSO folds更容易受单组难度影响。为避免根据结果反复挑split，本报告保留了训练前冻结的seed和参与者分组。

## 结果分析与下一步建议

1. Size-specific建模和MixUp仍然有效：普通CNN的Accuracy为38.39%，加入size-specific head后为41.57%，再加入MixUp后为43.07%。
2. 最佳集成Accuracy为43.82%，提升存在但幅度有限，表明当前主要瓶颈仍是跨参与者域偏移，而不是单纯模型容量不足。
3. 最佳集成的三类recall约为41.34% / 28.98% / 60.89%，圆柱类仍是最明显短板；下一轮应优先检查圆柱与其他类别在不同参与者和尺寸上的混淆。
4. 若继续使用12/3协议，建议保持当前冻结split作为主结果，同时增加多组预注册随机seed，报告均值和置信区间；不要只保留准确率最高的一组。
5. 后续优化可优先尝试参与者归一化、域泛化/参与者对抗训练、按参与者平衡采样以及针对圆柱类的难例挖掘，并继续用本轮统一比较脚本防止评估口径漂移。

## 结果文件

- `artifacts/modeling/shape_classic_grouped_12_3/summary.json`
- `artifacts/modeling/shape_cnn_grouped_12_3/<variant>/summary.json`
- `artifacts/modeling/shape_grouped_12_3_ensembles/summary.json`
- `artifacts/modeling/shape_grouped_12_3_comparison/comparison.csv`
- `artifacts/modeling/shape_grouped_12_3_comparison/summary.json`
