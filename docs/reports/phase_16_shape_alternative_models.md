# Shape替代模型顺序优化记录

创建日期：2026-08-30  
任务：仅`SPH`抓握，六种已知size，预测cuboid/cylinder/sphere。  
评估：冻结的5个参与者组fold，每折12人训练、3人测试，共534文件。  
主指标：文件级Macro-F1；同时报告Accuracy、Balanced Accuracy和类别召回。

## 冻结基准

| 基准 | Accuracy | Macro-F1 | Balanced Accuracy |
|---|---:|---:|---:|
| Size-specific MixUp CNN（最佳单模型） | 43.07% | 42.18% | 42.98% |
| Size-specific CNN + MixUp CNN + Extra Trees（最佳总体） | 43.82% | 42.82% | 43.74% |

## 执行顺序

1. Multivariate MiniROCKET共享分类器与size-specific分类器。
2. MiniROCKET与当前最佳模型概率集成。
3. 轻量TCN＋size-specific MixUp。
4. sEMG版EEGNet＋size-specific MixUp。
5. 共享shape主头＋尺寸低秩残差CNN。
6. 最佳候选3随机种子复跑。
7. 最终概率集成。

## 统一继续/停止规则

- 每个候选保持完全相同的外层测试文件和fold。
- 模型选择只使用12名外层训练参与者内部的参与者级验证集。
- 单模型Macro-F1至少提高1个百分点，或加入集成后Accuracy至少提高0.5个百分点，才作为最终候选保留。
- 若结果下降仍完整记录，不隐藏失败实验。

## 运行日志

### 项目24：Multivariate MiniROCKET

状态：完成。

正式实验采用5,000个MiniROCKET核；烟雾配置为512核，不计入排名。所有模型使用与既有基准完全相同的534文件和5个参与者级80%/20% folds。

| 模型 | Accuracy | Macro-F1 | Balanced Accuracy | 参与者平均Macro-F1 |
|---|---:|---:|---:|---:|
| MiniROCKET共享分类器 | 44.19% | 43.44% | 44.11% | 39.11% |
| MiniROCKET size-specific分类器 | **44.19%** | **43.99%** | **44.15%** | **41.93%** |

分析：两个模型Accuracy相同，但size-specific版本把cylinder recall从28.41%提高到36.93%，因此Macro-F1更高。size-specific MiniROCKET相对原最佳单模型MixUp CNN提高1.12个Accuracy百分点和1.81个Macro-F1百分点，达到预设的单模型保留标准。不同fold波动较大，size-specific Accuracy从38.89%到51.85%，说明参与者组合仍是主要方差来源。

产物：`artifacts/modeling/shape_minirocket_grouped_12_3/`。

### 项目25：MiniROCKET概率集成

状态：完成。

最佳预定义组合为MiniROCKET size-specific + Size-specific MixUp CNN + Extra Trees等权概率平均：

- Accuracy 44.38%；
- Macro-F1 44.02%；
- Balanced Accuracy 44.33%；
- cuboid/cylinder/sphere recall为41.90%/35.23%/55.87%。

该组合相对原最佳总体方案提高0.56个Accuracy百分点、1.20个Macro-F1百分点、0.59个Balanced Accuracy百分点，因此成为当前80%/20%零校准新最佳。加入原size-specific CNN作为第四成员反而下降到43.45%，说明不是成员越多越好。

产物：`artifacts/modeling/shape_grouped_12_3_ensembles/summary.json`。

### 项目26：轻量TCN＋size-specific MixUp

状态：完成，不保留。

轻量TCN使用48通道stem、四个dilation为1/2/4/8的残差块、size-specific heads和同尺寸MixUp，总参数约13.2万。

- Accuracy 41.76%；
- Macro-F1 40.24%；
- Balanced Accuracy 41.70%；
- cuboid/cylinder/sphere recall为29.61%/30.11%/65.36%。

TCN明显偏向sphere，虽然第2和第4折较好，但第5折Accuracy只有36.11%，总体未达到保留标准。扩大时间感受野没有解决跨参与者shape边界问题，不进入最终集成。

产物：`artifacts/modeling/shape_cnn_grouped_12_3_alternatives/tcn_mixup/`。

### 项目27：sEMG版EEGNet＋size-specific MixUp

状态：完成，单模型不保留；概率留待最终集成检查。

sEMG版EEGNet先执行63点时间卷积，再用depthwise卷积跨越4个肌肉通道，随后使用可分离卷积、size-specific heads和同尺寸MixUp；总参数约2千。

- Accuracy 43.07%；
- Macro-F1 42.40%；
- Balanced Accuracy 42.99%；
- cuboid/cylinder/sphere recall为44.13%/28.98%/55.87%。

EEGNet与原MixUp CNN的Accuracy相同，Macro-F1提高0.22个百分点，但没有超过MiniROCKET，也未达到预设1个百分点单模型提升门槛。它参数极少，说明显式时间/通道分解可以接近现有CNN，但cylinder仍是主要短板。保留其概率供最终多样性集成检查。

产物：`artifacts/modeling/shape_cnn_grouped_12_3_alternatives/eegnet_mixup/`。

### 项目28：共享shape主头＋尺寸低秩残差CNN

状态：完成，不保留。

模型使用当前小型CNN编码器、一个所有尺寸共享的三分类主头，以及每个尺寸一个rank-8残差适配器；训练使用同尺寸MixUp，总参数约6.8万。

- Accuracy 42.13%；
- Macro-F1 40.34%；
- Balanced Accuracy 42.00%；
- cuboid/cylinder/sphere recall为50.84%/18.75%/56.42%。

共享主头没有缓解数据碎片，反而使cylinder边界被其他尺寸和类别主导。完全独立尺寸头虽然样本较少，但对本任务仍更合适。该模型不进入最终集成。

产物：`artifacts/modeling/shape_cnn_grouped_12_3_alternatives/shared_size_residual_mixup/`。

### 项目29：最佳新候选多随机种子复跑

状态：完成。

固定5,000个核、数据文件、外层fold和训练流程，只改变训练随机种子。三个size-specific MiniROCKET结果如下：

| 训练种子 | Accuracy | Macro-F1 | Balanced Accuracy | 参与者平均Macro-F1 |
|---:|---:|---:|---:|---:|
| 20260830 | 44.19% | 43.99% | 44.15% | 41.93% |
| 20260831 | **46.25%** | **46.15%** | **46.22%** | **44.38%** |
| 20260832 | 44.38% | 44.29% | 44.34% | 42.48% |
| 三种子均值±总体标准差 | 44.94%±0.93% | 44.81%±0.96% | 44.91%±0.93% | — |

分析：20260831是本阶段最高的单次观测结果，但三个种子之间约有0.93个Accuracy百分点波动。因为该种子是在查看测试结果后识别出的最高值，不能把46.25%当作无偏的最终选模结果。它说明MiniROCKET仍有上限空间，也说明单次随机特征与线性分类器拟合对结论影响不可忽略。因此最终主结论采用预定义的多模型等权融合，而不是挑选最高测试种子。

产物：`artifacts/modeling/shape_minirocket_grouped_12_3*/`。

### 项目30：最终零校准概率集成

状态：完成。

对所有候选先执行统一预测审计，28个结果均覆盖完全相同的534个文件、15名参与者和5个固定外层fold。最终保留三个独立训练种子的size-specific MiniROCKET、Size-specific MixUp CNN和Extra Trees，共五个成员，直接等权平均文件级类别概率，不使用外层测试标签选择权重。

| 方案 | Accuracy | Macro-F1 | Balanced Accuracy | 参与者平均Macro-F1 |
|---|---:|---:|---:|---:|
| 原最佳：Size CNN + MixUp CNN + Extra Trees | 43.82% | 42.82% | 43.74% | 39.10% |
| 三个MiniROCKET种子概率平均 | 44.01% | 43.89% | 43.97% | 42.28% |
| **三个MiniROCKET种子 + MixUp CNN + Extra Trees** | **44.57%** | **44.40%** | **44.53%** | **42.25%** |

最终五成员融合的cuboid/cylinder/sphere recall为41.90%/38.07%/53.63%，混淆矩阵为：

```text
[[75, 57, 47],
 [61, 67, 48],
 [46, 37, 96]]
```

相对原43.82%的最佳总体方案，最终融合提高0.75个Accuracy百分点、1.58个Macro-F1百分点和0.80个Balanced Accuracy百分点。主要收益来自cylinder recall由28.98%升至38.07%，代价是sphere recall由60.89%降至53.63%；类别间更均衡，所以Macro-F1改善幅度大于Accuracy。

三个MiniROCKET种子单独做概率平均没有达到三次单模型指标的算术平均，表明不同种子的概率尺度和错误方向并不完全一致。五成员方案把MiniROCKET的时序特征与CNN、经典特征模型的互补性结合起来，结果更均衡。加入EEGNet或按“模型系统”平均均未继续提高，因此不进入最终方案。

产物：`artifacts/modeling/shape_grouped_12_3_ensembles/`和`artifacts/modeling/shape_grouped_12_3_comparison/`。

## 本轮结论

- 最高观测单模型：size-specific MiniROCKET种子20260831，Accuracy 46.25%、Macro-F1 46.15%；仅作为随机种子敏感性结果，不作为最终无偏主结果。
- 最终稳健零校准方案：三个MiniROCKET种子 + MixUp CNN + Extra Trees五成员等权融合，Accuracy 44.57%、Macro-F1 44.40%、Balanced Accuracy 44.53%。
- TCN、EEGNet和共享主头低秩残差CNN均没有单独超过MiniROCKET；本轮提升主要来自不同特征体系的概率互补，而不是增加CNN复杂度。
- 所有数字均来自同一参与者级80%/20%协议；没有使用15折LOSO，也没有把同一参与者或同一文件的窗口随机拆入训练和测试。
