# Shape GroupDRO混淆矩阵与预测分布诊断

创建日期：2026-09-01  
任务：固定12人训练/3人测试外层fold，534个`SPH` shape文件。  
目的：绘制confusion matrix与predict-vs-true spread，并检查各真实类别下模型输出分数是否近似正态或呈线性关系。

## 1. 诊断对象

为避免只展示最高结果，本报告同时生成两套图：

- 固定默认种子20260830：一套具体Participant GroupDRO单CNN；
- 三个GroupDRO种子的文件级概率平均：用于观察训练方法的稳健输出分布，明确属于诊断集成，不是单CNN。

两套结果均使用相同534个外层测试文件。正文主要解释三种子平均概率版本。

## 2. 混淆矩阵

三种子概率平均的文件级结果为Accuracy 44.76%、Macro-F1 44.55%、Balanced Accuracy 44.72%。混淆矩阵为：

| True \ Predicted | cuboid | cylinder | sphere | Recall |
|---|---:|---:|---:|---:|
| cuboid | 78 | 44 | 57 | 43.58% |
| cylinder | 57 | 67 | 52 | 38.07% |
| sphere | 42 | 43 | 94 | 52.51% |

sphere最容易识别；cylinder仍最难，并且同时与cuboid和sphere混淆。错误不是单一方向，而是三个类别的分数分布广泛重叠。

## 3. Predict-vs-true spread的解释

图中为了复刻参考图，将三个shape暂时显示为0/1/2，并用三类概率的加权和形成连续“expected predicted class index”。这只能用于观察散点和均值位置，不能作为线性回归解释：

- cuboid、cylinder、sphere是名义类别，没有自然数值顺序；
- 改变三类编码顺序会改变斜率、相关系数和所谓线性关系；
- 因此不报告Pearson相关、线性回归斜率或R²。

更有意义的是检查每个输出概率能否区分“该真实类”和“其他真实类”。

## 4. 分布与正态性

三种子概率平均中，模型给真实类别的概率如下：

| True class | Mean | Median | SD | Raw Shapiro p | Raw D’Agostino p |
|---|---:|---:|---:|---:|---:|
| cuboid | 0.379 | 0.363 | 0.217 | 8.09e-5 | 0.00377 |
| cylinder | 0.357 | 0.346 | 0.191 | 0.0166 | 0.00758 |
| sphere | 0.461 | 0.428 | 0.278 | 9.30e-7 | 1.40e-20 |

在`alpha=0.05`下，三类原始正确类别概率均拒绝正态性。概率本身被限制在0–1，因此非正态并不意外，也不是CNN分类成立所要求的假设。

对概率进行logit变换后：

| True class | Logit Shapiro p | Logit D’Agostino p | 结论 |
|---|---:|---:|---|
| cuboid | 4.25e-6 | 1.97e-8 | 非正态，右尾明显 |
| cylinder | 3.70e-7 | 8.87e-11 | 非正态，左尾明显 |
| sphere | 0.250 | 0.274 | 未拒绝正态 |

只有sphere的logit分数近似正态；cuboid和cylinder即使变换后仍非正态。

## 5. 类别分离度

由于分布非正态，使用单侧Mann–Whitney检验，并将U统计量换算为ROC-AUC：

| Output score | 真类Mean | 其他类Mean | ROC-AUC | p |
|---|---:|---:|---:|---:|
| P(cuboid) | 0.379 | 0.306 | 0.604 | 4.56e-5 |
| P(cylinder) | 0.357 | 0.300 | 0.588 | 4.98e-4 |
| P(sphere) | 0.461 | 0.296 | 0.672 | 3.79e-11 |

三类分数在统计上均高于其他类，但实际分离度有限。尤其P(cylinder)的AUC只有0.588，接近随机水平0.5；这比“是否正态”更直接地解释了当前准确率上限。sphere的AUC最高，与其最高召回一致。

## 6. 结论

- 已生成参考样式的混淆矩阵和predict-vs-true spread图。
- shape类别不具备线性顺序，不能把散点对角关系解释为回归线性。
- 三类原始正确类别概率都不是正态分布；logit后只有sphere近似正态。
- 当前主要问题不是违反正态假设，而是类别概率高度重叠，特别是cylinder的one-vs-rest AUC仅0.588。
- 后续若需要分析“原始信号的class mean是否正态”，应另行对文件级RMS、MAV、频谱中心或CNN embedding逐特征检查；这与本次预测概率分布是不同问题。

## 7. 产物

- 绘图入口：`src/semg_pipeline/plot_shape_groupdro_diagnostics.py`
- 三种子概率平均主图：`artifacts/analysis/shape_groupdro_diagnostics/three_seed_probability_mean_confusion_and_spread.png`
- 三种子概率平均正态性图：`artifacts/analysis/shape_groupdro_diagnostics/three_seed_probability_mean_normality_diagnostics.png`
- 单CNN主图：`artifacts/analysis/shape_groupdro_diagnostics/seed_20260830_confusion_and_spread.png`
- 单CNN正态性图：`artifacts/analysis/shape_groupdro_diagnostics/seed_20260830_normality_diagnostics.png`
- 完整数值：同目录下`*_class_probability_summary.csv`、`*_normality_tests.csv`、`*_class_separation_tests.csv`和`summary.json`。

## 8. 推荐版正式分类图

根据shape为无序分类任务的性质，新增推荐四面板图并移除0/1/2线性对角散点作为主展示：

- A：行归一化confusion matrix，同时显示百分比与文件数；
- B：`P(cuboid)`、`P(cylinder)`、`P(sphere)`在三个真实类别下的violin＋文件散点＋均值/中位数；
- C：三个one-vs-rest ROC曲线和AUC；
- D：15名测试参与者×3个真实类别的Recall热力图，附总体Recall。

正式汇报单CNN时应使用`seed_20260830_recommended_diagnostics.png`，并注明固定种子；`three_seed_probability_mean_recommended_diagnostics.png`属于概率平均诊断集成，适合稳健性分析或补充材料，不能标成单CNN。
