# 第四阶段参与者独立验证与抓握基线报告

状态：已完成
日期：2026-08-27

## 目标

建立没有参与者泄漏的嵌套训练与验证框架，并以抓握方式二分类任务验证完整流程。主要结果在文件级和参与者级报告，窗口级结果只作为辅助。

## 任务与输入

- 输入：500 ms窗口80维特征表。
- 纳入形状：cuboid、cylinder。
- 预测标签：CYL与SPH。
- 纳入分段状态：pass与warning；排除warning的结果留作敏感性分析。
- 随机种子：`20260827`。

本任务共使用47,485个窗口、3,570个抓握周期、714份文件和15名参与者。窗口标签分布为23,923个CYL和23,562个SPH；文件标签分布为359份CYL和355份SPH。

## 验证设计

外层使用15折LOSO：每一折完整保留一名参与者测试，其余14名参与者训练。同一参与者的左右手、文件、周期和窗口不会跨训练集与测试集。

每个外层训练集内部使用5折GroupKFold，继续按参与者分组。候选参数在内层验证文件上比较，选择指标为文件级Balanced Accuracy。外层测试参与者不参加参数选择。

训练Pipeline顺序为：

1. 中位数填补。
2. 标准化。
3. `f_classif`单变量特征选择，候选保留40个或全部80个特征。
4. 分类模型。

虽然当前特征表没有NaN，仍保留填补步骤作为运行时安全措施。所有步骤只在当前训练折拟合。

## 基线模型

- 多数类：始终预测训练数据中的多数类别。
- LDA：带自动收缩的线性判别分析。
- Logistic Regression：候选`C`为0.1、1和10。
- Linear SVM：候选`C`为0.1、1和10。

LDA和Logistic Regression直接输出SPH概率。Linear SVM没有校准概率，本阶段将其决策函数经Sigmoid变换为0–1正类分数；该分数用于统一汇总，不解释为校准概率。

## 预测汇总

每个窗口产生SPH正类分数。一个周期的窗口分数取平均得到周期分数；同一文件全部窗口分数取平均得到文件分数。平均分数不低于0.5时预测SPH，否则预测CYL。

输出规模：

| 输出层级 | 唯一对象数 | 四模型预测行数 |
|---|---:|---:|
| 窗口 | 47,485 | 189,940 |
| 周期 | 3,570 | 14,280 |
| 文件 | 714 | 2,856 |
| 参与者×模型×层级指标 | — | 180 |

## 完整性与泄漏验证

| 检查 | 结果 |
|---|---:|
| 外层折数 | 15 |
| 唯一测试参与者 | 15 |
| 内层验证记录 | 825 |
| 外层参与者泄漏 | 0 |
| 内层训练/验证参与者重叠 | 0 |
| 外层测试参与者进入内层 | 0 |
| 重复模型-窗口预测 | 0 |
| 重复模型-周期预测 | 0 |
| 重复模型-文件预测 | 0 |
| 非有限或超出0–1的正类分数 | 0 |

模型输出验证状态为`pass`。

## 文件级结果

下表报告15名测试参与者各自指标的平均值。95%置信区间通过对15个参与者进行10,000次Bootstrap重采样获得。

| 模型 | Balanced Accuracy | 95%区间 | Macro-F1 | 95%区间 |
|---|---:|---:|---:|---:|
| 多数类 | 0.500 | 0.500–0.500 | 0.335 | 0.332–0.338 |
| LDA | 0.656 | 0.609–0.708 | 0.622 | 0.557–0.688 |
| Logistic Regression | 0.663 | 0.612–0.719 | 0.631 | 0.563–0.700 |
| Linear SVM | 0.660 | 0.604–0.720 | 0.629 | 0.556–0.702 |

三个线性模型均高于0.5多数类基线，平均表现接近。Logistic Regression在本轮文件级参与者平均Balanced Accuracy最高，但三个模型置信区间高度重叠，当前不能据此声称它显著优于LDA或Linear SVM。

## 文件级混淆矩阵

矩阵顺序为真实类别行、预测类别列，均按CYL、SPH排列：

| 模型 | CYL→CYL | CYL→SPH | SPH→CYL | SPH→SPH |
|---|---:|---:|---:|---:|
| 多数类 | 359 | 0 | 355 | 0 |
| LDA | 230 | 129 | 118 | 237 |
| Logistic Regression | 233 | 126 | 116 | 239 |
| Linear SVM | 235 | 124 | 120 | 235 |

## 参与者差异与汇总层级

Logistic Regression文件级Balanced Accuracy从P14的0.500到P09的0.917。P05和P13均为0.792，P01为0.729；P02、P03、P04、P11和P12相对较低。该差异说明跨参与者泛化仍是主要限制，不能用合并窗口结果替代逐参与者报告。

模型从窗口汇总到周期和文件后，Balanced Accuracy总体略有提高。例如Logistic Regression从窗口级0.647上升到周期级0.660和文件级0.663，说明多窗口平均能够减少部分单窗口波动。

## 图表

- `artifacts/modeling/grip_baselines/figures/participant_file_balanced_accuracy.png`
- `artifacts/modeling/grip_baselines/figures/aggregation_level_comparison.png`
- `artifacts/modeling/grip_baselines/figures/file_confusion_matrices.png`

## 输出文件

- `configs/modeling_grip_baselines.json`
- `artifacts/modeling/grip_baselines/outer_folds.csv`
- `artifacts/modeling/grip_baselines/inner_cv_results.csv`
- `artifacts/modeling/grip_baselines/cycle_predictions.csv`
- `artifacts/modeling/grip_baselines/file_predictions.csv`
- `artifacts/modeling/grip_baselines/participant_metrics.csv`
- `artifacts/modeling/grip_baselines/summary.json`
- `artifacts/modeling/grip_baselines/validation.json`

窗口级预测保存在本地压缩文件`window_predictions.csv.gz`，由于体积较大且可重复生成，不纳入Git版本控制。

## 阶段结论

参与者独立嵌套验证框架已经建立并通过零泄漏验证。四个基线模型均完成15折测试。线性模型能够从四通道sEMG特征中学习到高于多数类基线的抓握信息，但平均Balanced Accuracy约0.66且参与者差异较大，仍有明显改进空间。

## 下一步

在同一验证框架下训练RBF-SVM、Extra Trees和梯度提升模型，并开展仅pass周期、左右手、P11R和窗口长度等稳健性分析。随后将框架应用到形状和尺寸任务。

## 本报告术语简表

| 术语- | 简要说明 |
|---|---|
| LOSO | Leave-One-Subject-Out，每次完整保留一名参与者测试，其余参与者训练。|
| 外层折 | 用于最终测试泛化性能的数据划分；外层测试数据不能参与调参。|
| GroupKFold | 按参与者分组的K折验证，同一参与者不会同时出现在内层训练和验证中。|
| 内层验证 | 只使用外层训练参与者选择模型参数的过程。|
| 数据泄漏 | 测试参与者的信息进入训练或调参，导致评估结果虚高。|
| Pipeline | 将填补、缩放、特征选择和模型串联为一个统一训练流程。|
| 中位数填补 | 用训练折中位数替代缺失特征值。|
| 标准化 | 使用训练折均值和标准差调整特征尺度。|
| `f_classif` | 根据训练折中各特征与类别的单变量方差分析关系进行排序。|
| 超参数`C` | 控制Logistic Regression或SVM正则化强度的模型参数。|
| LDA | Linear Discriminant Analysis，线性判别分析。|
| Logistic Regression | 逻辑回归，用线性决策函数估计二分类概率。|
| Linear SVM | 线性支持向量机，寻找区分两类数据的最大间隔线性边界。|
| 正类分数 | 模型认为样本属于SPH的0–1分数；SVM分数不是校准概率。|
| Balanced Accuracy | 各类别召回率的平均值；二分类中随机或只预测一类通常为0.5。|
| Macro-F1 | 分别计算每一类F1后取平均，使两类具有相同权重。|
| 混淆矩阵 | 统计真实类别与预测类别组合数量的表格。|
| Bootstrap置信区间 | 对参与者进行重复有放回抽样，估计平均指标的不确定范围。|
