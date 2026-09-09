# Phase 34：不重新采集条件下的Shape特征优化

## 1. 目标与评估边界

本轮不增加新数据，继续使用同一名真实参与者的三个采集session：P00、P16、P17。任务仍为SPH抓握中的三分类shape预测，六个size全部保留并作为已知辅助输入。

为避免同一文件的重叠窗口进入训练和测试，本轮继续采用完整session留出并在文件级评价：

- 方向A：P16＋P17训练，P00测试；
- 方向B：P00＋P16训练，P17测试；
- 左右手分别训练和预测，最后合并36个测试文件；
- CNN固定80 epochs并运行seed 20260907/08/09；
- 指标为文件级Accuracy、Macro-F1和三类Recall。

经典模型的超参数只通过两个训练session之间的双向留一Macro-F1选择，未使用测试session标签。但本轮已经比较了多种特征和模型，并查看了P00/P17结果，所以模型间的“最佳项”属于探索性结果，不能代替未来新session上的一次性最终验证。

## 2. 尝试的方法

### 2.1 抓握阶段CNN

此前CNN使用稳定抓握区间内全部500 ms重叠窗口。本轮增加每个周期一个固定阶段窗口：

- onset：检测起点前100 ms至起点后400 ms；
- transition：检测起点后的前1 s；
- early hold：稳定区间前500 ms；
- late hold：稳定区间后500 ms。

目的在于检验shape信息是否主要存在于手指接触物体和建立抓力的动态过程，而不是静态保持阶段。

### 2.2 周期级静息参考归一化

对每个周期使用名义起点前1.5 s至0.5 s的1 s静息段计算四通道RMS，然后用相应通道的静息RMS缩放动作窗口。该方法试图减少不同session的电极接触和背景幅值差异。

### 2.3 跨session监督对比学习CNN

在原Shape交叉熵之外增加监督对比损失。只有shape与size相同、但来自两个不同训练session的窗口互为正样本；其余非自身样本作为负样本。配置为SupCon权重0.1、温度0.1，目的是显式拉近同条件的P16/P17表示。

### 2.4 显式协同与动作过程特征

新增两类文件级特征，并为每只手单独建模：

- Riemannian covariance：从稳定500 ms窗口计算4×4通道协方差，trace归一化后取矩阵对数的上三角，共10维，用于描述四块肌肉之间的协同关系；
- transition dynamics：把起点后1 s分为四个250 ms小段，计算每通道相对RMS轨迹、通道RMS占比、末段/首段对数比和通道相关系数，共30维，用于描述抓握建立过程。

六个size用one-hot附加到输入。比较Logistic Regression、RBF-SVM与shrinkage LDA。

### 2.5 固定1:1概率融合

将三种子的稳定段CNN文件级概率分别与transition-dynamics Logistic概率做固定1:1平均。权重未在测试集搜索，用于检验动态手工特征与CNN是否互补。

## 3. CNN结果

| 方法 | P16＋P17→P00 Accuracy | Macro-F1 | P00＋P16→P17 Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| 稳定段CNN基线 | 50.00%±2.78% | 41.31%±4.62% | 58.33%±4.81% | 47.89%±3.49% |
| onset CNN | 47.22%±4.81% | 38.67%±7.53% | 未运行 | 未运行 |
| transition CNN | 50.93%±1.60% | 40.99%±3.42% | 50.93%±3.21% | 40.84%±4.37% |
| early-hold CNN | 47.22%±2.78% | 37.03%±1.98% | 未运行 | 未运行 |
| late-hold CNN | 39.81%±1.60% | 34.02%±3.67% | 未运行 | 未运行 |
| 静息参考归一化CNN | 44.44%±0.00% | 38.06%±0.00% | 53.70%±1.60% | 44.50%±2.56% |
| 跨session SupCon CNN | 49.07%±4.24% | 41.64%±5.87% | 50.93%±8.93% | 42.39%±9.91% |

主要发现：

1. transition窗口在方向A的Accuracy只比稳定CNN高0.93个百分点，Macro-F1反而低0.32个百分点；在方向B明显下降，因此不能保留。
2. late hold最差，支持shape线索并不集中在稳定抓握末期，但动态窗口也没有解决右手类别塌缩。
3. 静息RMS归一化在两个方向都下降，说明session差异不是一个可以由静息幅值比例消除的统一增益。
4. SupCon在方向A基本持平，在方向B均值下降且种子波动显著增大。当前每只手每个训练session只有18个文件，跨session正样本多样性不足，对比约束容易放大偶然模式。

## 4. 显式特征模型结果

| 模型 | P16＋P17→P00 Accuracy | Macro-F1 | Cuboid/Cylinder/Sphere Recall | P00＋P16→P17 Accuracy | Macro-F1 | Cuboid/Cylinder/Sphere Recall |
|---|---:|---:|---:|---:|---:|---:|
| Transition dynamics＋Logistic | **58.33%** | 53.02% | 66.67/16.67/91.67% | **58.33%** | **58.16%** | 58.33/41.67/75.00% |
| Covariance＋transition＋RBF-SVM | **63.89%** | **64.42%** | 66.67/50.00/75.00% | 50.00% | 49.25% | 41.67/25.00/83.33% |

方向A中，协同组合RBF-SVM的混淆矩阵为：

```text
                 Pred cuboid  Pred cylinder  Pred sphere
True cuboid             8             4            0
True cylinder           5             6            1
True sphere             2             1            9
```

这次63.89%不仅来自sphere：三个类别Recall均达到50%以上，是本轮最好的单方向结果。但同一方案在方向B降到50.00%，说明它仍受训练/测试session组合影响，暂不能称为稳定的最终最佳模型。

Transition dynamics＋Logistic在两个方向的Accuracy都为58.33%，两方向平均Macro-F1为55.59%。它不是单方向最高，但方向稳定性和类别平衡明显优于CNN，因此是本轮最值得保留的候选方法。结果说明shape信息确实存在于抓握建立过程，只是让CNN直接从一个1 s波形学习，在当前样本量下不如显式提取相对变化轨迹。

## 5. CNN与动态特征融合

| 方向 | 稳定CNN | 固定1:1融合 | 变化 |
|---|---:|---:|---:|
| P16＋P17→P00 Accuracy | 50.00%±2.78% | 50.00%±2.78% | 0.00 pp |
| P16＋P17→P00 Macro-F1 | 41.31%±4.62% | 42.35%±5.62% | +1.04 pp |
| P00＋P16→P17 Accuracy | 58.33%±4.81% | **61.11%±0.00%** | +2.78 pp |
| P00＋P16→P17 Macro-F1 | 47.89%±3.49% | **57.73%±1.77%** | +9.84 pp |

融合在P17方向有效，尤其恢复了一部分cuboid预测；但在P00方向，cylinder Recall由CNN平均33.33%降到11.11%，所以总体Accuracy没有提高。它证明两种表示存在互补信息，但简单固定平均还不能成为跨方向稳定方案。

![方法比较图](../../artifacts/analysis/shape_existing_data_optimization/method_comparison.png)

## 6. 结论

本轮最重要的结论不是“CNN训练得不够久”，而是当前小样本条件下，CNN没有稳定学到跨session可迁移的shape动态。固定80 epochs已经能在训练session上达到很高准确率；继续增加轮数更可能强化session模式。

在不重新采集的限制下，最有效的方向是显式构造shape相关表示：

- 抓握开始后1 s的相对肌肉激活轨迹，比单纯稳定段幅值更可迁移；
- 四通道协方差能在部分session方向显著改善三类平衡；
- 简单静息幅值归一化不足以处理电极位置、通道比例、频谱和动作执行共同造成的域偏移；
- 对比学习需要更多独立session提供可靠正样本，当前三个session下不稳定。

当前建议保留`Transition dynamics＋Logistic`作为“跨两个方向最稳”的候选：两个方向Accuracy均为58.33%，方向平均Macro-F1为55.59%。`Covariance＋transition＋RBF-SVM`的63.89%只作为探索性单方向上限记录。由于P00和P17都已参与多轮方法比较，后续即使暂不采集，也应冻结候选方法，不再根据这两个测试session继续挑配置。

## 7. 产物

- 特征与模型代码：`src/semg_pipeline/run_shape_cross_session_coordination.py`
- 阶段、静息参考与SupCon实现：`src/semg_pipeline/cnn_data.py`、`src/semg_pipeline/cnn_models.py`、`src/semg_pipeline/run_shape_cross_session_hand.py`
- 汇总代码：`src/semg_pipeline/summarize_shape_existing_data_optimization.py`
- 经典模型结果：`artifacts/modeling/shape_cross_session_coordination_v2/`
- 完整汇总与图：`artifacts/analysis/shape_existing_data_optimization/`

