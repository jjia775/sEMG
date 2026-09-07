# Phase 31：P16＋P17 → P00跨session优化逐项测试

## 1. 固定协议

本轮目标是在同一人的跨采集session shape分类上继续提升。除特别标注的early stopping实验外，所有CNN均使用：

- P16＋P17训练，P00完整测试；
- 左右手分别训练；
- cuboid/cylinder/sphere三分类，使用全部六种size；
- 模型预测shape时知道size，但不知道P00 session编号；
- 500 ms窗口、250 ms步长，文件级概率平均；
- 固定80 epochs；
- 种子20260907、20260908、20260909；
- 归一化统计只使用P16＋P17；
- P00不参与梯度、归一化或内部early stopping。

每个种子测试相同的36个P00 SPH文件。Accuracy和Macro-F1均报告三种子均值±样本标准差，不用单次最高值代替均值。

## 2. 总体结果

| 顺序 | 方案 | Accuracy | Macro-F1 | 三次Accuracy | 是否保留 |
|---:|---|---:|---:|---|---|
| 0 | 原CNN，训练集通道Z-score，80 epochs | 36.11%±4.81% | 31.50%±2.52% | 38.89/38.89/30.56% | 对照 |
| 0b | 原CNN＋跨session early stop | 35.19%±1.60% | 30.02%±1.94% | 33.33/36.11/36.11% | 否 |
| 1a | 窗口四通道联合RMS | 34.26%±1.60% | 28.28%±3.38% | 33.33/33.33/36.11% | 否 |
| 1b | 窗口逐通道RMS | 33.33%±0.00% | 23.21%±5.67% | 33.33/33.33/33.33% | 否 |
| **1c** | **窗口逐通道Robust＋训练集Z-score** | **49.07%±1.60%** | **40.62%±4.02%** | **50.00/50.00/47.22%** | **保留** |
| 2 | Robust＋session增益/噪声/平移/Channel Dropout | 40.74%±5.78% | 34.33%±4.82% | 38.89/47.22/36.11% | 否 |
| 3 | Robust＋session/shape/size平衡采样 | 38.89%±7.35% | 34.27%±10.92% | 33.33/36.11/47.22% | 否 |
| **4** | **Robust＋GroupNorm CNN** | **50.00%±2.78%** | **41.31%±4.62%** | **50.00/52.78/47.22%** | **Accuracy最佳** |
| 5 | Robust＋半宽GroupNorm＋Dropout 0.4＋LS 0.05 | 43.52%±6.42% | 35.87%±5.10% | 47.22/36.11/47.22% | 否 |
| 6a | 手工特征线性经典模型最佳 | 38.89%±0.00% | 34.47%±0.00% | 38.89/38.89/38.89% | 否 |
| 6b | Robust MiniROCKET shared | 47.22%±0.00% | 36.14%±0.05% | 47.22/47.22/47.22% | 备选 |
| 6c | Robust MiniROCKET size-specific | 45.37%±5.78% | **43.13%±7.06%** | 50.00/38.89/47.22% | Macro-F1备选 |
| 7 | Robust＋GroupNorm＋P16/P17 CORAL | 43.52%±1.60% | 33.83%±1.29% | 44.44/41.67/44.44% | 否 |
| 8 | P01–P15预训练＋P16/P17微调 | 46.30%±1.60% | 35.89%±0.39% | 47.22/47.22/44.44% | 否 |
| 补充 | Robust＋GroupNorm＋early stop | 47.22%±10.02% | 41.82%±12.34% | 55.56/50.00/36.11% | 否，波动过大 |
| 补充 | GroupNorm CNN＋size-specific MiniROCKET 1:1 | 50.00%±2.78% | 42.15%±5.98% | 52.78/50.00/47.22% | Macro-F1轻微改善 |

相对原固定80轮CNN，当前Accuracy最佳的Robust＋GroupNorm平均提高13.89个百分点，Macro-F1提高9.81个百分点。

## 3. 逐项分析

### 3.1 输入归一化

联合RMS和逐通道RMS均失败。联合RMS保留通道幅值比例，但该比例本身会随电极重贴变化；逐通道RMS则完全消除了通道强弱关系，造成单类别塌缩。

逐通道Robust Scaling成功：每个窗口、每个通道先减median并除以IQR，再使用P16＋P17训练统计量做通道Z-score。它对少量极端峰值不敏感，同时比RMS更好地保留波形分布形态，是本轮最主要收益来源。

### 3.2 Session模拟增强

训练时加入0.8–1.25整体增益、0.75–1.33逐通道增益、噪声、±30 sample平移和10%通道衰减。结果比Robust基线下降8.33个百分点，说明当前强度破坏了有用类别线索；该组合停止。后续如再试，应一次只加入一种轻量增强并在独立session验证，而不是同时叠加。

### 3.3 平衡采样

P16/P17在文件层本来已经平衡，窗口数差异也很小。带放回的session＋shape＋size采样反而增加随机方差，Accuracy降到38.89%±7.35%，不保留。

### 3.4 GroupNorm

将BatchNorm替换为GroupNorm后，Accuracy从49.07%升到50.00%，三种子分别变化为0、+2.78、0个百分点，没有种子下降。提升较小，但GroupNorm不依赖运行时batch统计，更适合小样本跨session，因此与Robust一起保留。

当前最佳模型的三种子平均Recall为：

- cuboid：19.44%；
- cylinder：33.33%；
- sphere：97.22%。

总体50%主要来自sphere几乎全部正确，cuboid仍是最弱类别，因此不能只看Accuracy判断模型已经稳定。

### 3.5 小模型和常规正则化

编码器宽度由32/64/128减为16/32/64，并加入Dropout 0.4和Label Smoothing 0.05后，Accuracy降至43.52%。说明直接减少容量导致有效特征提取不足，右手问题也没有解决。

### 3.6 经典模型与MiniROCKET

使用相同P16/P17训练、P00测试、左右手拆分和size one-hot输入：LDA、Logistic Regression和Linear SVM均为38.89%；Extra Trees为34.26%±1.60%，Hist Gradient Boosting为36.11%。手工特征经典模型没有超过CNN。

5,000核MiniROCKET使用Robust输入。Shared版本非常稳定，三个种子均为47.22%，但倾向sphere；size-specific版本Macro-F1达到43.13%，高于单CNN，但Accuracy和种子稳定性较差。它对cylinder更有帮助，适合作为互补模型。

固定1:1 CNN＋MiniROCKET概率融合的Accuracy没有超过单CNN均值，Macro-F1只提高0.84个百分点；不进行基于P00的权重搜索。

### 3.7 CORAL

在每个训练batch内对齐P16和P17隐藏特征的均值与协方差，权重0.01。三种子cylinder Recall均为0，说明对齐同时消除了类别相关结构；未达到预设继续门槛，不扩大CORAL参数搜索。

### 3.8 P01–P15群体预训练

使用P01–P15的35,376个SPH窗口按手预训练20 epochs，再用P16＋P17以1e-4学习率微调80 epochs。结果46.30%±1.60%，低于从头训练的Robust＋GroupNorm。跨参与者预训练学到的变化与同人跨session变化不完全一致，且cylinder Recall仍为0，因此停止。

### 3.9 Robust＋GroupNorm early stopping

双向P16→P17/P17→P16早停得到单次最高55.56%，但三种子为55.56/50.00/36.11%，标准差10.02个百分点。均值和稳定性都不如固定80轮，不能把55.56%当成正式最佳结果。

## 4. 当前结论

如果第一指标是Accuracy，当前最佳实践是：

```text
逐窗口逐通道median/IQR Robust Scaling
→ P16+P17训练通道Z-score
→ 左右手独立size-embedding GroupNorm CNN
→ 固定80 epochs
```

三种子Accuracy为50.00%±2.78%，Macro-F1为41.31%±4.62%。观察到的最高单次52.78%来自seed 20260908，但它是查看三个P00结果后得到的最大值，只能作为上限记录，不能代替三种子均值。

如果更重视三类均衡，size-specific MiniROCKET的Macro-F1均值43.13%略高，但Accuracy更低且波动更大；CNN＋MiniROCKET融合只带来很小的Macro-F1改善。

## 5. 评估边界和下一步选择

虽然P00从未进入训练或归一化，但本轮已经反复查看P00结果来比较方案。因此从严格统计角度，P00现在是开发测试集，不应再被称为完全未查看的最终测试集。后续若继续根据P00分数调参，会产生测试集层面的选择偏差。

下一步有两个不同方向，需要在执行前明确：

1. **继续严格零校准**：冻结Robust＋GroupNorm方案，采集新的同人P18 session作为一次性最终测试；这是最严谨的下一步。
2. **允许接触P00**：可测试无标签P00自适应归一化/TENT，或每类1-shot/3-shot有标签校准；这些必须分别标记为无监督域适配或少样本校准，不能与当前零训练接触协议混报。

继续在相同36个P00文件上扩大网络或参数网格，得到的数字很可能越来越乐观，但不再代表可靠的新session泛化。

## 6. 主要产物

- 当前最佳CNN：`artifacts/modeling/shape_cross_session_robust_groupnorm_seed_20260907|08|09/`
- MiniROCKET：`artifacts/modeling/shape_minirocket_cross_session_hand_seed_20260907|08|09/`
- 经典模型：`artifacts/modeling/shape_classic_cross_session_hand_seed_20260907|08|09/`
- 群体预训练：`artifacts/modeling/shape_cross_session_population_pretrained_seed_20260907|08|09/`
- 主训练脚本：`src/semg_pipeline/run_shape_cross_session_hand.py`
- MiniROCKET脚本：`src/semg_pipeline/run_shape_minirocket_cross_session_hand.py`
- 经典模型脚本：`src/semg_pipeline/run_shape_classic_cross_session_hand.py`
- 群体预训练脚本：`src/semg_pipeline/run_shape_cross_session_pretrained_hand.py`
