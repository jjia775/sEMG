# Shape CNN 固定50 mm完整LOSO报告

日期：2026-08-29

## 1. 研究问题

在物体尺寸固定为50 mm、抓握方式固定为SPH时，仅根据四通道sEMG区分cuboid、cylinder和sphere。该设计消除尺寸和抓握方式变化，用于判断跨参与者shape信息本身是否足够稳定。

## 2. 实验设置

- 模型：小型三层1D CNN（32/64/128通道）。
- 输入：四通道、500 ms、600采样点的预处理时序窗口。
- 归一化：仅使用每个外层训练折统计的逐通道z-score。
- 数据增强：无。
- 采样：无替换式均衡采样。
- 外层验证：15折参与者级LOSO。
- 内部验证：每折从训练参与者中固定选择3名参与者，用于文件级Macro-F1早停。
- 数据：5,857个窗口、89份文件、15名参与者。
- 文件类别数：cuboid 30、cylinder 29、sphere 30。
- GPU：NVIDIA GeForce RTX 5080，PyTorch 2.11.0+cu128。

## 3. 总体结果

参与者等权平均：

- 文件级Macro-F1：0.245。
- 文件级Balanced Accuracy：0.356。

89份文件合并计算：

- Accuracy：0.348。
- Macro-F1：0.334。
- Balanced Accuracy：0.349。
- cuboid召回率：0.167。
- cylinder召回率：0.414。
- sphere召回率：0.467。

合并混淆矩阵（行是真实类别，列是预测类别；顺序为cuboid、cylinder、sphere）：

| 真实\预测 | cuboid | cylinder | sphere |
|---|---:|---:|---:|
| cuboid | 5 | 15 | 10 |
| cylinder | 4 | 12 | 13 |
| sphere | 4 | 12 | 14 |

预测类别分布为cuboid 13、cylinder 39、sphere 37，模型明显较少预测cuboid。

## 4. 参与者差异

- P11最高：Macro-F1 0.667，Balanced Accuracy 0.667。
- P01、P03和P07达到0.5 Balanced Accuracy。
- P10最低：Macro-F1和Balanced Accuracy均为0。
- 多数参与者的测试集只有6份文件，因此单参与者指标变化步长很大，应以总体结果为主。

## 5. 结果分析

三分类随机基准的期望Balanced Accuracy约为0.333。本实验合并Balanced Accuracy为0.349，仅略高于随机水平，Macro-F1为0.334，也没有显示出可靠的shape识别能力。

固定尺寸没有显著解决跨参与者shape分类问题，说明此前表现较低并不主要是六种尺寸混合造成的。更可能的限制包括：

1. 三种shape在相同SPH抓握下产生的四通道肌电差异本身较弱。
2. 电极位置、肌肉激活策略和左右手带来的参与者差异大于shape差异。
3. 固定尺寸后文件数从534降至89，每名参与者每类通常只有左右手各一份，文件级估计方差很大。
4. 模型偏向cylinder和sphere，cuboid召回率仅0.167，说明当前时序表示没有学到稳定的cuboid边界。

## 6. 结论

固定50 mm、固定SPH抓握的CNN shape分类没有获得明显高于随机水平的总体表现。该结果不支持“仅通过固定一个尺寸即可显著改善shape分类”的假设。

下一步不建议立即为50 mm模型增加网络复杂度。更有价值的方向是：

- 对六个尺寸分别建立相同任务，判断50 mm是否只是困难尺寸；
- 先用现有80维特征运行固定50 mm经典模型，确认信息是否存在但CNN未提取；
- 分析手侧分层和通道/肌肉贡献；
- 尝试原始时序与手工幅值/频域特征的轻量双分支模型。

## 7. 产物

- 配置：`configs/modeling_shape_cnn_fixed_50mm.json`
- 结果：`artifacts/modeling/shape_cnn_fixed_50mm_loso/`
- 每折模型权重、训练历史、外层指标、文件预测和总体摘要均已保存。
