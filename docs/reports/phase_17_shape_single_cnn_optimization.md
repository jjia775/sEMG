# Shape单CNN优化：知识蒸馏、InceptionTime与SWA

创建日期：2026-08-31  
任务：仅`SPH`抓握、六种已知size，预测cuboid/cylinder/sphere。  
评估：冻结的5个参与者组fold，每折12人训练、3人测试，共534文件。  
主指标：文件级Macro-F1；同时报告Accuracy、Balanced Accuracy和类别召回。

## 1. 实验约束

- 所有实验继续使用`configs/shape_grouped_12_train_3_test.json`，没有改回15折LOSO。
- 测试参与者不参与归一化、epoch选择、蒸馏温度选择、Teacher训练或SWA参数选择。
- 每个候选都在相同534文件上输出一次文件级预测；统一汇总程序验证15名参与者、5个fold、真实标签和文件集合完全一致。
- 模型继续使用已知size选择对应分类头；本报告不代表未知size场景。

冻结对照为Size-specific MixUp CNN：Accuracy 43.07%、Macro-F1 42.18%、Balanced Accuracy 42.98%。

## 2. 方案一：五成员Teacher知识蒸馏

### 方案

Teacher由三个不同随机种子的size-specific MiniROCKET、Size-specific MixUp CNN和Extra Trees组成。为了防止外层测试泄漏，没有直接复用全局OOF Teacher概率；每个fold都只用当前外层训练参与者重新拟合Teacher，并对训练文件生成软标签。

Student仍是一个Size-specific小型CNN，训练损失为：

```text
Loss = 0.6 × MixUp CrossEntropy
     + 0.4 × T² × KL(Student/T, Teacher/T)
```

温度2、3、4只在每折12名外层训练参与者内部的3名验证参与者上比较。Fold 1–4选择温度3，Fold 5选择温度4；最终使用全部12名外层训练参与者重新训练Student。

### 结果

| 模型 | Accuracy | Macro-F1 | Balanced Accuracy | 参与者平均Macro-F1 |
|---|---:|---:|---:|---:|
| 原Size-specific MixUp CNN | 43.07% | 42.18% | 42.98% | 37.89% |
| 五成员Teacher蒸馏CNN | 41.39% | 39.79% | 41.27% | 37.23% |

蒸馏CNN的cuboid/cylinder/sphere recall为45.25%/21.02%/57.54%。直接蒸馏使cylinder召回进一步下降，因此不保留。

### 分析

Teacher的优势位于文件级概率融合，而Student按500 ms窗口训练。把同一文件的Teacher概率复制给全部窗口，会忽略文件内窗口难度和周期变化；同时Teacher对训练文件的in-sample软标签可能比跨参与者真实边界更确定。结果表明，当前形式没有把MiniROCKET和经典特征的互补信息有效压缩进CNN。

## 3. 方案二：InceptionTime式多尺度CNN

### 方案

编码器包含15/31/63/127四个并行时间卷积核、最大池化分支、两组残差连接和通道注意力，共约49.96万参数；输出继续接六个size-specific shape heads，并使用同尺寸MixUp。epoch选择规则与原CNN完全相同。

### 结果

| 指标 | 结果 |
|---|---:|
| Accuracy | 40.82% |
| Macro-F1 | 40.63% |
| Balanced Accuracy | 40.77% |
| 参与者平均Macro-F1 | 36.29% |
| cuboid/cylinder/sphere recall | 46.37% / 31.25% / 44.69% |

Fold 1达到44.44% Accuracy，但Fold 2/3/5分别只有38.83%/38.32%/35.19%，提升没有跨参与者组复现。模型不保留。

### 分析

并行多尺度卷积改善了部分参与者组，并使三个类别召回比TCN更均衡，但更大的网络没有稳定学习到参与者不变特征。结果再次说明当前瓶颈不是简单的时间感受野或参数量不足。

## 4. 方案三：蒸馏CNN＋SWA单权重模型

### 方案

每折沿用内部验证选择的蒸馏温度。SWA总训练长度固定为`max(20, 蒸馏最佳epoch+10)`，从`max(5, 蒸馏最佳epoch)`开始平均权重；结束后重新估计BatchNorm统计。部署时每折只保存一套SWA后的CNN权重，不需要Teacher或多模型概率集成。

### 结果

| 模型 | Accuracy | Macro-F1 | Balanced Accuracy | 参与者平均Macro-F1 |
|---|---:|---:|---:|---:|
| 原Size-specific MixUp CNN | 43.07% | 42.18% | 42.98% | 37.89% |
| EEGNet MixUp | 43.07% | 42.40% | 42.99% | 39.67% |
| **蒸馏CNN＋SWA** | **43.07%** | **42.46%** | **43.03%** | **39.54%** |

SWA模型的cuboid/cylinder/sphere recall为35.20%/35.80%/58.10%。相对原MixUp CNN，Accuracy不变，Macro-F1提高0.28个百分点，Balanced Accuracy提高0.05个百分点；相对EEGNet，Macro-F1只提高0.06个百分点。

### 分析

SWA修复了直接蒸馏造成的部分cylinder损失，并在Fold 4和Fold 5分别达到50.00%和46.30% Accuracy；但Fold 1和Fold 3下降，总体提升很小。它可以视为当前按Macro-F1最高的单CNN，但没有达到预设的1个百分点保留门槛，不能称为显著提升。

## 5. 结论

| 排名范围 | 单CNN | Accuracy | Macro-F1 | Balanced Accuracy |
|---|---|---:|---:|---:|
| 当前单CNN最高Macro-F1 | 蒸馏CNN＋SWA | 43.07% | 42.46% | 43.03% |
| 极轻量接近方案 | EEGNet MixUp | 43.07% | 42.40% | 42.99% |
| 原始稳定基准 | Size-specific MixUp CNN | 43.07% | 42.18% | 42.98% |

- 三项方案均已完成；没有一个单CNN在Accuracy上超过43.07%。
- SWA带来很小的类别平衡改善，但证据不支持将其描述为实质性准确率提升。
- 直接增加网络容量、扩大时间尺度或复制文件级Teacher概率都没有解决主要误差，瓶颈仍以跨参与者域偏移、训练文件数量和窗口/文件训练目标不一致为主。
- 如果继续研究蒸馏，下一版应使用训练参与者内部的文件级或周期级Student损失，让Student直接对齐Teacher的聚合层级，而不是把文件概率复制到每个窗口。

## 6. 产物

- 蒸馏与SWA：`artifacts/modeling/shape_cnn_distillation_grouped_12_3/`
- InceptionTime：`artifacts/modeling/shape_cnn_grouped_12_3_inception/`
- 统一比较：`artifacts/modeling/shape_grouped_12_3_comparison/`
- 代码：`src/semg_pipeline/run_shape_cnn_distillation_grouped.py`、`src/semg_pipeline/cnn_models.py`
