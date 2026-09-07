# Phase 21：Size连续回归统一五折实验

## 结论

在与shape任务完全一致的534份`SPH`文件和固定参与者级5折上，size连续回归的当前最佳模型是ElasticNet，文件级MAE为12.72 mm、RMSE为15.37 mm。MiniROCKET的MAE为13.11 mm，但±10 mm命中率最高，为45.88%。单CNN中Huber+CORAL最好，MAE为13.10 mm、映射到六档后的Accuracy为23.78%。

CORAL相对普通Huber CNN将MAE降低0.44 mm，说明利用尺寸的有序关系有效；但CNN仍没有超过经典线性特征模型。当前主要问题不是训练轮数太少，而是跨参与者偏移、输出向中间尺寸收缩以及极端尺寸分离不足。

## 数据与评估

- 15名参与者，534个`SPH`文件，35,376个500 ms窗口，4个sEMG通道。
- 五个固定外层fold，每折12人训练、3人测试；15人恰好各测试一次。
- 五折测试组依次为P01/P02/P08、P12/P11/P03、P05/P13/P04、P15/P10/P06、P14/P07/P09。
- 选参、归一化和epoch选择均不使用外层测试参与者。
- 所有指标在窗口预测按文件平均后计算。
- 主指标MAE；辅助指标RMSE、Median AE、R²、CCC、±5/±10 mm、最近六档Accuracy/Macro-F1。

## 汇总结果

| 模型 | MAE mm | RMSE mm | ±5 mm | ±10 mm | 六档Accuracy | 六档Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| ElasticNet | **12.719** | **15.365** | 23.03% | 43.82% | 23.03% | 19.60% |
| Ridge | 12.810 | 15.569 | 23.22% | 42.51% | 23.22% | 21.73% |
| Linear SVR | 12.954 | 15.900 | **24.16%** | 44.19% | **24.16%** | **22.72%** |
| Huber+CORAL CNN | 13.099 | 15.959 | 23.78% | 42.51% | 23.78% | 20.24% |
| MiniROCKET+Ridge | 13.113 | 15.984 | 23.60% | **45.88%** | 23.60% | 21.14% |
| Hist Gradient Boosting | 13.274 | 15.949 | 21.72% | 41.76% | 21.72% | 19.43% |
| Extra Trees | 13.419 | 15.750 | 19.85% | 39.51% | 19.85% | 13.76% |
| Huber CNN | 13.542 | 16.571 | 21.35% | 43.26% | 21.35% | 19.86% |

由于真实标签间隔固定为10 mm，将连续预测映射到最近档位时，六档Accuracy与±5 mm命中率在本数据上相同。二者保留不同名称，是为了区分回归解释和实际档位决策。

## CNN五折结果

| 测试参与者 | Huber MAE | Huber+CORAL MAE | Huber epoch | Huber+CORAL epoch |
|---|---:|---:|---:|---:|
| P01/P02/P08 | 12.880 | 12.424 | 5 | 7 |
| P12/P11/P03 | 14.407 | 14.203 | 4 | 5 |
| P05/P13/P04 | 12.838 | 12.400 | 5 | 3 |
| P15/P10/P06 | 12.676 | 13.354 | 1 | 1 |
| P14/P07/P09 | 14.941 | 13.160 | 10 | 3 |

CORAL在4/5个fold降低MAE；唯一退化是P15/P10/P06折。普通Huber CNN第五折出现明显低估，CORAL减轻但未消除。内部验证选择的epoch范围较早，继续无约束增加epoch更可能加强训练参与者过拟合，而不是解决新参与者误差。

## 数据一致性审计

- 经典模型、MiniROCKET、Huber CNN和Huber+CORAL CNN均覆盖同一534个文件。
- 每个候选均包含fold 1–5；经典模型每个模型恰好534条文件预测。
- 数据集、窗口长度、外层参与者划分和文件级聚合规则一致。
- 项目原有21项单元测试全部通过。

## 产物

- 经典模型：`artifacts/modeling/size_classic_grouped_12_3/`
- MiniROCKET：`artifacts/modeling/size_minirocket_grouped_12_3/`
- CNN：`artifacts/modeling/size_cnn_grouped_12_3/`
- 开发记录：`docs/SIZE_CNN_DEVELOPMENT_LOG.md`
