# Phase 22：Size六档直接分类CNN

## 结论

在固定534份`SPH`文件、15名参与者和参与者级80%/20%五折上，直接输出六档的最佳CNN是`CE+CORAL+Huber`联合模型，文件级Accuracy 24.16%、Macro-F1 22.04%。它相对普通Softmax CNN提高Accuracy 0.94个百分点、Macro-F1 2.83个百分点。

该Accuracy与此前Linear SVR连续回归后映射档位的24.16%持平，但Linear SVR的Macro-F1更高，并且大跨度错误明显更少。因此本轮没有更新总体最佳；如果限定CNN，联合模型是当前六档Accuracy最高的CNN。

## 统一实验协议

- 数据：534个文件、35,376个500 ms窗口、4通道sEMG。
- 五折：每折12名参与者训练、3名参与者测试，完全复用`configs/shape_grouped_12_train_3_test.json`。
- 所有窗口、重复、左右手和文件随参与者整体划分。
- 每折内部再保留3名训练参与者选择epoch，外层测试参与者不参与选模。
- 文件内平均六档概率后才输出最终档位。
- 模型不知道真实shape或size；shape不作为输入。

## 方法

| 模型 | 最终输出 | 损失 |
|---|---|---|
| Softmax | 六档Softmax argmax | Cross-Entropy |
| CORAL | 五个有序阈值的通过数量 | 五阈值BCE |
| Hybrid | 六档Softmax argmax | 0.5 CE + 0.3 CORAL + 0.2 Huber |
| Hybrid+GroupDRO | 六档Softmax argmax | 联合损失+参与者动态权重 |

CORAL使用共享潜在分数和严格递增阈值，保证`P(size>30)`到`P(size>70)`单调不增。正式解码为五个累计概率中大于0.5的数量。

## 文件级结果

| 模型 | Accuracy | Macro-F1 | BAcc | 平均相差档数 | ≤1档 | >2档 |
|---|---:|---:|---:|---:|---:|---:|
| Softmax | 23.22% | 19.21% | 23.22% | 1.753 | 50.37% | 28.65% |
| CORAL | 21.54% | 21.33% | 21.53% | **1.599** | **54.68%** | **24.16%** |
| Hybrid | **24.16%** | **22.04%** | **24.18%** | 1.659 | 54.12% | 26.78% |
| Hybrid+GroupDRO | 23.60% | 19.97% | 23.60% | 1.672 | 52.62% | 27.15% |
| 既有Linear SVR映射 | **24.16%** | **22.72%** | — | **1.272** | **62.92%** | **12.92%** |

## 判断

- 联合监督优于只做Softmax，值得保留为后续CNN基线。
- 单独CORAL更少发生远距离错误，但完全命中率不足；适合做辅助头，不适合作为唯一输出头。
- Participant GroupDRO在size档位任务上没有提升，说明困难参与者加权可能放大了不稳定的尺寸幅值差异。
- 直接分类没有显著超过“回归后映射”。回归模型能够利用档位之间的距离信息，因此相邻档位稳定性反而更好。
- 当前总体最佳档位方案仍是Linear SVR映射；当前最佳档位CNN是Hybrid。

## 一致性与验证

- 四种新模型均覆盖相同534个文件和fold 1–5。
- 新模型文件集合与既有Linear SVR文件集合完全相同。
- 标准CORAL解码修正后重新完成内部epoch选择和全部五折，错误解码结果不纳入结论。
- 代码测试覆盖累计阈值单调性与六档概率合法性。

## 产物

- 训练程序：`src/semg_pipeline/run_size_classification_cnn_grouped.py`
- 结果：`artifacts/modeling/size_classification_cnn_grouped_12_3/`
- 开发记录：`docs/SIZE_CNN_DEVELOPMENT_LOG.md`
