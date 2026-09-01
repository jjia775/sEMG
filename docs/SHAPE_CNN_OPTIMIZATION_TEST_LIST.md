# Shape CNN优化测试列表

创建日期：2026-08-29  
统一任务：仅SPH抓握，包含30–80 mm六种尺寸，预测cuboid/cylinder/sphere。  
统一验证：严格15折参与者级LOSO；测试参与者不参与归一化、早停或选参。  
统一指标：文件级Macro-F1（第一主指标）、Balanced Accuracy、Accuracy、各类别召回率和混淆矩阵。

状态：`[ ]`未开始，`[~]`进行中，`[x]`完成，`[-]`结果不支持继续。

## 基准

- [x] 经典80维特征模型：最佳Extra Trees，参与者平均Macro-F1 0.384、Balanced Accuracy 0.419。
- [x] 普通小型CNN：参与者平均Macro-F1 0.360、Balanced Accuracy 0.426。
- [x] 当前最佳size-specific CNN：参与者平均Macro-F1 0.412、Balanced Accuracy 0.450；推理时需要已知size。

## 优化测试顺序

1. [-] 文件级多实例学习：0.379/0.412，低于size-specific窗口CNN，不保留。
2. [-] 窗口长度：250 ms为0.377/0.412，500 ms为0.412/0.450，1000 ms为0.375/0.414；保留500 ms。
3. [-] 抓握建立阶段 + 稳定阶段双阶段输入：完整15折0.385/0.438，低于当前基线。
4. [-] Size-specific CNN + 跨参与者监督式对比损失：完整15折0.366/0.412，淘汰。
5. [-] GroupNorm替换BatchNorm：完整15折0.407/0.434，接近但未超过BatchNorm。
6. [-] 原始波形 + RMS包络双分支：完整15折0.375/0.434，淘汰。
7. [x] 概率集成：CNN+Extra Trees或多窗口均无提升；加入MixUp CNN后，三模型等权集成为当前最佳。
8. [-] 轻量Mixture-of-Experts尺寸组专家：完整15折0.387/0.429，淘汰。
9. [-] CORAL域对齐与参与者对抗训练：预筛或确认结果不稳定，不扩展15折。
10. [x] 置信度拒识曲线：80% coverage准确率47.31%，60% coverage为50.00%，50% coverage为52.81%。

## 扩展测试

11. [-] Hand-aware模型：hand embedding在开发折提升、确认折下降；size×hand专用头直接下降。
12. [-] Size/hand FiLM条件化：3折均未超过size-specific heads。
13. [x] 单因素正则化：label smoothing和时间平移下降；同尺寸MixUp完整15折Accuracy 44.94%，为弱改进候选。
14. [-] 无标签测试时AdaBN：开发折提升、确认折下降，且属于transductive设置，不保留。
15. [x] Size-specific CNN + MixUp CNN + Extra Trees等权集成：完整534文件Accuracy 45.88%、pooled Macro-F1 0.453、Balanced Accuracy 0.458；参与者平均Macro-F1 0.419、Balanced Accuracy 0.461，为当前全覆盖最佳。
16. [-] 第二随机种子预筛：普通CNN为0.381/0.428，MixUp CNN为0.355/0.378；加入原三模型集成后P01–P03准确率由44.66%降至40.78%或41.75%，不扩展剩余折。

## 下一轮执行队列

17. [x] 参与者内文件级5折诊断：Accuracy 56.55%、Macro-F1 0.566、BAcc 0.565；比零校准最佳Accuracy高约10.7个百分点。
18. [x] LOSO 1/2/3-shot校准：最佳3-shot原型法pooled Accuracy 46.37%、Macro-F1 0.465、BAcc 0.463；同文件零校准Accuracy 41.10%。
19. [-] 原始波形+STFT双分支：P01–P03为0.3799/0.4221，未超过基线0.3809/0.4306。
20. [-] 同文件窗口自监督预训练：P01–P03为0.3794/0.4099，未超过基线。
21. [-] feature-space MixStyle：P01–P03为0.3336/0.3843，明显低于基线。
22. [x] 3-shot原型校准3随机种子：同一399文件Accuracy 45.86%/47.87%/46.87%，均值46.87%±0.82个百分点。
23. [x] 最终融合：当前零校准三模型集成+三个原型种子等权，在同一399文件达到Accuracy 50.13%、Macro-F1 0.498、BAcc 0.501；需要每名参与者9份校准文件。

## 推进规则

- 每项先使用固定开发参与者验证实现正确性，但最终结论必须来自15折LOSO。
- 新模型至少同时报告相对普通CNN、Extra Trees和size-specific CNN的差值。
- 若开发与确认方向不一致，则记录为不稳定，不扩大更复杂版本。
- 不根据外层测试参与者结果反复调参。
- 最终候选再使用至少3个随机种子复跑。

## 统一12人训练/3人测试新增项目

24. [-] 多组参与者内部验证：首种子Accuracy 39.51%、Macro-F1 37.44%，低于原MixUp CNN，不扩展。
25. [x] Participant GroupDRO：三种子Accuracy 44.38%±1.00%、Macro-F1 44.10%±0.97%、BAcc 44.35%±1.00%；通过稳定性保留门槛。
26. [ ] `CYL+SPH`双抓握预训练后微调`SPH` shape；每折仅允许使用12名外层训练参与者。
27. [ ] 窗口＋周期＋文件联合损失。

说明：项目24以后使用固定`configs/shape_grouped_12_train_3_test.json`，与上方早期15折LOSO结果分开解释。
