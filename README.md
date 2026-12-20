# BME1322-AI-Assignments
BME1322 Artificial Intelligence coursework

## Final Project

- [CourseBook-VerifyAgent：课程共建手册可溯源防幻觉问答智能体](Projects/report.md)（[项目计划书](Projects/proposal.md)｜[复现说明](Projects/README.md)｜[语料与数据说明](Projects/data.md)｜[AI 使用声明](Projects/ai-usage.md)）：五步闭环核验智能体（BM25+TF-IDF 混合检索、跨章链接图谱展开、AST 安全算例计算器、证据账本状态保持与两级核验），72 题分层评测对照 4 基线与 2 消融（拒答 F1 1.000、要点覆盖 0.974、跨章要点覆盖 0.981、非法引文率 0.000）。

## 作业

- [Assignment 5：皮肤镜图像七分类、训练复现与热图归因](assignment5/report.md)：MLP/CNN/ViT 三结构 × 3 种子复现核对、独立推理与验证集温度缩放校准、选择性预测、自实现 Grad-CAM 与 Attention Rollout 及三项消融；[四题讨论](assignment5/analysis.md)
- [Assignment 4：医学数据的分类与回归](assignment4/report.md)：固定五折基线对齐、SVM 双核、树剪枝与岭回归、四项消融；[三题讨论](assignment4/analysis.md)
- [Assignment 0：用 AI 学 AI](assignment0/report.md)
- [Assignment 1：五子棋 AI 与 GUI](assignment1/README.md)
- [Assignment 3：血糖调控智能体（模型学习 + 价值迭代 / Q-Learning）](assignment3/report.md)：2000 回合统一数据、500 回合评估、数据量消融与 5 种子探索实验
- [Assignment 2：手写数字识别（朴素贝叶斯与小型贝叶斯网络）](assignment2/report.md)：Naive Bayes 测试集 0.8500，贝叶斯网络 0.6986；含 DAG 结构消融与置信度校准分析
- [探究阶段 R0：基线修正与实测结果](assignment1/R0_RESULTS.md)
- [无网络 MCTS：实现与实验](assignment1/MCTS.md)
- [批量叶评估与速度工程](assignment1/BATCH_EVAL.md)：采样吞吐优化、virtual loss 语义与实测
- [PILOT-03 试训结果](assignment1/PILOT_03_RESULTS.md)：评估占 69% 墙钟，下一步评估提速
- [评估并行化](assignment1/EVAL_SPEED.md)：screen/confirm 12.9s/32.5s，约 6–18×
- [PILOT-04 试训结果](assignment1/PILOT_04_RESULTS.md)：评估占比 69%→20%，发布 churn 成新瓶颈
- [后续训练设计讨论](assignment1/TRAINING_DISCUSSION.md)

### 2026-09-30 训练启动复验

原审计反例已消除；RTX 3060 Laptop 共享 CUDA Graph 推理和有界训练/恢复已验收，允许开始研究试训。当前入口、实测性能与尚未验收事项见 [TRAINING_GPU_REVIEW.md](assignment1/TRAINING_GPU_REVIEW.md)，配置为 `assignment1/configs/training/rtx3060-pilot.json`。

B1 教师采样、行为克隆、开发验证与自对弈衔接见 [BEHAVIOR_CLONING.md](assignment1/BEHAVIOR_CLONING.md)。当前仍是共享网络和混合棋盘训练。
