# BME1322 Final Project：CourseBook-VerifyAgent

面向上海科技大学 BME1322《人工智能》（2026 秋）课程共建学习手册的可溯源防幻觉问答智能体。

## 1. 目录结构

```text
Projects/
├── README.md                  # 本复现说明
├── proposal.md                # 项目计划书（含系统架构图引用）
├── report.md                  # 书面报告（含实验分析、失败案例与组内贡献声明）
├── data.md                    # 语料来源、commit 锁定与获取方式（不提交原手册全文）
├── ai-usage.md                # AI 使用声明与核查纠错记录
├── requirements.txt           # Python 依赖清单
├── .env.example               # OpenAI 兼容接口配置模板（切勿提交 .env）
├── data/
│   └── eval_questions.jsonl   # 自建 72 题分层评测集（含可答题与超纲拒答题）
├── figures/                   # 架构图与色弱友好结果图
├── results/                   # results.csv、summary.json 与预测缓存
└── src/                       # 全部源码（语料解析、4工具、账本、核验器、基线、智能体、CLI与评测）
```

## 2. 运行环境与数据准备

- **测试环境**：Windows 11，Python 3.13.5（兼容 Python 3.10+），`numpy 2.4.2`、`scikit-learn 1.6.1`、`matplotlib 3.10.0`。LLM 接口完全基于 Python 标准库 `urllib.request` 实现标准 OpenAI 兼容协议，无需额外安装三方模型 SDK。
- **随机种子与确定性**：所有本地检索（BM25 + 词/字符 n-gram TF-IDF RRF）、跨章图谱展开、AST 算例计算、评测打分均为 100% 确定性算法；所有 LLM 调用统一固定 `temperature=0.0`。

### 安装依赖与拉取语料

```bash
pip install -r Projects/requirements.txt

# 拉取并锁定 BME1322 课程共建手册（不入库）
git clone https://github.com/BME1322-2026-ShanghaiTech/BME1322-2026F-ShanghaiTech.git Projects/data/raw_handbook
git -C Projects/data/raw_handbook checkout 6baec81
```

### 配置 OpenAI 兼容 API

```bash
cp Projects/.env.example Projects/.env
# 编辑 Projects/.env，填入 OPENAI_API_KEY、OPENAI_BASE_URL 与 OPENAI_MODEL
```

## 3. 复现命令与预期输出

所有命令均在 `Projects/` 目录下执行：

```bash
cd Projects

# 1. 离线零 API 成本单元测试（实测约 2.5s，预期 7/7 OK）
python -m unittest src.test_suite -v

# 2. 运行 3 场景实时演示（跨章关联 / 数值算例核验 / 超纲对抗拒答，实测约 15–25s）
python -m src.cli --demo

# 3. 进入多轮交互追问模式（共享 EvidenceLedger 证据账本）
python -m src.cli --interactive

# 4. 运行纯离线 BM25 基线（实测约 2.5s，零 API 成本）
python -m src.eval --systems B0_BM25 --force

# 5. 运行全量 72 题对照与消融实验（实测 6 线程并发约 3m12s，支持逐题断点续跑缓存）
python -m src.eval --systems B0_BM25 B1_DirectLLM B2_NaiveRAG Ours_VerifyAgent Ablation_NoCrossRef Ablation_NoRetryGate --workers 6

# 6. 重新绘制 3 张色弱友好结果图（输出至 Projects/figures/）
python -m src.plotting
```

## 4. 预期输出摘要（`deepseek-flash`，`temperature=0.0`，语料 `6baec81`）

| 系统 | 单节 Recall@5 | 跨章全节召回 | 可答题要点覆盖 | 算例数值准确率 | 拒答 F1 | 非法引文率 |
|---|---:|---:|---:|---:|---:|---:|
| `B0_BM25` | 1.000 | 0.532 | 0.703 | 0.155 | 0.947 | 0.028 |
| `B1_DirectLLM` | 0.000 | 0.000 | 0.423 | 0.214 | 0.588 | 0.056 |
| `B2_NaiveRAG` | 1.000 | 0.514 | 0.869 | 0.964 | 0.909 | 0.000 |
| `Ours_VerifyAgent` | **1.000** | **0.602** | **0.974** | **0.964** | **1.000** | **0.000** |

> 详细实验结果数值、总耗时与失败案例分析见 [report.md](report.md) 与 [results/results.csv](results/results.csv)。
