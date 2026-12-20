# 数据来源、许可与复现获取说明

本项目**不向个人作业仓库提交课程共建手册原始正文副本**，仅提交语料解析代码与自建评测集索引（`Projects/data/eval_questions.jsonl`）。复现时按以下步骤获取并锁定同一语料版本即可获得一致的切片与索引。

## 1. 语料来源与版本锁定

- **数据集名称**：BME1322（2026 秋）课程共建学习手册正文（`chapters/ch01-*/chapter-01.md` 至 `chapters/ch20-*/chapter-20.md`，共 20 章）。
- **官方仓库**：<https://github.com/BME1322-2026-ShanghaiTech/BME1322-2026F-ShanghaiTech>
- **实验锁定提交（Commit Hash）**：`6baec81`（截至 2026-12-20 上游 `main` 最新快照；20 章 Markdown 正文合计 283,681 字符，包含 98 个二级节标题与 201 个三级节标题）。
- **许可说明**：遵循原课程仓库根目录 `LICENSE` 与上海科技大学 BME1322 课程教学使用约定；本仓库不二次分发原始手册全文，仅在运行时本地读取并输出受限长度的溯源引文片段。

## 2. 复现获取方式

在仓库根目录执行以下命令，将官方手册克隆至本地忽略目录 `Projects/data/raw_handbook/` 并检出锁定提交：

```bash
git clone https://github.com/BME1322-2026-ShanghaiTech/BME1322-2026F-ShanghaiTech.git Projects/data/raw_handbook
git -C Projects/data/raw_handbook checkout 6baec81
```

若本机已在同级目录克隆过课程手册（例如 `../BME1322-2026F-ShanghaiTech`），程序默认也会按 `HANDBOOK_DIR` 环境变量 → `Projects/data/raw_handbook` → `../BME1322-2026F-ShanghaiTech` 顺序自动查找，或通过命令行参数 `--handbook-dir` 显式指定。

## 3. 自建评测集说明

- **路径**：`Projects/data/eval_questions.jsonl`（随仓库提交，开源可审阅，共 72 题）。
- **分层构成**：
  1. `single_fact`（20 题）：单小节概念定义、性质与适用边界；
  2. `cross_chapter`（18 题）：需串联 2 个及以上章节/小节的对比或机制关联题；
  3. `numeric_calc`（14 题）：基于手册明确公式或医疗算例的定量验算题；
  4. `unanswerable`（20 题）：手册未收录的前沿概念、偷换前提的对抗题或编造章节号查询，用于评估拒答 F1 与防幻觉能力。
- **校验口径**：所有可答题的 `gold_sections` 均经脚本逐条核验，确保 100% 存在于 `6baec81` 解析后的规范小节索引中。
