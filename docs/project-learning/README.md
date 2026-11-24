# Verifiable Tool-Agent RL：代码驱动学习教材

这套教材面向“只有 Python 基础、希望真正看懂并能讲清项目”的学习者。它不是把 README 扩写一遍，而是以仓库中的真实代码为主线，依次解释任务生成、Prompt、工具环境、状态转移、成功判定、Reward、SFT、GRPO、评测审计与实验结论。

## 使用边界

- 代码事实以当前仓库为准；涉及项目实现时必须给出真实文件、类或函数。
- TRL、Transformers、PEFT 内部实现只解释其公开职责，不把第三方库行为冒充成本项目代码。
- 数值教学例子会明确标注“教学推演”，不冒充真实实验日志。
- 专家轨迹回放只能证明环境、任务与评分协议自洽，不能证明模型能力。
- 当前项目没有证实 GRPO 稳定优于匹配 SFT；教材会解释这个负结果，而不会美化它。

## 推荐学习顺序

| 阶段 | 章节 | 学习目标 |
|---|---|---|
| 入门 | 00–02 | 建立项目全景，补齐 Python 工程知识，能在 CPU 上运行测试 |
| 环境 | 03–06 | 看懂任务、数据库、十个工具、轨迹与严格成功判定 |
| 训练 | 07–10 | 看懂 Prompt、专家数据、SFT、GRPO 的项目接线方式 |
| 实验 | 11–13 | 看懂评测、泄漏审计、位置捷径、失败归因与真实结论 |
| 求职 | 14–15 | 能独立复现轻量流程、回答面试追问并规划后续实验 |

## 目录

1. [00 项目全景](00-project-overview.md)
2. [01 Python 工程基础](01-python-engineering-basics.md)
3. [02 环境搭建与 CPU 验证](02-setup-and-cpu-verification.md)
4. [03 数据结构与任务生成](03-data-model-and-task-generation.md)
5. [04 SQLite 环境与状态转移](04-environment-and-state-transitions.md)
6. [05 十个工具的业务语义](05-tools-and-business-rules.md)
7. [06 轨迹、成功判定与 Reward](06-rollout-success-and-reward.md)
8. [07 Prompt、格式协议与模型可见信息](07-prompt-and-format-contracts.md)
9. [08 专家轨迹、SFT 与修复数据](08-expert-data-and-sft.md)
10. [09 Transformers 推理与多轮工具调用](09-transformers-policy-and-inference.md)
11. [10 GRPO 接线、奖励与参数更新边界](10-grpo-training-pipeline.md)
12. [11 评测、重放与审计](11-evaluation-replay-and-auditing.md)
13. [12 数据泄漏、位置捷径与泛化](12-leakage-shortcuts-and-generalization.md)
14. [13 实验结果与失败归因](13-experiments-and-failure-analysis.md)
15. [14 复现手册与排障](14-reproduction-and-troubleshooting.md)
16. [15 技术面试题与参考答案](15-interview-handbook.md)

辅助文件：

- [学习进度](LEARNING_PROGRESS.md)
- [源码覆盖表](SOURCE_COVERAGE.md)

## 学习方法

每章建议按“四遍法”完成：

1. 第一遍只读章节，回答“这个模块解决什么问题”。
2. 第二遍同步打开章节引用的源文件，沿函数调用顺序逐行核对。
3. 第三遍运行章节给出的 CPU 测试或轻量命令。
4. 第四遍合上文档，用自己的话画出数据流，并完成章末自测。

判断自己是否真正掌握的标准不是“看过”，而是能够解释：输入是什么、状态在哪里变化、输出如何评分、失败时哪一层负责。

## 当前完成状态

本目录按源码覆盖表逐步深化。章节存在不等于全部达到最终深度；以 [学习进度](LEARNING_PROGRESS.md) 中的状态为准。未核实的第三方实现细节会标记为“待源码验证”，不会凭空补写。
