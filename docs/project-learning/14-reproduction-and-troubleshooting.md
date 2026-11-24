# 14 复现手册与故障排查

## 1. 复现分三层

### A. CPU 工程复现

目标：测试、生成器、环境、专家重放和审计通过。无需模型与 GPU。

### B. 模型评测复现

目标：加载已有 base model 与 adapter，在冻结任务集上得到可核查逐任务结果。

### C. 训练复现

目标：从固定数据和 SFT 起点重新训练，生成 adapter、state、manifest，并按原协议评测。

初学者必须先完成 A，再做 B，最后才做 C。

## 2. CPU 工程复现清单

~~~text
python --version
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/generate_tasks.py --help
python scripts/audit_tasks.py --help
~~~

记录：Git commit、Python 版本、测试数、失败用例和命令。不要把生成结果写进正式 data 目录，除非明确执行数据版本更新。

## 3. 模型评测前检查

~~~text
base model 目录可加载
adapter_config.json 存在
adapter 权重文件存在
任务 JSONL 存在且哈希匹配
input contract 与 adapter 训练一致
scoring protocol 与报告一致
TRL/Transformers/PEFT 版本匹配锁文件
~~~

先用 `--limit 1` 或当前 CLI 等效参数做 smoke test，再运行完整 120 条。smoke 成功只证明接线可运行，不代表总体性能。

## 4. 如何判断后台任务状态

Linux 上组合检查：

~~~bash
ps -ef | grep -E 'train_sft|train_grpo|evaluate_model' | grep -v grep
nvidia-smi
tail -n 100 logs/<run>.log
ls -lh outputs/<run> artifacts/<summary>
~~~

解释顺序：

- 有进程 + 日志步数增长：大概率正在运行。
- 进程退出 + 日志 traceback：失败。
- 进程退出 + summary/manifest 完整：完成。
- GPU 0% 不一定失败，可能在加载/保存/CPU 环境步；需结合日志和进程。

## 5. 常见故障树

### 5.1 adapter_config.json 不存在

先搜索真实文件：

~~~bash
find /mnt/workspace -type f -name adapter_config.json -print
~~~

若只有 SFT adapter 而没有 GRPO adapter，说明 GRPO 输出没有同步或训练根本没产出。不要拿不存在的目录继续评测。

### 5.2 Path 类型传入第三方库报错

第三方 PEFT 某些版本要求字符串路径，可在调用边界使用 `str(path)`。但如果文件本身不存在，类型转换不会解决问题。

### 5.3 TRL helper 缺失或 tokenizer 没有 parse_response

这是版本组合/聊天模板兼容问题。优先安装 `requirements-training.lock` 的版本并运行最小 import 检查，不要混用平台预装的新旧包。

### 5.4 Qwen 模型出现 unexpected keyword

通常是 Transformers 与模型配置/第三方量化包不兼容。核对训练成功时的 manifest 和锁文件，避免只升级单个包导致 ABI/API 漂移。

### 5.5 summary 文件暂时不存在

评测脚本通常在全部任务结束后才写 summary。先检查日志最后的 index 是否仍增长、进程是否存在；不要在任务运行中把“文件不存在”直接判断为失败。

## 6. 结果归档规范

每个正式 run 应包含：

- 人类可读 run name。
- 完整命令。
- stdout/stderr 日志。
- adapter 与 tokenizer（训练 run）。
- training_manifest/trainer_state（训练 run）。
- 逐任务 JSONL 与 summary（评测 run）。
- 数据/任务 SHA-256。
- Git commit 和未提交修改状态。

如果云实例会释放，及时下载这些小型证据文件；大模型基座通常可从固定来源重新取得，但 adapter 和日志不可丢。

## 7. 不可比实验检查

比较两个 summary 前先程序化检查：

- tasks_sha256 相同。
- scoring_protocol 相同。
- input_contract、input_format 相同。
- model_id 和 SFT 起点匹配。
- generation 配置相同。
- 指标字段定义相同。

任何一项不同，都应明确说明比较回答的是不同问题。

## 8. 自测题

问：日志已经输出第 120 条任务，为什么 summary 还不存在？

答：脚本可能仍在汇总/写文件或终端还停留在 tail；先确认进程退出、日志结尾无 traceback、输出路径与命令一致。

问：评测命令退出码 0 是否足够？

答：不足。还需校验 summary 任务数、任务哈希、逐任务记录数、协议字段和异常/截断统计。

问：什么时候可以重跑而不覆盖旧结果？

答：使用新的、含模型/数据/seed/协议的 run name 和输出路径；保留旧产物作为审计证据。

## 9. 面试追问

问：你如何让别人从零复现？

答：锁依赖与 Python/CUDA 版本，提供数据生成与审计命令，保存训练 manifest/哈希/seed，区分 CPU、训练和评测阶段，并用冻结任务集和结构化 summary 验证输出，而不是只给一段 shell 历史。
