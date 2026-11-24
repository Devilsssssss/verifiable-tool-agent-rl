# 02 环境搭建与 CPU 验证

本章只执行轻量检查，不启动模型下载或 GPU 训练。

## 1. 版本依据

- `pyproject.toml` 要求 Python 3.11 及以上。
- CI 使用 Python 3.12。
- `requirements-training.lock` 固定训练栈版本，用于服务器复现实验。

初学阶段建议把“开发环境”和“GPU 训练环境”分开。先在本地完成生成器、环境、测试和审计学习，再去云端训练。

## 2. Windows PowerShell 开发环境

在仓库根目录执行：

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
~~~

如果 PowerShell 拒绝激活脚本，可在当前进程临时调整执行策略；不要为了一个项目永久降低系统安全设置。

## 3. Linux/WSL 开发环境

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pytest -q
~~~

## 4. 最小验证顺序

不要一上来跑训练。推荐依次执行：

~~~text
python --version
python -c "import toolrl; print(toolrl.__file__)"
python -m pytest tests/test_generator.py -q
python -m pytest tests/test_environment.py -q
python -m pytest tests/test_rollout.py -q
python -m pytest -q
~~~

前三组测试分别验证任务生成、环境业务规则和多轮调度边界。全量测试通过后，才说明本地 CPU 工程链基本完整。

## 5. 生成少量任务做人工检查

先查看 CLI 帮助，确认当前参数，不要凭历史命令猜：

~~~text
python scripts/generate_tasks.py --help
~~~

再按帮助中的真实参数生成一个临时小数据集。生成后重点检查：task_id、family、split、prompt、initial_state、goal、expert_plan、template_id。

临时输出不要覆盖仓库已有实验数据；使用独立临时目录。

## 6. 为什么本地不需要 GPU

以下工作主要是 Python/SQLite/JSON，CPU 足够：

- 任务生成与确定性检查。
- 环境工具和 Reward 单元测试。
- 专家轨迹重放。
- 数据泄漏、实体重叠和格式审计。
- 评测产物统计分析。

只有加载模型、SFT、GRPO 和大规模模型推理通常需要 GPU。

## 7. 云端训练前检查

在 GPU 实例上至少确认：

~~~bash
nvidia-smi
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA')"
~~~

显卡可见不代表训练依赖兼容。还要用项目锁文件安装依赖，并核对 transformers、trl、peft、datasets 的版本。

## 8. 常见故障

### 8.1 能 import torch，但训练脚本报第三方 API 不存在

原因通常是 TRL/Transformers/PEFT 版本组合不匹配。应优先恢复锁文件版本，而不是逐个随机升级。

### 8.2 GitHub 无法访问

这属于网络问题，不是代码错误。可在能访问的本地仓库打包后上传，或使用平台支持的持久存储；不要在失败 clone 后继续执行 cd 和安装命令。

### 8.3 adapter_config.json 不存在

说明指定目录不是有效 PEFT adapter，或云实例没有同步训练输出。先用文件搜索确认真实路径，不要仅把路径转换为字符串就认为问题解决。

## 9. 自测题

问：pytest 全通过是否证明模型效果好？

答：不证明。测试主要验证代码契约、业务规则和回归行为；模型能力需要在冻结任务集上运行真实推理评测。

问：为什么不能只记录 pip freeze？

答：pip freeze 能记录环境，但还需记录数据哈希、模型标识、adapter、seed、评分协议、输入契约和命令，否则无法判断两次实验是否可比。
