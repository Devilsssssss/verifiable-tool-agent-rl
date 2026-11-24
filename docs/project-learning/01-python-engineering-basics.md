# 01 Python 工程基础：读懂这个仓库所需的最小知识

本章不系统教授全部 Python，只补项目中高频出现的工程概念。

## 1. dataclass 与不可变任务对象

`src/toolrl/schemas.py` 中的 `AgentTask` 使用 frozen dataclass。可以把它理解为“带类型声明的数据记录”：

- 字段名固定，避免到处传无结构字典。
- frozen 表示创建后不应原地修改，减少实验过程中任务被意外污染。
- `to_dict` 负责序列化；`from_dict` 负责从 JSON 数据恢复。

阅读时要区分：Python 类型提示帮助理解和静态检查，但不会自动验证所有运行时数据。真正从外部 JSON 读入时，`from_dict` 中的显式转换仍然重要。

## 2. 字典、列表、集合各自负责什么

项目中三者职责不同：

- 字典：任务的 initial_state、goal、工具参数和 JSON 结果。
- 列表：工具轨迹、消息历史、专家计划、订单条目。
- 集合：已观察的 user_id、已列出的 order_id、已检查的 order_id、库存检查记录。

环境使用集合特别关键。例如 `inspected_order_ids` 不是数据库业务状态，而是一次 episode 中的“认知状态”。它回答 Agent 有没有真正看过这个订单。

## 3. 类型提示与 Optional/Literal

在工具 schema 中：

- Optional 表示字段可能缺失或为 None。
- Literal 表示参数只能取一组枚举值。
- ReasonCode 环境把升级原因约束为两个合法 reason code。

但是 schema 约束不是最终业务规则。即使字符串属于 Literal，`escalate_to_human` 仍会根据隐藏目标订单状态检查它是不是本任务的正确原因。

## 4. JSON 序列化边界

模型工具调用、工具结果、任务文件和评测产物都使用 JSON。常见错误包括：

- 把 Python Path 对象直接传给只接受字符串的第三方函数。
- 把 None 发送到要求整数/字符串的工具参数。
- 模型生成带额外自然语言的“近似 JSON”，解析失败。

`normalize_tool_response` 与 `_drop_null_tool_slots` 分别在模型响应和工具参数边界做兼容处理，但它们不应该替模型修正业务决策。

## 5. 上下文管理与 SQLite

环境用 `sqlite3.connect(":memory:")` 为每个 episode 创建独立数据库。SQL 查询通常放在连接上下文中，使提交和异常处理更清楚。

要理解两类状态：

1. 持久业务状态：orders、order_items、refunds、returns、escalations 等表。
2. episode 辅助状态：trace、violations、observed_user_ids、inspected_order_ids 等 Python 属性。

严格成功同时依赖这两类状态。

## 6. 反射与工具枚举

`rollout.environment_tools` 会检查环境对象的公开方法，把十个工具包装成模型可调用 schema。它排除下划线开头的方法，也排除 `reset` 和 `get_reward` 等管理方法。

这是反射的实际用途：新增公开工具时工具列表可以自动发现。但风险是“不希望暴露的方法”如果命名和过滤不严，也可能进入工具集，所以 `tests/test_rollout.py` 明确检查工具数量和名称。

## 7. deepcopy 为什么出现

`run_episode` 把消息传给策略前使用深拷贝，防止策略实现意外修改主循环保存的消息历史。多轮 Agent 系统里，共享可变对象很容易造成难复现错误。

## 8. pytest 测试怎么看

读测试建议遵循 Arrange–Act–Assert：

- Arrange：生成任务、创建环境、reset。
- Act：调用工具或重放计划。
- Assert：检查 reward_report、数据库状态、违规记录。

`tests/test_environment.py` 比直接读全部实现更适合初学者，因为它展示了“什么行为应该成功、什么行为必须失败”。

## 9. 小练习

### 练习 1

解释为什么 AgentTask 应优先创建新对象，而不是修改已有任务的 initial_state。

参考答案：任务是实验样本，原地修改会使训练、验证或重放读取到不一致状态；frozen dataclass 能提前暴露这种污染。

### 练习 2

为什么 inspected_order_ids 用 set 而不是 list？

参考答案：只关心某个 ID 是否已经检查以及快速成员判断，不关心重复次数；set 更符合语义。

### 练习 3

模型调用工具时传入 `{"order_id": null}`，哪一层可能清理它？清理后是否一定能成功？

参考答案：rollout 的 adapter 或环境的 null-slot 清理可以移除 None，但缺失必填参数仍会触发 TypeError 并记录失败，不会凭空补出 order_id。

## 10. 面试追问

问：frozen dataclass 是否绝对不可变？

答：不是深不可变。字段如果引用可变字典或列表，内部内容仍可能被修改。因此项目仍需要在消息和状态边界使用复制，并避免共享对象。
