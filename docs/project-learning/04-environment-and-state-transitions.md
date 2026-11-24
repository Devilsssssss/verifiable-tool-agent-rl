# 04 SQLite 环境与状态转移

## 1. 为什么选 SQLite

零售任务需要用户、订单、商品、库存、退款、退货与升级等相互关联的状态。SQLite 的优势是：

- 状态变化可查询、可回放。
- SQL 终态比自然语言声明更容易验证。
- 每个 episode 使用内存数据库，隔离简单。
- 工具可以模拟真实业务 API 的前置条件和副作用。

## 2. reset 的完整职责

`src/toolrl/environment.py::RetailToolEnvironment.reset` 不只是“清零 reward”。它会：

1. 关闭上一个连接。
2. 创建新的 `:memory:` SQLite 连接。
3. 创建表结构。
4. 把 task.initial_state 装入数据库。
5. 保存隐藏 goal。
6. 清空 trace、violations 和观察集合。
7. 保存初始业务快照，用于检查升级任务是否偷偷改变状态。

如果同一个 environment 实例连续评测两个任务而 reset 不完整，前一个任务的状态就会泄漏到下一个任务。

## 3. 七张核心表

`_create_schema` 创建 users、products、orders、order_items、refunds、returns、escalations。

可以按三类理解：

- 主业务实体：users、products、orders、order_items。
- 财务/售后结果：refunds、returns。
- 人工处置记录：escalations。

`_load_state` 使用固定表白名单与参数化占位符装载数据，避免把任意输入当作表名或 SQL 片段。

## 4. 两层状态机

### 4.1 业务状态机

例如 processing 订单可以被取消；shipped 订单不能取消；delivered 且不超过 30 天才能申请退货。

### 4.2 观察状态机

即使业务动作本身合法，也必须满足查找顺序：

~~~text
email -> lookup_user -> observed_user_id
observed_user_id -> list_orders -> listed_order_ids
listed_order_id -> get_order -> inspected_order_ids
inspected target -> mutation/escalation
~~~

观察状态机阻止模型利用隐藏 ID 直接修改订单。这也是项目对“Agent 是否真正搜索并理解目标”的约束。

## 5. preflight 与步数限制

`_preflight` 在工具执行前检查环境是否初始化、是否超过最大工具步数等。超过上限后，工具不能继续无限尝试。

这很重要：如果失败调用不计步数，模型可以暴力枚举订单 ID、商品 ID 或参数，直到撞对答案。

## 6. policy violation 与普通失败

`_policy_error` 用于记录违反业务或观察协议的调用；`_record_external_failure` 用于记录未知工具、参数解析失败等 rollout 层错误。

严格成功 `_goal_satisfied` 首先拒绝任何 violation。因此错误调用后即使最终数据库碰巧正确，也不会被算作严格成功。

## 7. 终态快照为什么重要

升级任务的正确行为通常是“不要修改业务状态，只记录一次人工升级”。

`_terminal_goal_satisfied` 会比较当前业务快照与初始快照。如果模型先违规取消或发起退货，再升级人工，不能因为最后存在 escalation 记录就判成功。

## 8. 一个失败轨迹

目标是 cancel_shipped：

1. 模型正确查到目标订单。
2. 错误调用 `cancel_order`，环境拒绝并记录 violation。
3. 模型随后调用正确 reason code 的 `escalate_to_human`。

此时 terminal goal 可能具备“升级记录存在”的部分条件，但严格 success 为 false，因为已经发生 policy violation。这个设计防止“先乱试，最后补救”被当成完全正确。

## 9. 对照测试

`tests/test_environment.py` 覆盖：

- 五类专家计划的终态。
- 未检查订单就直接变更必须失败。
- 错误升级原因必须失败。
- 检查干扰订单不能替代检查目标订单。
- 步数上限和 shaped/strict_shaped reward。
- 修复轨迹只在允许的错误类型下恢复。

## 10. 自测题

问：为什么数据库正确还可能 success=false？

答：严格成功还要求目标订单被检查、没有违规轨迹，并满足完整终态约束。项目评的是合规完成过程，不只是偶然终态。

问：为什么每个任务都新建内存数据库，而不是事务回滚？

答：新建更直接地隔离 episode，减少遗漏 Python 辅助状态或未回滚表记录的风险；代价是每次需要重建小型数据库，但任务规模很小。

## 11. 面试追问

问：SQLite 环境如何扩展到并行 rollout？

答：每个 rollout/episode 必须拥有独立连接与环境实例，不能跨线程共享同一 connection。并行器应在 worker 内创建环境，并保证任务和随机种子可追溯。
