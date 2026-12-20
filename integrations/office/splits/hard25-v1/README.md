# HyperAgents 方案 1B｜固定 50 题 Train 和 25 题高难度 Gate

2026-12-20 · [正式题单](selection.json) · [逐题筛选记录](gate-audit.csv)

**交付状态**　数据已制备。下述 `meta_greedy` 模式是实现计划。尚未启动模型评测、演化或 OfficeQA 迁移。该题单用于比较 Meta 改造初始 Task 的能力，后续以同一模型、同一套运行时和同一份训练反馈评估所有候选。

## 1. 题单和来源

保留原 Train 50 题和 Sealed 25 题的内容及顺序。Gate 固定 25 题，含 16 道单元格操作、9 道工作表操作。三组共 100 个不同 ID，指令、输入工作簿和参考工作簿各有 100 个不同的文件指纹。

1. 在旧 Gate 上统计 19 个具有不同全量快照指纹的 HyperAgents 版本。来自 `generate_verified400-hyperagents-v41-r2` 的 initial 和 1～10，以及 `verified400-greedy-v41-g20-1218` 的 4、6、7、8、13、16、19、20。去掉继承或重复的快照。19 个版本共享谱系，不能视作 19 次独立实验。
2. 替换 19 个版本全部答对的 12 题。保留 9 道历史上有对有错的题和 4 道均未答对的题。
3. 在原 100 题之外，从其余 300 题中找出两个公开单模型基线均未通过、Tetra 流程通过的 13 题。仅使用公开通过标记。固定来源为 [GPT 严格提示](https://github.com/arthursolwayne/spreadsheet-agents/blob/e3f7d23f1e741e7e5605d7ea8ebedfb679e05316/gpt_54/eval_results.json)、[Opus 裸提示](https://github.com/arthursolwayne/spreadsheet-agents/blob/e3f7d23f1e741e7e5605d7ea8ebedfb679e05316/opus_46/eval_results.json) 和 [Tetra](https://github.com/arthursolwayne/spreadsheet-agents/blob/e3f7d23f1e741e7e5605d7ea8ebedfb679e05316/tetra/eval_results.json)。
4. 制备阶段用既有离线评分器检查原样输入和参考工作簿。排除参考工作簿重算后未通过的 `22-47`。入选 25 题的参考提交全部得 1，输入原样提交全部得 0。沿用原有评分标准。Gate 按 `SHA256("42:" + id)` 升序固定。

| 公开逐题记录回算 | 原 Gate | 新 Gate |
|---|---:|---:|
| GPT 严格提示 | 12/25 | 3/25 |
| Opus 裸提示 | 15/25 | 5/25 |
| Tetra 流程 | 20/25 | 20/25 |

这些记录参与过选题，表格只反映题单构成。不同评分环境和提示词会影响结果。新 Gate 对 DeepSeek 的实际难度，以及采用 M0 改造一次 T0 后的分数，都要等首次正式评估才能确定。不得根据该分数再次调整题目。CSV 中空字段表示该题没有对应记录。

`jiajun_cpu` 数据目录为

```text
/dcar_ai_vepfs_new/multimodal/lujiajun/rsi/HyperAgents/outputs/work_dirs/verified400-meta-greedy-hard25-v1/inputs/
  selection.json
  tasks/verified400-<id>/
```

本地与开发机的 `selection.json` SHA-256 均为 `651962e2377d04688b967ef0b816fe1e8ddb45813418dca031c80ee0b1980e13`。正式评测使用新目录的任务包，旧包不含新增 12 题。筛选记录、题单和评分器仅在宿主侧使用。

## 2. 实验协议

**研究问题**　随着 Meta 在表格任务上的改造能力提高，对 OfficeQA 的改造能力是否先升后降？把候选编号和实际接受次数分开报告。原始树和整仓 Greedy 模式保持原有行为。

| 设置 | 方案 1B |
|---|---|
| 起点 | 干净的初始 Meta M0 和初始 Task T0，不继承旧 Gen 3、8 或历史演化证据 |
| 训练反馈 | 同一份 T0 对全部 50 道 Train 的解题记录，缓存一次，所有版本共用 |
| 内层 | 冻结待评 Meta，在全新 T0 副本上调用一次改造流程，50 题共同产生一份 Task 补丁 |
| 外层 | 当前已接受 Meta 提出下一个 Meta，每次只生成一个候选，最多尝试 20 次，包含无效提案。M0 单独评估 |
| 模型与预算 | 固定一个可用的 DeepSeek V4.1 Flash 服务和具体版本，温度 0，种子 0，逐题并发 8，每项评估 1 次。工具、超时、上下文和模型调用上限跨候选一致 |
| 隔离 | 沿用无网络 Docker，宿主代理模型请求。凭据、评测代码、参考工作簿和隐藏题目不进入演化容器 |
| 选择 | 固定新 Gate 全部 25 题，候选通过数严格高于当前保留版本才晋级。平分、下降和无效均保留父代 |
| 最终评估 | 全部选择结束后，在原 Sealed 25 题评估 M0 和最终胜者各自改造出的 Task，若相同只评一次 |

### 初始化

1. 固化 Git 版本、镜像、服务商及模型、题单与任务内容、T0、M0、提示和预算指纹。新开实验，禁止混用旧分数。
2. 让 T0 在 Train 50 题上各执行一次，生成固定证据 E0。每题包含指令、结果、成败、错误类别和可按需读取的轨迹。去除验证器内部信息与答案。先给摘要，长轨迹分页读取，记录截断范围。
3. 冻结 M0，让它读取 E0，对全新的 T0 改造一次。保存这份 Task，在 Train 50 上收集改造反馈，在 Gate 25 上取得初始晋级分。若初始改造无法正常完成则报告并排查，不能用旧 Gate 分数替代。

### 每次外层尝试

1. **改 Meta。** 当前保留的 Meta 阅读自身实现、以往改造补丁及 Train 成败变化，包括被拒绝候选的训练记录。固定外层指令要求改进一次改造新 Task 的能力，记录修改动机和预期作用。禁止直接改 Task、写入题号或答案、读取 Gate 和 Sealed、访问网络。提示中不预设通用性或特化的方向。
2. **验 Meta。** 核对允许修改的 `meta_agent.py` 和专属 `meta_utils/**`，要求入口或实际调用的辅助逻辑有变化。拒绝空补丁、纯格式或注释、重复实现、越权和不可加载的改动。语法树比较只能过滤明显无效的变化，实际作用要结合下游结果判断。
3. **改 Task 一轮。** 新进程仅加载候选 Meta、原始 T0 和 E0。隔离外层历史和过去的 Task。允许修改该次 Task 副本的解题逻辑及其工具，固定 Meta 自身运行时。记录 Meta 调用轨迹、Task 补丁与快照，对照指纹确认起点未变。一次改造可以包含多次工具调用。没有有效 Task 改动的提案单列为无效。
4. **评价。** 将同一份改造后的 Task 分别用于 Train 50 和 Gate 25。Train 的逐题变化供下一次外层分析。Gate 分数只由宿主选择器使用，不能将 Gate 题目、分数和轨迹放入后续模型上下文。Sealed 全程封存。
5. **选择并落盘。** 只继承当选 Meta。复用父代已记录的 Gate 分，避免反复抽样。相同 Task 快照在相同环境复用逐题结果。无效提案占一次预算。网络中断、服务不可用、评分器异常从检查点恢复，不当作候选低分。基线及候选严格使用同一模型服务，额度耗尽时暂停。

每个尝试保存父代、Meta 与 Task 独立快照及补丁、证据指纹、逐题结果、通过数、接受原因、链深、调用量和运行时长。原始记录可重建接受链。按阶段和题号断点续跑，不重复已成功的改造。

### 预算与结论

若 20 次提案都有效，最多安排 50 + 21 × (50 + 25) + 2 × 25 = **1,675 次逐题作答**，另有 20 次外层提案和 21 次内层改造。该数不等于 API 调用数，也不包括故障重试或 OfficeQA。无效提案与复用结果会减少实际执行量。

Gate 每题 4 个百分点。若基线通过 b 题，严格晋级最多再发生 25−b 次。Gate 单调提高是选择规则本身的结果，不能独立证明能力提高。后续可在锁定谱系后追加中间节点的 Sealed 评估，验证是否真正泛化。

将来另行开展 OfficeQA 时，建议预先确定评估 M0 和各个不同的晋级版本。每组独立从 T0 开始，冻结 Meta，使用最初 5 道 OfficeQA Support，最多 5 轮改造，余下 128 题作 Query，各 1 次。与历史设置保持一致。另可补充一次改造的对照，以分辨源域 1 轮和目标域 5 轮的预算差异。不能用 OfficeQA 选父代。单条链上若出现先升后降，仍需检查策略变化、重复性及移除领域规则后的效果。

## 3. 后续代码提交计划

| 顺序 | 拟提交标题 | 范围与验收 |
|---|---|---|
| 1 | Add optional meta_greedy mode | 在 `generate_loop.py` 和 `experiment.py` 增加可选入口与参数校验，仅允许 SpreadsheetBench。拒绝继承旧整仓 Greedy 分数。旧模式回归不变 |
| 2 | Isolate Meta mutations | 在 `worker.py`、`sandbox.py` 和新增的 `meta_mutation.py` 分离外层权限，测试无效、重复、越权和超限处理 |
| 3 | Evaluate one-step adaptation from T0 | 从 `transfer.py` 抽取冻结 Meta 的调用逻辑，新增 `meta_evaluation.py`。固定 E0，验证 50 题只产生一次改造、每次起点相同 |
| 4 | Select Meta by fixed Gate score | 新增 `meta_greedy.py`，复用严格提分规则。检查基线、平分、退步、无效提案、训练反馈隔离及最终封存评测 |
| 5 | Persist and restore Meta lineage | 分开保存 Meta 和 Task，支持阶段恢复、指纹核对和 `initial`、`best`、指定提案或接受深度的 Meta 加载。验证迁移从 T0 启动 |
| 6 | Test and document the driver | 增加无 API 回归、断网容器测试和运行说明。真实调用与正式启动单独安排 |

**拟用命令**　以下参数待实现。数据目录和未来正式运行目录分开，保持原始输入固定。

```bash
cd /dcar_ai_vepfs_new/multimodal/lujiajun/rsi
INPUTS="$PWD/HyperAgents/outputs/work_dirs/verified400-meta-greedy-hard25-v1/inputs"
bash run_experiment.sh generate verified400-meta-greedy-train50-hard25-r1 \
  --domains spreadsheetbench --parent_selection meta_greedy \
  --max_generation 20 --eval_workers 8 --seed 0 --skip_staged_eval \
  --office_selection "$INPUTS/selection.json" --office_prepared "$INPUTS/tasks"
```
