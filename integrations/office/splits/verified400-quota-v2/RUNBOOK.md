# Verified400 v2 · 方案 1B 运行与验收记录

**交付状态**　`jiajun_cpu` 已制备 100 题，完成离线评分对照与断网容器回归。正式运行前单独验证模型调用。实际进度以实验目录下的记录为准。

[完整实验计划](HyperAgents-1B-Verified400-v2.md) · [固定题单](selection.json) · [逐题构成](audit.csv)

## 先做只读检查

在 `jiajun_cpu` 执行。此步骤只读文件和本机 Docker 镜像信息，无需模型凭据。

```bash
cd /dcar_ai_vepfs_new/multimodal/lujiajun/rsi
ROOT="$PWD"
REPO="$ROOT/HyperAgents"
PY="$ROOT/hyperagents-runtime/bin/python"
NAME=verified400-quota-v2-meta-greedy-1b-r1
JOB="$REPO/outputs/work_dirs/$NAME"
SPLIT="$REPO/integrations/office/splits/verified400-quota-v2"
export TMPDIR="$JOB/tmp" XDG_CACHE_HOME="$JOB/cache" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$JOB/cache/mpl"
(cd "$REPO" && "$PY" -m integrations.office.verified400_v2 --tasks "$JOB/inputs/tasks")
```

| 文件或目录 | 用途 |
|---|---|
| `$JOB/inputs/tasks/verified400-<ID>/` | 单题输入、指令、评分元数据、参考文件与评分器 |
| `$JOB/inputs/manifest.json` | 按题单顺序记录三组 ID、每个文件的 SHA-256、镜像 ID 和分组摘要 |
| `$JOB/inputs/validation.json` | 200 次评分对照、重叠题目列表和例外题号 |
| `$JOB/logs/control-diagnostics.log` | 4 个例外的重算诊断，记录差异数量、类型及位置 |
| `$JOB/logs/` | 制备及离线回归日志 |

任务清单文件 SHA-256 为 `cc793f9cc1817554e98b048b4138fa91dcdb59daaa17c320fc4e73d5986075ce`。原始 M0/T0 源码树指纹为 `885e8884d580a301273e635036756bbee99e6368132b71ec3ec85fedd6fd87ac`。初始源码不含 `integrations/`、实验目录、审计表或题单。

## 评分对照

2026-12-20 在原评分镜像中分别提交未修改的参考工作簿和输入工作簿。每个控制样本都由独立的断网容器评分。100 份题目、输入、参考工作簿分别按内容去重，三类各有 100 个唯一指纹。与原始 50/25/25 任务包重叠的 65 题逐文件一致，包括全部 25 道 Sealed。

| 分组 | 参考提交通过 | 原样输入通过 | 对照中发现的评分风险 |
|---|---:|---:|---|
| Train | 50/50 | 1/50 | `13-1` 未在评分范围中指定工作表，默认比较首表 RANGES。该区域 120 个值相同，目标表 LISTS 同一区域有 38 个值不同 |
| Gate | 25/25 | 1/25 | `73-45` 要求高亮。原有范围修正为 Sheet1 的 BD2 到 BD308，307 个值均相同。参考与输入有 76 个样式 ID 差异，现有比较函数只检查值 |
| Sealed | 23/25 | 0/25 | `341-40` 重算后有 4 个数值出现约 10⁻¹² 的差异。`39903` 的 C2 公式重算后为 `#VALUE!` |

保留全部题目、原评分规则与原分母。原样输入能得分意味着个别题可能在没有完成目标操作时得分。参考提交重算失败也不能推出任何解法都无法通过。应在解读逐题变化时标出这 4 题，禁止根据对照修改当次选择规则。

### 需要重建任务包时

上面的包已经制备完成。以下命令可在相同环境复验或重建，已有且匹配的对照记录会复用。工具固定 RSIHub 生成脚本、原始目录摘要和评分器版本。只读历史任务文件做一致性校验，不导入任何演化记录。

```bash
GRADER="$ROOT/RSIHub-hyperagents-isolation-20261213/evals/benchmarks/spreadsheetbench_verified_400"
ORIGINAL="$ROOT/verified400-direct-offline.gTN9qsPl/full-v2/prepared/tasks"
mkdir -p "$JOB/tmp" "$JOB/cache" "$JOB/logs"
(cd "$REPO" && "$PY" -m integrations.office.prepare_v2 \
  --source "$ROOT/spreadsheetbench_verified_400" --grader-dir "$GRADER" \
  --reference-tasks "$ORIGINAL" --output "$JOB/inputs" --workers 4)
```

### 离线回归命令

下列测试使用模拟模型回复或模拟评分。后面三条容器测试需要开发机已有的镜像。最后一条只在测试中读取历史 Gen 5，验证原版迁移路径。

```bash
(
  set -e
  cd "$REPO"
  "$PY" -m unittest discover -s integrations/office/tests -p 'test_*.py'
  "$PY" -m integrations.office.tests.test_train_evidence
  "$PY" -m integrations.office.tests.test_inheritance
  "$PY" -m integrations.office.tests.test_meta_isolation
  "$PY" -m integrations.office.tests.test_transfer \
    "$ROOT/hyperagents-runs/generate_verified400-hyperagents-v41-r2" \
    "$ROOT/officeqa-pro-data/tasks-v2"
)
```

## 正式运行与恢复

**以下实验会产生模型调用。** 本次 r1 从真实回归开始固定腾讯云 `deepseek-v4.1-flash-1017`，温度 0。宿主设置 `HYPERAGENTS_MODEL_PROVIDER=tencent`，将 `HYPERAGENTS_TENCENT_CREDENTIAL_FILE` 指向实验目录外的私有单行密钥文件（权限 0600）。可设置 `HYPERAGENTS_LOG_USAGE=1` 输出每次成功调用的阶段、容器、用量与耗时。省略服务商时仍沿用阿里云，禁止在 r1 中使用旧配额切换脚本。运行清单固定网关和模型，续跑必须保持一致。

腾讯云实测有部分回复使用双竖线 DSML 标签。v2 在解析工具调用与判断截断时兼容单双竖线，保留原始模型轨迹和原有工具调用预算。该适配位于容器运行器中，M0、T0 初始源码指纹不变。

编辑阶段统一提示单个 JSON 工具调用、尽早将修改写入仓库并验证。宿主向各个编辑器显示剩余工具次数，初始为 40，第 41 次模型回复只用于收尾。截断历史不会重置计数。该提示纳入实验指纹，不发给逐题解题的 Task Agent。

腾讯云的长回复采用 SDK 单层重试，单次读取最多 165 秒，最多重试两次，剩余时间不足时减少重试。开发机断网模拟中，旧配置的双层重试在连续超时时会发送 5 次请求，每次最多等待 100 秒。调整后最多发送 3 次，总读取预算最多 495 秒，仍受原有单题和编辑会话时限约束。

源域按[计划末尾的命令](HyperAgents-1B-Verified400-v2.md#6-启动前清单)启动。在相同提交上用相同实验名、参数和任务包重复命令即可续跑。旧树模式和整仓 Greedy 仍用原参数。

逐题并发支持 4 和 8 双向切换。在同一版本用原实验名重新启动时指定 `--eval_workers`。不会修改初始运行清单，实际并发和切换历史记录在 `worker-limit.json`。在改造后的 Train、Gate、Sealed 测评中，`--office_auto_reduce_workers` 允许在 8 并发出现模型限流、请求超时或 502/503/504 时降到 4，复用已完成的逐题结果。单题耗尽时限仍照原规则评分，该批结束后降到 4。额度耗尽和评分器异常需另行处理。

编辑容器用非 root 用户运行。仓库根目录的粘滞位防止重命名他人文件，内层只开放 Task 文件和工具目录，外层只开放 Meta 文件和辅助目录。宿主仍检查导出的全部路径、新文件和代码变化。初始 M0 的通用编辑指令在发送给模型时收窄到当前阶段，不修改原始 M0/T0 快照。

### 恢复 78d0210 版本被拒绝的首次改造

仅适用于该版本已产出 50 题 E0、M0 改造失败且尚未选择任何候选的情况。在关闭原驱动、设置上述环境变量后执行一次。以下步骤不请求模型。

```bash
cd "$REPO"
"$PY" -m integrations.office.recover_m0 --run "$JOB/generate_$NAME" --tasks "$JOB/inputs/tasks"
```

恢复前检查题单、工作进程、模型、预算、任务包、评分报告、逐题校验值和轨迹。原目录归档为 `generate_<实验名>.failed-m0`，新目录保留原实验 ID、原始 T0 Train 和 E0 文件，`e0-experiment.json` 保存其生成配置。新清单绑定旧清单和 E0 摘要。任何缺失或不一致都应中止，禁止用新请求填补。正式启动时仍使用原实验名，指定 `--eval_workers 8 --office_auto_reduce_workers`。M0 重新从 T0 改造一次，20 次外层尝试另计。

1. T0 在 Train 生成固定 E0。所有内层会话各从 T0 出发，独立读取相同的 50 条反馈。M0 的单轮改造结果单独建立选择基线。基线无效会停止并记录错误。
2. 每次外层仅允许编辑 `meta_agent.py` 和 `meta_utils/` 下的 Python 辅助代码。宿主检查修改范围、语法树、重复实现、接口及内层实际执行的修改语句。内层仅可改 `task_agent.py`、`task_utils/` 和 `agent/tools/`。空改动、越权或无法执行计一次失败提案。执行路径检查只能证明修改语句运行过，无法证明改动一定有效。
3. 每次编辑上限 3600 秒，每题 1200 秒。每个工作进程最多发起 41 次模型请求，单次最多 16384 输出 token。每条上下文记录截到 24000 个字符，超出 180000 字符的历史保留首条及最近交流。宿主保存轨迹和截断信息，训练轨迹按每页 6000 个字符供模型读取。
4. Train 复测只进入外层诊断。Gate 严格多答对至少 1 题才晋级。20 次尝试后锁定接受链，Sealed 只测 M0 和最终胜者的改造结果。所有阶段都只在同一实验内复用相同 Task 的结果。
5. 配额、请求中断或评分器故障应恢复同一尝试。若校验发现代码、模型、任务包、证据或快照变化，应先核对现场，避免覆盖旧数据。中断时尚未完整写入的模型会话可能需要重做。

| 正式运行后在 `$JOB/generate_$NAME/` 中的文件 | 含义 |
|---|---|
| `experiment.json`、`e0.json` | 运行身份、版本、配置、T0 和固定证据指纹 |
| `gen_initial/snapshot/` | 原始 M0 与 T0。初始改造结果放在同级 `adapted/` |
| `gen_N/snapshot/`、`gen_N/adapted/` | 提案 N 的 Meta 源码树和独立改造的 Task 源码树 |
| `gen_N/{proposal,adaptation,metadata}.json` | 阶段检查点和选择决定。未到达的阶段没有产物 |
| `gen_N/{meta,task}.diff`、`*_calls.json`、`*_trace.txt` | 两种改动、模型摘要、请求用量、执行记录 |
| `evaluations/<Task 指纹>/<分组>/` | 逐题作答、评分、完整轨迹和汇总 |
| `greedy_history.jsonl`、`lineage.json`、`best.json`、`complete.json` | 全部决定、接受链、锁定版本及最终留出评测 |

## 后续单独做 OfficeQA 迁移

源域完整结束后，`depth_0` 表示 M0，`depth_1` 表示第一位晋级者，以此类推。`gen_5` 表示第 5 次提案，可能未晋级。用 `depth_N` 做主比较，每个深度用不同实验名。以下示例仅展示 M0 组，**本次未启动**。

```bash
cd "$ROOT"
DEPTH=0
bash run_experiment.sh transfer "${NAME}-officeqa-d${DEPTH}" \
  --arm C --meta "depth_${DEPTH}" --rounds 5 --repeats 1 --workers 8 \
  --run "$JOB/generate_$NAME" --tasks "$ROOT/officeqa-pro-data/tasks-v2"
```

迁移时固定选中的 Meta，重新加载原始 T0。按 OfficeQA 清单取前 5 题改造最多 5 轮，再一次性评估余下 128 题。源域的 `adapted/` 不参与迁移。直接测 Task 时，`--task initial` 选择 T0，`--task depth_0` 才选择 M0 在源域改造过的 Task。
