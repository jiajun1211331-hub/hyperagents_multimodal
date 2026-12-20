# SpreadsheetBench and OfficeQA Pro

This integration starts from official HyperAgents commit `59a68f672dfb92c74aeb7e61535d776fb36e172d`. It uses the upstream TaskAgent and MetaAgent interfaces, initial Meta prompt, default score_child_prop selection and archive format. SpreadsheetBench uses an isolated evaluation and mutation driver reached through generate_loop.py.

Use Python 3.12 with docker, litellm, numpy, gitpython, matplotlib and networkx. The development machine uses its existing verified spreadsheet and OfficeQA corpus images. Supply the existing credential by setting HYPERAGENTS_CREDENTIAL_FILE or HYPERAGENTS_API_KEY in the host process. The API implementation is LiteLLM, using the pinned DeepSeek V4.1 Flash model. The runner uses Docker attach for model requests on offline containers. The host alone can send model requests upstream.

```bash
python -m integrations.office.tests.test_inheritance

python generate_loop.py --domains spreadsheetbench \
  --run_id verified400-hyperagents-v41 --max_generation 10 \
  --parent_selection score_child_prop --eval_workers 3 --skip_staged_eval \
  --office_selection ../spreadsheetbench_verified_400_split_50_25_25/selection.json \
  --office_prepared ../verified400-direct-offline.gTN9qsPl/full-v2/prepared/tasks \
  --output_dir_parent ../hyperagents-runs
```

### Meta-only selection on Verified400 quota v2

Use `--parent_selection meta_greedy` for the fixed 1B protocol. Each proposal edits
only Meta. Every frozen Meta, including M0, adapts a fresh T0 once from the same
50 training examples. Only a strict improvement on 25 Gate tasks promotes a Meta.
After 20 attempts the driver locks the selection and scores the initial and
winning adaptations on Sealed. OfficeQA transfer is a separate command.

See the [1B runbook](splits/verified400-quota-v2/RUNBOOK.md) for offline preparation,
four known control exceptions, validation, resume and transfer by accepted depth.
The following command only checks an existing task package and the original agents.

```bash
python -m integrations.office.verified400_v2 --tasks "$JOB/inputs/tasks"
```

### Greedy SpreadsheetBench selection

For a new run replace `--parent_selection score_child_prop` above with
`--parent_selection greedy` and choose a fresh run ID. On jiajun_cpu use the
project launcher from the RSI root with the same prepared data and selection
arguments as your existing run, for example

```bash
bash run_experiment.sh generate verified400-greedy-01 \
  --domains spreadsheetbench --parent_selection greedy --max_generation 10 \
  --eval_workers 3 --skip_staged_eval \
  --office_selection "$SELECTION" --office_prepared "$PREPARED"
```

Set `SELECTION` and `PREPARED` to the absolute selection JSON and prepared task
directory. Repeat the command unchanged to resume. Omit the selection flag or
choose `score_child_prop` for a new tree run. Changing modes mid-run is rejected.

The initial snapshot sets the Gate baseline. Each attempt starts from the last
accepted **whole** snapshot (Meta, Task and shared files). Only a strictly higher
Gate pass count promotes a valid proposal. Ties, regressions and invalid proposals
consume one attempt and keep the parent. Infrastructure errors interrupt the run.
The incumbent keeps its recorded score. There is no extra Task adaptation loop.
The Gate measures Task performance, so promotion alone does not establish an
improvement in the Meta Agent. With fixed scores, this gives the same parent as
`best` with earliest tie breaking, while recording each decision explicitly.

- `--max_generation` counts proposals. The initial snapshot is extra.
- `archive.jsonl` contains all attempts. Rejected proposals remain available as
  Train history. Gate and Sealed results stay outside the Meta evidence.
- `greedy_history.jsonl` includes the seed and each decision with both scores,
  reason, active parent after selection, and depth. `lineage.json` lists accepted
  snapshots including the seed. `meta_revision_count` counts accepted direct
  changes to `meta_agent.py`, excluding edits to shared helpers alone.
- Resume rebuilds both files from archived attempts. At completion `best.json`
  points to the chain tip, and OfficeQA can still load `best` or a specific snapshot.

Run `python -m integrations.office.tests.test_greedy` for offline driver tests.

The prepared task package uses the prior experiment's pinned workbook verifier. Before running, verify the selected raw and prepared workbook pairs match. The 50 Train tasks provide evolution evidence. The 25 Gate tasks drive selection. The 25 Sealed tasks evaluate the seed and the Gate-selected candidate after evolution. To resume, add `--resume_from` with the existing generated run directory and use the same configuration and Git revision.

```bash
python -m integrations.office.experiment \
  --run ../hyperagents-runs/generate_verified400-hyperagents-v41 \
  --meta best --task best --tasks ../officeqa-pro-data/tasks-v2 \
  --output ../hyperagents-runs/officeqa-verified400-v41-best --workers 3
```

Meta and Task accept `initial`, `best`, `gen_10` or a complete snapshot directory. The direct evaluation invokes TaskAgent.forward and records both version hashes and meta_invoked=false. Add `--adapt-tasks` with a separately prepared OfficeQA development package to evaluate the specified frozen Meta Agent's effect. This mode checks for overlapping IDs and instructions, calls the specified Meta once on development evidence, saves the evolved Task and evaluates it on all 133 Pro questions.

Each prompt uses only its permitted local assets. Model transport is fixed to the approved model endpoint. Evaluation reports separate model errors and graded scores, and infra failures stop the run for resume. The run directory contains the archive, parent IDs, proposal and snapshot hashes, all candidate patches and task-level reports. The experiment and per-task fingerprints protect against resuming with changed benchmark assets or agent code.

### Frozen Meta transfer on OfficeQA Pro

Run each arm in a separate process with a separate output directory. Use the same
source run and tasks-v2 package for both. For example, inside the checkout:

```bash
python -u -m integrations.office.transfer --arm C --meta gen_5 --rounds 5 \
  --workers 4 --repeats 3 --run ../hyperagents-runs/generate_verified400-hyperagents-v41-r2 \
  --tasks ../officeqa-pro-data/tasks-v2 --output ../hyperagents-runs/officeqa-transfer/C
```

For A, change the arm and output directory to A. Both use the initial Task.
The first five manifest rows are support and the other 128 rows are query.
Only C adapts. Each round presents the frozen Meta with current support instructions,
predictions, grades and trace tails, then validates the edited Task. An unchanged
Task ends adaptation early. There is no query-based selection. Each repeat starts
fresh, with its own adaptation and evaluation checkpoints. Reuse the same command
to resume. Each arm writes config.json, trial directories and a running summary.json
with mean accuracy and sample standard deviation. API calls can be nondeterministic.

### Five-shot baseline

Use `--arm A5 --support-csv /path/to/officeqa_pro.csv --repeats 1` with a separate
output directory. The host verifies the CSV against the dataset manifest and
prepends the first five support questions and reference answers to each of the
128 query instructions. It passes no other CSV columns, support traces or task
packages to the worker. A5 uses the unchanged initial Task and never invokes
Meta. The prompt prefix is fingerprinted in the configuration and query cache.

Run `python -m integrations.office.tests.test_five_shot` to check the two direct
arms, support selection, prompt isolation and cache reuse without API calls.

For an already running single-trial A5 evaluation, keep the original checkout
and `--workers` value pinned. After the first checkpoint, copy
`integrations/office/assist_transfer.py` into the job directory. From the
original checkout, with the same host environment, use

```bash
PYTHONPATH="$PWD" python -u "$WORK_DIR/assist_transfer.py" \
  --output "$WORK_DIR/transfer" --run "$RUN" --tasks "$TASKS" \
  --support-csv "$CSV" --extra-workers 4
```

The helper checks the actual trial identity, works from the end of the list,
and publishes completed checkpoints for the original driver to aggregate.
`transfer/assist.json` records extra capacity separately. The helper stops
assigning work with two waves of unstarted queries remaining to reduce overlap.
If the driver reaches a slow case first, it keeps ownership and the helper
discards its copy. A new run can simply use the full count with `--workers`.

### Continue a selected greedy lineage

In a fresh greedy run, add
`--greedy_from /absolute/path/to/old-run/gen_5 --max_generation 10`.
The driver follows parent IDs back to the seed and verifies input partitions,
model, seed, snapshot hashes, train and Gate results, and strict Gate improvement.
Only the selected ancestry is copied. In this mode, numbering starts at 1 and
the maximum **includes** imported nodes. For example, initial → 1 → 5 becomes
1 → 2 → 3. Attempts 4 through 10 are new. Resolve the original Task using
`initial` as before. Each imported metadata record includes its source_genid.
Keep the same arguments when resuming. The source run stays unchanged.

## Verified400 v2 joint search without Test

Use the official `score_child_prop` selector with a fresh archive. The initial
Task is evaluated directly. Each of 50 subsequent proposals starts from the
selected parent's whole Agent repository. The parent Meta can change Task,
Meta and shared tools together. There is no frozen-Task adaptation phase.
The editor sees Train history only. Val drives parent selection. Empty patches
skip evaluation and still count as attempts. If the parent Meta fails to run,
the parent is marked invalid, with the upstream exception for the initial node.
The tree editor receives its remaining tool budget in the runtime message.
Malformed DeepSeek tool blocks without an invocation use the existing JSON
retry loop and count against the same 40 tool exchanges.

Run from the shared RSI directory on jiajun_cpu. Set the Tencent credential
file path in the host environment as described in the v2 runbook. Each job
needs its own prepared inputs, runtime and log directories. Use an independent
name and add `--office_tree_check` with `--max_generation 1` for the live
regression. That check uses Train 1–8 and substitutes Train 9 for validation.

```bash
export HYPERAGENTS_MODEL_PROVIDER=tencent HYPERAGENTS_LOG_USAGE=1
NAME=verified400-quota-v2-hyperagents-tree50-r1
JOB="$PWD/HyperAgents/outputs/work_dirs/$NAME"
export PYTHONPATH="$PWD/HyperAgents:$JOB/runtime"
bash run_experiment.sh generate "$NAME" --domains spreadsheetbench \
  --parent_selection score_child_prop --office_tree_v2 --max_generation 50 \
  --eval_workers 8 --office_auto_reduce_workers --skip_staged_eval --seed 0 \
  --office_selection "$PWD/HyperAgents/integrations/office/splits/verified400-quota-v2/selection.json" \
  --office_prepared "$JOB/inputs/tasks"
```

Use the same command on resume. The recorded fallback to four workers persists.
Completed task and verifier receipts are reused within this run. The driver
only dispatches Train and Val, records the Val winner and exits. Test and
OfficeQA require separate future decisions.
