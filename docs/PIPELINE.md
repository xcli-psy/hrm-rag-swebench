# HRM-RAG / SWE-bench 端到端 Pipeline 复现说明

> 适用场景：在 AutoDL 上复现“固定 Retriever 与共享上下文条件下，比较 HRM-Code 与 CoT baseline 的 SWE-bench 修复能力”  
> 项目根目录示例：`/root/autodl-tmp/hrm-rag-work`

# 一、完整框架

## 1. 研究目标

主实验比较：

```text
同一个 SWE-bench instance
+ 同一个 Retriever
+ 同一份 retrieved context
+ 同一推理预算
→ HRM-Code vs CoT baseline
```

最终流程：

```text
SWE-bench Verified instance
→ 精确 repository snapshot / base commit
→ BM25 文件级检索
→ 冻结 retrieval artifact
→ Shared Context Builder
→ 冻结 shared_context.txt
→ CoT baseline / HRM-Code
→ raw output
→ Unified Diff Parser
→ Git Apply Validator
→ SWE-bench Evaluator
→ resolved / unresolved
→ 批量汇总与失败分析
```

## 2. 公平性约束

HRM 与 CoT 必须共享：

- 相同 instance；
- 相同 repository base commit；
- 相同 BM25 retrieval artifact；
- 相同 Top-20；
- 相同 selected paths；
- 相同文件顺序与内容；
- 相同 shared context；
- 相同 context SHA256；
- 相同总长度预算；
- 相同最大输出长度；
- 相同 patch 协议；
- 相同 evaluator。

严禁：

- 为不同模型分别检索或选文件；
- 注入 gold file；
- 根据结果为单实例调 Retriever；
- 将 environment error 算作模型失败。

## 3. 三层运行结构

### 工程 Smoke Test

规模：1 个 instance、1 个样例模型。

目标：证明 retrieval、context、generation、parser、validator、evaluator 各自可运行。Smoke 不作为正式实验结论。

### 5～10 实例 Pilot

目标：证明端到端 pipeline 可批量、可恢复、可分类失败。

必须检查：

- gold canary 全部通过；
- HRM 与 CoT 的 context SHA 相同；
- parser 不出现系统性失败；
- evaluator 区分模型失败与环境失败；
- resume 能跳过完成项；
- 每实例目录隔离。

### 正式实验

正式运行后冻结：

- Retriever；
- context policy；
- instance manifest；
- prompt；
- tokenizer revision；
- model revision；
- generation config；
- evaluator version。

# 二、AutoDL 配置

## 1. 推荐配置

```text
CPU：4 核或以上
内存：16GB 或以上
GPU：RTX 4080 SUPER 32GB 或同等级
数据盘：建议 150GB～200GB 可用
Python：建议 3.10 或 3.11
```

适合：

- BM25；
- tokenizer；
- CodeRankEmbed；
- 1～2B 代码模型推理；
- HRM-Code 1.18B 推理；
- 多仓库 snapshot；
- 批量 orchestration。

## 2. 最低无卡配置

```text
CPU：2 核
内存：8GB
GPU：无
```

可完成：

- JSON/JSONL 与 SHA256；
- shared context；
- snapshot registry；
- patch parser；
- Git validator；
- evaluator orchestration。

不推荐：

```text
0.5 核 CPU + 2GB 内存
```

该配置只适合轻量文件处理，不适合 Lucene、tokenizer、大数据集、Git 打包或批量任务。

## 3. GPU 使用阶段

| 阶段 | GPU |
|---|---:|
| Dataset / manifest | 否 |
| Repository preparation | 否 |
| BM25 | 否 |
| Shared context | 否 |
| Snapshot registry | 否 |
| Gold apply / evaluator | 本地不需要 |
| CodeRankEmbed embeddings | 是 |
| CoT 推理 | 是 |
| HRM-Code 推理 | 是 |

## 4. 存储建议

| 内容 | 建议空间 |
|---|---:|
| Repositories | 10～30GB |
| Hugging Face cache | 20～60GB |
| Model checkpoints | 5～30GB |
| SWE-bench / evaluator | 5～15GB |
| Snapshots | 10～40GB |
| Logs / artifacts | 10GB 以上 |

## 5. 网络要求

可能需要：

- Hugging Face 或镜像；
- GitHub，或本地 repository snapshot；
- Modal；
- PyPI。

网络不稳定时：

```text
GitHub → 预生成 shallow bare Git snapshot
Hugging Face → 联网一次下载本地 Parquet/Arrow，之后离线读取
```

## 6. 环境变量

建议固定：

```text
PYTHONPATH=<project>/src
HF_HOME=<persistent-hf-cache>
TOKENIZERS_PARALLELISM=false
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
```

`OMP_NUM_THREADS` 必须是正整数，不能设为 `0.5`。

## 7. 版本冻结

正式实验前记录：

```text
Python
PyTorch
CUDA
Transformers
Datasets
SentenceTransformers
Pyserini
Java
Git
Modal
SWE-bench commit
项目 Git commit
模型 revision
tokenizer revision
```

建议保存在：

```text
runs/environment_snapshot/
```

# 三、推荐目录结构

```text
hrm-rag-work/
├── configs/
│   ├── retrieval/
│   ├── shared_context/
│   ├── models/
│   └── evaluation/
├── data/
│   ├── swebench_verified_retrieval_pilot/
│   └── external/swebench_verified_hf_snapshot/
├── repos/retrieval_pilot/
├── artifacts/
│   ├── bm25_pilot/
│   ├── coderankembed_pilot/
│   ├── repository_snapshots/
│   └── shared_context/
├── runs/
│   ├── environment_snapshot/
│   ├── bm25_pilot_freeze/
│   ├── shared_context_freeze/
│   ├── snapshot_registry/
│   ├── evaluator_gold_canary/
│   ├── cot_baseline/
│   ├── hrm_code/
│   └── end_to_end_pilot/
├── scripts/
├── src/hrm_rag/
└── third_party/SWE-bench/
```

# 四、每一部分的构建方法

## 1. Dataset 与 Instance Manifest

从 SWE-bench Verified 冻结 5～10 个实例。

选择原则：

- 尽量来自不同 repository；
- repository 可 checkout；
- base commit 可访问；
- gold patch 存在；
- evaluator 环境可运行；
- 初期每 repository 最多一个 instance；
- 不使用参与调试的 smoke instance。

必须分离：

### Retrieval-safe manifest

只包含：

```text
instance_id
repo
base_commit
problem_statement
非答案元数据
```

不得包含：

```text
patch
test_patch
gold paths
FAIL_TO_PASS
PASS_TO_PASS
```

### Evaluation-only manifest

只供评估阶段读取，可包含 gold patch、test patch、gold paths 和测试列表。

输出：

```text
pilot_instances.safe.jsonl
pilot_gold_files.eval_only.jsonl
pilot_selection.json
```

验收：

```text
instance_id 唯一
safe manifest 无 gold 泄漏
base_commit 为 40 位 SHA
```

## 2. Repository Preparation

每个实例独立目录：

```text
repos/retrieval_pilot/<instance_id>/
```

必须满足：

```text
HEAD == base_commit
working tree clean
base tree SHA 已记录
```

不同 instance 不应共用一个会被反复 checkout 的仓库。

## 3. BM25 Retriever

正式配置：

```text
retriever_name = swebench_bm25
query = problem_statement
document_encoding = file_name_and_contents
include_tests = false
top_k = 20
dependency_expansion = false
gold injection = false
instance-specific tuning = false
```

每个源文件对应一个 document：

```text
relative_path
+ 换行
+ 完整文件内容
```

输出：

```text
documents.jsonl
BM25 index
retrieval.jsonl
BM25 config
candidate corpus SHA256
retrieval SHA256
```

验收：

```text
retrieval.v1
instance/repo/base commit 正确
query SHA 正确
Top-20 完整
重复运行 artifact hash 稳定
```

## 4. Candidate Corpus Freeze

所有 Retriever 必须复用同一个 `documents.jsonl`。

CodeRankEmbed 不能重新扫描 repository 或改变文本顺序。

冻结：

```text
candidate_manifest.jsonl
candidate_manifest.meta.json
source_documents_sha256
candidate_manifest_sha256
path_order_sha256
document_text_hash_sequence_sha256
```

Gold 只能用于 evaluation-only presence audit，不能参与检索。

## 5. Shared Context Builder

推荐第一版：

```text
BM25 Top-20
→ 按 rank 顺序
→ whole-file greedy packing
→ 超预算文件跳过
→ 不写 retrieval score
```

预算：

```text
模型总长度：4096
最大输入：3072
最大输出：1024
```

必须使用正式 CoT tokenizer 和 HRM-Code tokenizer 同时检查。只有当加入文件后两者都不超预算，才能选入。

不能为两个模型分别装箱。

文件格式建议：

```text
===== FILE: relative/path.py =====
<file contents>
===== END FILE: relative/path.py =====
```

每个 instance 输出：

```text
shared_context.txt
shared_context.json
```

JSON 至少记录：

```text
instance_id
base_commit
retrieval SHA
policy SHA
selected_paths
skipped_paths
file order
context SHA
两个 tokenizer 的 ID/revision/token count
输入预算
```

验收：

```text
HRM 与 CoT 读取同一 context
context SHA 完全一致
两个 tokenizer 均不超预算
重复运行 hash 不变
```

## 6. Snapshot Registry

目标：Evaluator 不依赖 GitHub即可取得精确 base repository。

推荐：

```text
depth-1 shallow bare Git repository
```

保存：

```text
base commit
base tree
完整 blobs
snapshot path
snapshot hash
network_required=false
```

输出：

```text
artifacts/repository_snapshots/<instance_id>/source.git
artifacts/repository_snapshots/<instance_id>/snapshot.json
runs/snapshot_registry/snapshot_registry.jsonl
runs/snapshot_registry/snapshot_registry.summary.json
```

验收：

```text
snapshot HEAD == base_commit
snapshot tree == source tree
git fsck 通过
本地 clone 与 checkout 通过
```

## 7. Gold Patch Materialization

推荐流程：

```text
联网一次下载官方 SWE-bench Verified dataset snapshot
→ 固定 dataset revision
→ 保存本地 Parquet / Arrow
→ 以后完全离线读取
```

不要长期依赖在线 `load_dataset(dataset_id)`，因为离线模式下可能缺少 Hub 元数据。

输出：

```text
gold_instances.eval_only.jsonl
gold_predictions.jsonl
gold_canary_manifest.jsonl
gold_materialization.summary.json
```

验收：

```text
每个 instance 有非空 patch
repo/base_commit 与 safe manifest 一致
patch SHA 已记录
dataset revision 已记录
```

## 8. Local Gold Apply Gate

每个实例：

```text
clone local snapshot
→ checkout base_commit
→ git apply --check
→ git apply
→ 检查 changed files
→ 删除临时目录
```

输出：

```text
local_apply.results.jsonl
local_apply.summary.json
```

要求：

```text
apply check 成功
实际 apply 成功
changed files 非空
主仓库未污染
```

## 9. Modal / SWE-bench Gold Canary

将官方 gold patch 作为 prediction，交给与正式模型相同的 evaluator。

每个 instance 必须：

```text
completed = true
resolved = true
environment_error = false
```

Gold patch 都无法 resolved 的 instance，不能进入正式模型实验。

## 10. CoT Baseline

建议至少选择一个约 1～2B 的代码模型，与 1.18B HRM-Code 做 parameter-matched comparison。

必须冻结：

```text
model ID/revision
tokenizer ID/revision
prompt template
system prompt
temperature
top_p
do_sample
max input tokens
max new tokens
dtype
seed
```

输入：

```text
problem statement
shared_context
统一 diff 输出要求
```

输出：

```text
model_run.json
raw_output.txt
prediction.jsonl
input/output token count
runtime
```

## 11. HRM-Code Runner

队友需交付：

```text
checkpoint
checkpoint SHA256
模型配置
tokenizer
输入格式
输出格式
加载方法
最大长度
dtype
```

Runner 必须：

```text
读取同一 shared context
检查 4096 总长度
执行确定性推理
记录 raw output
记录 token、耗时、峰值显存
输出统一 model_run.v1
```

## 12. Unified Diff Protocol

推荐只允许：

```text
diff --git
--- / +++
合法 @@ hunk
无自然语言解释
```

必须冻结：

```text
是否接受 Markdown fence
是否自动去 fence
空 patch 如何记录
多 patch 如何处理
截断如何分类
```

建议失败类别：

```text
empty_output
no_patch_found
invalid_unified_diff
truncated_generation
git_apply_failure
test_failure
environment_error
timeout
resolved
```

## 13. Parser 与 Validator

Parser：

```text
提取 unified diff
处理允许的 fence
检查 header 和 hunk
记录 warning
```

Validator：

```text
临时 worktree/clone
checkout base_commit
git apply --check
记录 changed files
清理临时目录
确保主仓库不污染
```

输出：

```text
model_patch.diff
patch_parse.json
patch_validation.json
```

## 14. Batch Harness 与 Resume

每实例独立目录：

```text
runs/<experiment>/<instance_id>/
```

至少保存：

```text
retrieval reference
context reference
model config
raw output
prediction
parse result
validation result
evaluation result
console log
status
```

Resume：

```text
已成功阶段跳过
失败阶段单独重试
环境错误和模型错误分开
有限重试
禁止无限循环
```

## 15. End-to-End Pilot

完整运行：

```text
safe manifest
→ frozen BM25
→ frozen shared context
→ CoT
→ HRM
→ parser
→ validator
→ evaluator
→ summary
```

必须满足：

| 检查 | 要求 |
|---|---|
| Gold canary | 全部通过 |
| Context SHA | HRM 与 CoT 相同 |
| Token budget | 都不超过 4096 |
| Parser | 无系统性失败 |
| Validator | 不污染仓库 |
| Evaluator | 能识别 environment error |
| Resume | 中断后可继续 |
| Summary | 自动汇总 |

## 16. 正式实验指标

功能指标：

```text
Resolved Rate
Patch parse success rate
Git apply success rate
Test execution success rate
```

效率指标：

```text
输入 tokens
输出 tokens
生成时间
峰值显存
Evaluator 时间
```

失败分析：

```text
retrieval miss
context omission
invalid diff
truncation
apply failure
test failure
environment failure
timeout
```

# 五、已完成与待完成

## 已完成

### Retrieval

- SWE-bench Verified 读取和单实例 smoke；
- repository checkout；
- BM25/Pyserini/Lucene 跑通；
- BM25 Top-20；
- `retrieval.v1`；
- CodeRankEmbed 单实例接入；
- query instruction 修复；
- standalone/module parity；
- Retriever factory；
- pipeline 支持 BM25/CodeRankEmbed；
- 5 个 pilot instance 冻结；
- safe/evaluation-only 数据分离；
- 5 个独立 repository；
- 5 个 candidate corpus；
- provenance hash；
- 共 2577 个候选文档。

### 正式 BM25 主线

- BM25 正式配置冻结；
- 5 个 retrieval artifact 冻结；
- retrieval/corpus SHA 已记录。

### Shared Context

- policy 已冻结；
- whole-file greedy 策略已确定；
- 4096/3072/1024 预算已确定；
- 双 tokenizer 共同约束原则已确定。

### Snapshot

- 5 个 shallow bare Git snapshot；
- snapshot registry 5/5 success；
- base commit/tree/path 已记录；
- 可离线 clone。

### Parser / Validator / Evaluator

- Parser 失败 smoke；
- Validator 失败 smoke；
- 人工合法 patch success smoke；
- SWE-bench commit 冻结；
- evaluator CLI 可启动；
- Modal CLI 已安装；
- evaluator adapter 已定位；
- gold canary preflight 已完成。

## 待完成

### P0-2B Shared Context 最终物化

```text
冻结正式 CoT tokenizer
获得 HRM-Code tokenizer
实现双 tokenizer 联合装箱
生成 shared_context.txt/json
验证 context SHA
```

### P0-4 Gold Canary

```text
下载并冻结 SWE-bench Verified 本地 snapshot
物化 5 个 gold patch
本地 apply gate
Modal gold canary
5/5 resolved
```

当前阻塞点：

```text
Hugging Face 离线模式无法从当前 cache 完整恢复 dataset
```

解决：

```text
联网一次下载 Parquet/Arrow snapshot
→ 后续离线读取
```

### P0-5 CoT Baseline

```text
确定正式模型
冻结 model/tokenizer revision
冻结 prompt 和 generation config
完成 5 实例 smoke
```

### P0-6 HRM-Code Runner

```text
获得 checkpoint/tokenizer
实现 HRMCodeRunner
输出 model_run.v1
完成加载和生成 smoke
```

### P0-7 Unified Diff Protocol

```text
冻结 fence、截断、空 patch、多 patch 和失败分类规则
```

### P0-8 End-to-End Pilot

```text
5～10 实例
BM25
shared context
CoT
HRM
parser
validator
evaluator
resume
summary
```

### P1 正式实验

```text
冻结正式 instance manifest
批量生成 context
批量运行 CoT 与 HRM
批量 evaluator
统计 resolved rate 和效率
失败分析
```

### P2 非阻塞可选项

```text
2577 个 CodeRankEmbed embeddings
BM25 vs CodeRankEmbed
Jina/hybrid
chunk retrieval
reranker
H2 irrelevant context
H3 HRM adaptation
```

# 六、推荐下一步

```text
1. 下载并冻结 SWE-bench Verified 本地 dataset snapshot
2. 物化 5 个 gold patch
3. 本地 gold apply
4. Modal gold canary
5. 获取 HRM tokenizer 和正式 CoT tokenizer
6. 生成 5 个 frozen shared context
7. 冻结正式 CoT baseline
8. 接入 HRMCodeRunner
9. 冻结 unified diff protocol
10. 运行 5～10 实例 pilot
11. 开始正式实验
```

# 七、正式实验启动 Gate

以下全部满足后才能正式批量运行：

```text
BM25 config frozen
retrieval artifact frozen
shared context frozen
context SHA identical
two-tokenizer budget valid
snapshot available
gold patch materialized
local gold apply passed
Modal gold canary passed
CoT revision frozen
HRM checkpoint frozen
prompt/config frozen
diff protocol frozen
parser/validator passed
batch resume passed
5～10 instance pilot passed
```

# 八、复现交付清单

同学应交付：

```text
环境版本快照
instance manifest
snapshot registry
BM25 config/artifacts
shared context policy/artifacts
CoT config
HRM config
raw generations
parse results
validation results
gold canary results
SWE-bench results
batch summary
failure analysis
关键文件 SHA256
```

满足后，pipeline 才具备：

```text
可复现
可审计
可比较
可恢复
可扩展
```
