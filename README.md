# HRM-RAG for SWE-bench

本项目构建一个可复现、可审计的 SWE-bench 代码修复 Pipeline，用于在相同 Retriever、相同 Shared Context 和相同推理预算下比较：

- HRM-Code；
- CoT code-model baseline。

## 主流程

```text
SWE-bench Verified instance
→ repository snapshot / base commit
→ frozen BM25 retrieval
→ frozen shared context
→ HRM / CoT generation
→ unified diff parser
→ Git apply validator
→ SWE-bench evaluator
→ resolved / unresolved
```

## 当前实验约束

```text
Benchmark: SWE-bench Verified
Retriever: file-level BM25
Query: problem_statement
Document encoding: file_name_and_contents
Top-K: 20
Include tests: false
Model sequence limit: 4096
Input budget: 3072
Output budget: 1024
```

HRM 与 CoT 必须读取完全相同的 repository base、retrieval artifact、selected paths 和 shared context，并记录一致的 context SHA256。

## 文档

- `docs/PIPELINE.md`：完整 Pipeline 复现说明；
- `docs/STATUS.md`：当前进度、阻塞点与正式实验 Gate；
- `docs/ARTIFACTS.md`：大文件迁移、恢复与校验方式。

## 交付检查

```bash
python scripts/build_delivery_manifest.py --project-root .
python scripts/capture_environment.py --project-root .
python scripts/verify_delivery.py --project-root .
```

## 数据安全

检索阶段只能读取 retrieval-safe manifest。官方 gold patch、test patch、gold paths 和测试列表只能在 evaluator 阶段读取。

GitHub 仅保存代码、配置、文档和轻量元数据；模型、缓存、完整仓库副本、索引及其他大文件单独迁移。

<!-- BEGIN PUBLIC HANDOFF -->
## 公开交接

项目公开交接说明见 [`docs/HANDOFF.md`](docs/HANDOFF.md)。

当前部分 Artifact：

- Release：`artifacts-49bf983-partial-20260723`
- 基线提交：`49bf983f77cf8acffd23d12d3268f035389d6fb8`
- SHA256：`42e4dc427b9ea16dfe6aed4001efa1b8843195d022a2f606962b02646a70c870`

恢复后运行 `python scripts/audit_pilot_readiness.py --project-root .`。

`TRANSFER_READY=true` 表示现有 5 实例 pilot 材料交付完整，不代表正式模型实验已经就绪。
<!-- END PUBLIC HANDOFF -->
