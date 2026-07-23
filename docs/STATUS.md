# 项目状态

> 本页根据 2026-07-23 提供的复现说明整理；交付前必须用实际文件和运行结果复核。

## 已完成（待现场核验）

### Retrieval

- SWE-bench Verified pilot manifest；
- 5 个独立 repository checkout；
- BM25 / Pyserini / Lucene；
- `retrieval.v1`；
- 5 个 BM25 candidate corpus，共 2577 个候选文档；
- CodeRankEmbed 单实例接入与 parity；
- Retriever factory；
- BM25 正式配置与 retrieval artifact 冻结。

### Shared Context

- Shared Context policy 已冻结；
- whole-file greedy packing 已确定；
- 4096 / 3072 / 1024 预算已确定；
- 双 tokenizer 联合约束原则已确定。

### Repository Snapshot

- 5 个 shallow bare Git snapshot；
- Snapshot Registry 5/5 success；
- base commit、base tree 和 snapshot path 已记录。

### Patch / Evaluator

- PatchParser 失败路径验证；
- Git Validator 失败路径验证；
- 人工合法 patch success smoke；
- SWE-bench commit 冻结；
- Evaluator CLI 可启动；
- Modal CLI 已安装；
- Evaluator adapter 已定位。

## 待完成

### P0-2B Shared Context

- 冻结正式 CoT tokenizer；
- 获取 HRM-Code tokenizer；
- 双 tokenizer 联合装箱；
- 生成 `shared_context.txt/json`；
- 验证 context SHA256。

### P0-4 Gold Canary

- 下载并冻结 SWE-bench Verified 本地数据快照；
- 物化 5 个官方 gold patch；
- 本地 `git apply` gate；
- Modal gold canary；
- 达到 5/5 resolved。

### P0-5 CoT Baseline

- 确定正式模型；
- 冻结 model/tokenizer revision；
- 冻结 prompt 和 generation config。

### P0-6 HRM-Code Runner

- 获取 checkpoint、tokenizer 和推理入口；
- 接入统一 Runner；
- 输出 `model_run.v1`。

### P0-7 Diff Protocol

- 冻结 Markdown fence、截断、空 patch 和多 patch 规则；
- 冻结 failure taxonomy。

### P0-8 End-to-End Pilot

- 运行 5～10 个实例；
- 串通 HRM vs CoT、parser、validator、evaluator、resume 与 summary。

## 正式实验启动 Gate

- [ ] BM25 config frozen
- [ ] retrieval artifact frozen
- [ ] shared context frozen
- [ ] context SHA identical
- [ ] two-tokenizer budget valid
- [ ] snapshot available
- [ ] gold patch materialized
- [ ] local gold apply passed
- [ ] Modal gold canary passed
- [ ] CoT revision frozen
- [ ] HRM checkpoint frozen
- [ ] prompt/config frozen
- [ ] diff protocol frozen
- [ ] parser/validator passed
- [ ] batch resume passed
- [ ] 5～10 instance pilot passed

## 暂停的非阻塞任务

- 2577 个 CodeRankEmbed embeddings；
- BM25 vs CodeRankEmbed；
- Hybrid / Jina / chunk retrieval；
- Reranker。

<!-- BEGIN PUBLIC HANDOFF STATUS -->
## 公开交接状态（2026-07-23）

当前 readiness audit：

- safe manifest：5/5；
- snapshot registry：5/5；
- repository snapshots：5/5；
- frozen BM25 retrieval：5/5；
- `TRANSFER_READY=true`；
- `FORMAL_READY=false`。

正式实验仍缺少固定 revision 的 SWE-bench Verified 数据快照、HRM checkpoint、最终 shared context 和可用 GPU。详细步骤见 `docs/HANDOFF.md`。
<!-- END PUBLIC HANDOFF STATUS -->
