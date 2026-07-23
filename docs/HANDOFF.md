# HRM-RAG 协作交接

本仓库保存代码、轻量配置、审计记录和可复现实验说明。模型权重、仓库快照、检索索引、数据集快照及其他大文件不进入 Git 历史。

## 固定版本

- 仓库：`https://github.com/xcli-psy/hrm-rag-swebench`
- 基线提交：`49bf983f77cf8acffd23d12d3268f035389d6fb8`
- 部分 Artifact Release：`artifacts-49bf983-partial-20260723`
- 压缩包：`hrm-rag-artifacts-49bf983-partial-20260723.tar.gz`
- 压缩包 SHA256：`42e4dc427b9ea16dfe6aed4001efa1b8843195d022a2f606962b02646a70c870`
- SWE-bench 提交：`f7bbbb2ccdf479001d6467c9e34af59e44a840f9`

## 新实例快速恢复

```bash
git clone https://github.com/xcli-psy/hrm-rag-swebench.git
cd hrm-rag-swebench
bash scripts/restore_public_release.sh
python scripts/audit_pilot_readiness.py --project-root .
```

恢复脚本会下载公开 Release、校验 SHA256 并解压到项目根目录。Release 是部分交付，恢复成功不代表正式实验已经就绪。

## 已交付

- 5 个 retrieval-safe pilot instance；
- 5 个冻结 repository snapshot；
- 5 个冻结 BM25 retrieval artifact；
- CodeRankEmbed pilot artifact；
- snapshot registry、环境快照和已有 smoke/gold evaluator 记录；
- parser、validator、retriever 与 evaluator adapter 代码。

## 当前阻塞项

- `data/external/swebench_verified_hf_snapshot/` 当前为空；
- `models/hrm-code/` 当前缺失；
- HRM-Code checkpoint、配置、tokenizer 和加载约定尚未交付；
- 正式 CoT baseline 模型及 tokenizer revision 尚未冻结；
- 双 tokenizer 约束下的 5 个 shared context 尚未最终物化；
- 5/5 pilot gold apply 与 Modal gold canary 尚未形成完整通过记录；
- 5--10 实例端到端 pilot 和正式实验 manifest 尚未完成。

## 接手后的执行顺序

1. 恢复 Release 并运行 readiness audit。
2. 在自己的环境中安装依赖，并固定 Python、PyTorch、CUDA、Java、Modal 与 SWE-bench 版本。
3. 联网一次下载并冻结 SWE-bench Verified 数据集 revision。
4. 物化 5 个 pilot gold patch，执行本地 apply gate 和 5/5 Modal gold canary。
5. 获得 HRM-Code checkpoint/tokenizer；选择并冻结 CoT baseline。
6. 使用两套 tokenizer 联合预算，生成双方完全共享的 context。
7. 运行模型、patch parser、validator、evaluator、resume 与汇总流程。
8. Pilot gate 全部通过后再冻结正式实验实例清单。

## 不得提交到公开仓库

- API Token、登录文件、SSH 私钥和 `.env`；
- `rag-env/`、`hf-cache/`、模型权重和 checkpoint；
- 完整数据集、repository snapshot、Lucene/BM25 索引；
- evaluator 临时仓库、进程文件和大体积日志。

每次提交前使用精确路径执行 `git add`，不要直接运行 `git add .`。
