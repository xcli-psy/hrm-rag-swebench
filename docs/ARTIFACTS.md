# 大文件与 Artifact 交付说明

GitHub 仓库只保存代码、配置、文档和轻量元数据。大文件单独迁移，并通过 manifest 校验。

| Artifact | 项目内路径 | 用途 | 当前状态 |
|---|---|---|---|
| HRM-Code checkpoint | `models/hrm-code/` | HRM 正式推理 | 当前缺失，待迁移 |
| Repository snapshots | `artifacts/repository_snapshots/` | 离线 evaluator repository | 已存在，待 SHA256 |
| BM25 artifacts | `artifacts/bm25_pilot/` | 候选语料和索引 | 已存在，待 SHA256 |
| Frozen retrieval | `runs/bm25_pilot_freeze/retrieval/` | 正式共享 retrieval | 已存在，待 SHA256 |
| Dataset snapshot | `data/external/swebench_verified_hf_snapshot/` | 离线 gold patch | 空目录，待物化 |
| CodeRankEmbed artifacts | `artifacts/coderankembed_pilot/` | 可选 Retriever 实验 | 已存在，可选迁移 |

## 迁移方式

推荐优先级：

1. AutoDL 跨实例拷贝数据；
2. 关机后克隆 AutoDL 实例并勾选数据盘；
3. 压缩包 + SHA256；
4. 对象存储或网盘。

不同 AutoDL 账号之间，系统盘可通过分享镜像迁移，数据盘应单独传输。无论是否克隆实例，代码都应以私有 GitHub 仓库为协作主线。

## 生成清单

在 `delivery/large_artifacts.paths` 中填写所有实际路径，然后运行：

```bash
python scripts/build_delivery_manifest.py --project-root .
```

生成：

- `delivery/artifact_manifest.json`；
- `delivery/artifact_manifest.sha256`。

## 恢复与校验

同学把大文件恢复到清单里的相对路径后运行：

```bash
python scripts/verify_delivery.py --project-root .
```

必须核对：

- 文件存在；
- 文件数量和总大小一致；
- SHA256 一致；
- checkpoint 可加载（由模型 smoke test 验证）；
- repository snapshot 可 clone / checkout；
- BM25 retrieval hash 与冻结记录一致。

`artifact_manifest.json` 使用相对路径，因此可在不同实例根目录中复核。

<!-- BEGIN PUBLIC PARTIAL RELEASE -->
## 公开部分 Artifact Release

- Release：`artifacts-49bf983-partial-20260723`
- 文件：`hrm-rag-artifacts-49bf983-partial-20260723.tar.gz`
- 大小：约 118 MiB
- SHA256：`42e4dc427b9ea16dfe6aed4001efa1b8843195d022a2f606962b02646a70c870`
- 地址：`https://github.com/xcli-psy/hrm-rag-swebench/releases/tag/artifacts-49bf983-partial-20260723`

这是部分交付：包含 5 个 repository snapshot、BM25/CodeRankEmbed pilot artifact 和冻结 retrieval；不包含 HRM checkpoint，SWE-bench Verified 本地数据快照当前为空。
<!-- END PUBLIC PARTIAL RELEASE -->
