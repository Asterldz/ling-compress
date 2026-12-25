# docs: add Ling-3.0-tiny BF16 LoRA SFT + Recall-RLVR GRPO recipe for lossless Agent context compression

Refs #11

## 摘要 / Summary
本 PR 为 `inclusionAI/ling-cookbook` 新增 **`agent-context-compressor`（Ling-Compress）** 双语微调与评测 Recipe，将 **`inclusionAI/Ling-3.0-tiny`**（7.9B 总参 / 1.3B 激活，3:1 KDA 线性注意力 + MLA + 128 专家 MoE）在关闭思考模式（`enable_thinking=False`）下，通过 **Stage-1 原生 BF16 `eager` LoRA SFT + Stage-2 单卡双 Adapter Recall-RLVR GRPO** 两阶段后训练，特化为面向生产 Agent 工具层的**无损纯指针上下文压缩组件**（覆盖 `code_log`、`json_api`、`web_doc` 及 `high` / `partial` / `none` 三态证据完整性识别）。

## 交付清单（严格对齐 Issue #11 验收标准与 Jupytext 规范）
- **双语 MyST 源码与编译产物**：
  - `src/guide/finetuning/ling-3.0-tiny/agent-context-compressor/{agent-context-compressor-zh.md, agent-context-compressor.md}`
  - `guide/finetuning/ling-3.0-tiny/agent-context-compressor/{agent-context-compressor-zh.ipynb, agent-context-compressor.ipynb}`（已通过 `python3 scripts/compile_notebooks.py --check` 严格校验）
- **训练配置与完整代码**：`train/{sft_config.yaml, grpo_config.yaml, common.py, run_a100_closed_loop.py, grpo_a100_closed_loop.py}`、`requirements.txt`
- **独立推理样例**：`infer.py`（支持 `--dry-run` 零 GPU 校验、`--openai-url` 接本地服务、`--adapter ./adapter --compare-base` 对照基座与微调版）
- **零泄露造数、评测脚本与结果 JSON**：`data_pipeline/`、`eval/`、`results/`、`resources/assets/agent-context-compressor/*.png`
- **公开托管资产**：
  - 独立仓库：[https://github.com/Asterldz/ling-compress](https://github.com/Asterldz/ling-compress)
  - LoRA Adapter（41.4 MB）与零泄露评测基准包（5.6 MB）：[GitHub Release v1.0.0](https://github.com/Asterldz/ling-compress/releases/tag/v1.0.0)
- **索引更新**：`README.md` 与 `README-zh.md`

## 核心评测对比（131 条零泄露基准，下游旗舰 `glm-5.4`，0 API 报错）
总真实 API Prompt Token 由 `802,548` 降至 **`74,797`（-90.68% / 10.73×，0.0% Fallback）**：

| 套件 | 指标 | `raw` 原文 | `bm25` | `base` 基座 | `Stage-1 SFT` | **`SFT + GRPO`** | 配对 Bootstrap 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Unseen Tool OOD (36)** | 准确率 / 幻觉率 ↓ | 100.0% / 0.0% | 66.7% / 4.2% | 72.2% / 0.0% | **100.0% / 0.0%** | **100.0% / 0.0%** | `Ours−raw: +0.0% [+0.0%, +0.0%]`（省 85.4%，P95 -42%） |
| **LongBench 16K (55)** | 官方 `qa_f1`% | 70.59% | 51.48% | 31.40% | 34.02% | **51.55%** | **`GRPO−SFT: +17.53% [+7.79%, +27.71%]`**（省 89.8%） |
| ↳ `2wikimqa` / `hotpotqa` | 官方 `qa_f1`% | 79.2 / 74.1 | 46.0 / 61.1 | 31.8 / 46.1 | 14.3 / 55.5 | **52.7 / 65.9** | 均显著反超 BM25 |
| **RULER v2 (40)** | 官方 `ruler_match`% | 98.75% | 65.62% | 75.00% | 81.88% | **81.25%** | `Ours−bm25: +15.6% [+9.4%, +22.5%]`（省 97.1% / 34.2×） |

> 在轻量非思考模型 `glm-4.5-flash` 的 Unseen OOD (36) 上，压缩去噪将准确率从原文 `83.33%`（25.0% 幻觉）提升至 **`100.0%`（0.0% 幻觉，`+16.67% [+5.56%, +30.56%]`）**。

## 关键工程发现（面向 `Ling-3.0-tiny` 社区微调避坑）
1. **修复 `attn_implementation="sdpa"` 无 padding 静默因果掩码泄露**：在 `train/common.py` 中强制使用 `eager` 并加入 fail-fast 的 `check_causal_mask_integrity()` 门禁。
2. **`transformers 5.x` 混合缓存适配（`LingHybridCache`）**：解决 KDA 固定形状状态导致 `DynamicCache.get_seq_length(0)` 误报 `head_dim` 的问题，并支持 GRPO 单次长文 Prefill + 4 路并行解码及 16K 推理 4K 分块无损 Prefill。
3. **BF16 LoRA 替代 4-bit NF4**：规避 128 专家 MoE 4-bit 量化退化，冻结全部路由与路由专家，单卡 A100-40GB 即可跑通 9K 长文双 Adapter GRPO。

## AI 使用策略报告
本项目在方案架构推演、程序化造数脚本、PyTorch 训练/评测脚手架编写及双语文档整理中使用了 AI 编程助手（Antigravity / Gemini）辅助开发。在云端实测过程中，AI 早期给出的通用配置暴露了 `sdpa` 因果掩码泄露、HF 默认 `generate()` 与 KDA 混合缓存不兼容、以及 4-bit NF4 在 128 专家 MoE 上严重退化等问题；所有工程修正与汇报指标均通过显式因果门禁、缓存/重载一致性校验、32 项纯 Python 回归测试及真实零泄露外部基准实验逐一核验，详见仓库 [AI_USAGE_POLICY.md](https://github.com/Asterldz/ling-compress/blob/main/AI_USAGE_POLICY.md) 及 Notebook 第 8 节。

## Checklist
- [x] 已在云燕平台认领并在 Issue #11 评论区登记
- [x] 严格按 Jupytext 规范维护 `src/` 源码，通过 `python3 scripts/compile_notebooks.py --check`
- [x] 已提供训练配置、独立推理样例 `infer.py`、评测代码、结果 JSON 及公开资产链接
- [x] 已包含 AI 使用策略报告，全库无密钥、私有端点或大体积二进制文件
