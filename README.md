# Ling-Compress: 基于 `Ling-3.0-tiny` 的 Agent 超长上下文无损纯指针压缩 Sidecar

[![Model](https://img.shields.io/badge/Base%20Model-inclusionAI%2FLing--3.0--tiny-blue)](https://huggingface.co/inclusionAI/Ling-3.0-tiny)
[![Tests](https://img.shields.io/badge/pytest-32%20passed-brightgreen)](tests/test_regressions.py)
[![License](https://img.shields.io/badge/License-MIT-green)](#)

**Ling-Compress** 基于 **`inclusionAI/Ling-3.0-tiny`**（7.9B 总参 / 1.3B 激活 / 3:1 KDA 线性注意力 + MLA + 128 专家 MoE），采用 **Stage-1 BF16 Pure-Pointer LoRA SFT + Stage-2 Recall-RLVR GRPO** 两阶段后训练，构建面向生产 Agent 工具层的**无损纯指针上下文压缩中间件**。

它在保持原文 **100% 字节无损（Verbatim Byte-Exact）** 的前提下，将 Agent 工具调用返回的 4K–16K 冗余文本（代码调用链/报错堆栈 `code_log`、多跳 JSON API 返回 `json_api`、长网页/RAG 文档 `web_doc`）平均压缩 **85%–97%（约 7×–34×）**，并原生支持 **三态证据完整性识别**（`high` 证据完整 / `partial` 证据断链显式标缺 / `none` 全噪声拒答），从源头抑制下游主模型编造缺失字段。

---

## 核心评测结果

在 **4 个严格零泄露的独立基准集**（未见 Schema 电商/IAM JSON 与 Go gRPC / TypeScript SQL 代码 `Unseen OOD`、公开基准 `RULER v2 4K/8K`、`LongBench 16K`）上，我们在**旗舰推理模型（`glm-5.4`）与轻量模型（`glm-4.5-flash`）**上完成了五臂端到端实测（`Raw 原文` vs `BM25` vs `Ling-3.0-tiny 基座` vs `Stage-1 SFT` vs `SFT + GRPO (Ling-Compress)`，合计 1,310 次真实 API 调用，0 报错）：

### 1. 下游旗舰模型 `glm-5.4`（`reasoning_effort=low`）端到端对比（131 条）

131 条合计真实 API Prompt Tokens：`raw 802,548` → `bm25 143,320 (-82.1%)` → `base 171,933 (-78.6%)` → **`Ling-Compress (SFT + GRPO) 74,797 (-90.68% / 10.73×)`**，`Fallback = 0.00%`。

| 评测套件 | 核心指标 | `raw` 原文 | `bm25` | `base` 基座 | `Stage-1 SFT` | **`SFT + GRPO`** | 配对 Bootstrap 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Unseen OOD (36)** | **端到端准确率 / 幻觉率 ↓** | 100.0% / 0.0% | 66.7% / 4.2% | 72.2% / 0.0% | **100.0% / 0.0%** | **100.0% / 0.0%** | `Ours−raw: +0.0% [+0.0%, +0.0%]`（无损通过） |
| ↳ `json_api` (18) | 准确率% | 100.0% | 33.33% | 55.56% | **100.0%** | **100.0%** | `Ours−bm25: +33.3% [+19.4%, +50.0%]` |
| ↳ 成本与延迟 | 省 API Token% / P95 | 0.0% / 7047ms | 76.9% / 3649ms | 69.8% / 5574ms | 85.4% / 2962ms | **85.37% / 4116ms** | P95 延迟降低 **42%** |
| **LongBench 16K (55)** | **官方 `qa_f1`%** | **70.59%** | 51.48% | 31.40% | 34.02% | **51.55%** | **`GRPO−SFT: +17.53% [+7.79%, +27.71%]`** |
| ↳ `2wikimqa` (20) | `qa_f1`% | 79.17% | 45.95% | 31.83% | 14.33% | **52.67%** | **`GRPO−SFT: +38.33% [+18.17%, +59.17%]`** |
| ↳ `hotpotqa` (20) | `qa_f1`% | 74.06% | 61.13% | 46.11% | 55.46% | **65.85%** | **`GRPO−SFT: +10.38% [+1.61%, +22.31%]`** |
| ↳ `musique` (15) | `qa_f1`% | 54.55% | 46.00% | 11.21% | 31.69%\* | **31.00%** | `Ours−base: +19.79%` |
| ↳ 成本与延迟 | 省 API Token% / P95 | 0.0% / 3381ms | 81.5% / 4761ms | 73.8% / 2819ms | 89.6% / 2961ms | **89.79% / 2949ms** | Token 仅为 BM25 的 **55%** |
| **RULER v2 (40)** | **官方 `ruler_match`%** | **98.75%** | 65.62% | 75.00% | 81.88% | **81.25%** | `Ours−bm25: +15.6% [+9.4%, +22.5%]` |
| ↳ `niah@4k,8k` / `vt@4k,8k` | 分切片匹配分% | 100,100 / 95,100 | 100,100 / 27.5,35 | 100,100 / 50,50 | 100,100 / 62.5,65 | **100,100 / 62.5,62.5** | 省 Token **97.08%（34.2×）** |

*\*注：`Stage-1 SFT` 在 LongBench `musique` 上含 1 次 12.6K token 的压缩失败 Fallback，`SFT + GRPO` 全程 **0.00% Fallback**。*

### 2. 轻量下游模型 `glm-4.5-flash`（非思考模式）的去噪增益

在更易受长文干扰的轻量模型 `glm-4.5-flash` 上，**Unseen OOD (36 条)** 直接输入原文会出现 **25.0% 缺失证据幻觉（准确率 83.33%）**；接入 `Ling-Compress` 压缩后，**端到端准确率提升至 100.0%（`+16.67% [+5.56%, +30.56%]`），幻觉降至 `0.0%`**，同时节省 **85.43%** API Prompt Token。

### 3. 训练过程曲线与端到端可视化

| 阶段 / 视图 | 可视化图表 |
| :--- | :--- |
| **Stage 1: BF16 Eager LoRA SFT** | ![Stage 1 SFT Curves](assets/sft_training_curve.svg) |
| **Stage 2: Recall-RLVR GRPO** | ![Stage 2 GRPO Curves](assets/grpo_training_curve.svg) |
| **Flagship `glm-5.4` 五臂端到端对比** | ![5-Arm glm-5.4 Benchmark](assets/e2e_5arm_glm54_comparison.svg) |

> 以上图表由 [eval/plot_training_curves.py](eval/plot_training_curves.py) 直接读取训练与评测日志生成。

### 4. 适用场景与局限性

- **推荐场景**：结构化工具返回（JSON API / K8s / CI / 账单 / IAM）、代码报错堆栈与调用链排障、RAG 噪声过滤与三态证据完整性校验（在 Unseen OOD 上实现 85%+ Token 节省且零精度损失 / 轻量模型显著去噪增效）。
- **已知局限**：在无语义线索的 4 跳纯符号变量追踪（RULER `vt@4k/8k`，`62.5%` vs 原文 `95%–100%`）以及 4 跳开放域维基推理（`musique`，`31.0%` vs 原文 `54.55%`）上，10×–34× 高压缩比下仍与完整原文存在召回差距。

---

## 架构设计与关键工程实践

1. **Pure-Pointer 契约（0% 字节篡改）**：确定性三模态分块器分配 `[B001]..[Bnnn]`，模型关闭思考（`enable_thinking=False`）仅输出 ~45 token 严格 JSON（`modality`, `kept_blocks`, `relevance`, `key_facts`, `missing_info`），中间件严格按原始字节偏移无损拼回（异常/越界输出自动 Fail-Open 回退原文）。
2. **修复 `Ling-3.0-tiny` 上游 `sdpa` 因果掩码静默泄露**：
   - `modeling_bailing_moe_v3.py` 在 `attn_implementation="sdpa"` 且无 padding 时返回 `attention_mask=None`，但 `BailingMoeV3MLAttention.forward` 硬编码走 `eager_attention_forward`，导致静默退化为双向全注意力（训练期泄露后续标签，`eval_loss` 虚低至 `4e-5` 但推理崩坏）。
   - `train/common.py` 默认强制拦截 `"sdpa"`、统一使用 **`attn_implementation="eager"`**，并在每次训练与评测前运行 fail-fast 的 `check_causal_mask_integrity()` 门禁校验。
3. **`LingHybridCache` 适配 `transformers 5.x` + 4K 无损分块 Prefill**：
   - 针对 3:1 KDA 线性层返回固定形状 `[B, H, D, D]` 状态导致默认 `DynamicCache.get_seq_length(0)` 误报 `head_dim` 的问题，实现 `LingHybridCache` 将长度查询委托给 MLA softmax 层，并在 GRPO 中实现 **单次长文 Prefill + Cache 4 路并行解码 + 无损去重**（单卡 A100-40GB 稳态 ~36 GB、~38s/步）；16K 推理支持 4K 分块 Prefill（与单次 Prefill 输出完全一致）。
4. **BF16 LoRA 替代 4-bit NF4 QLoRA**：L4 A/B 实测表明 `bitsandbytes` 4-bit NF4 会破坏 128 专家 MoE 精度（`Fallback = 88.9%`），而原生 **BF16 `eager` LoRA（`r=16`，冻结 MoE Router + `lm_head` 输出切片算 loss）** 速度提升 2.1× 且精度无损。

---

## 仓库结构

```text
.
├── src/ling_compress/        # 核心包：三模态字节无损分块器、Schema 契约、Recall-RLVR 奖励、Sidecar 中间件
├── data_pipeline/            # 多 Schema 生产造数、零泄露分组切分、Recall-RLVR GRPO 数据构建
├── train/                    # 单卡 A100 BF16 LoRA SFT & 纯 PyTorch 双 Adapter GRPO、因果掩码门禁、LingHybridCache
├── eval/                     # 内在三态评测、Unseen OOD 基准、RULER/LongBench 拉取、E2E 离线回放与绘图脚本
├── assets/                   # 自动生成的训练曲线与端到端评测矢量图
├── cookbook_pr/              # 面向 inclusionAI/ling-cookbook 的复现 Notebook 与 PR 说明
└── tests/                    # 32 项零 GPU 回归测试（分块偏移、契约、防泄露、因果门禁、GRPO 奖励、E2E 评分）
```

---

## 快速开始与复现指南

### 1. 本地安装与回归测试（零 GPU）

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
ruff check src data_pipeline eval train tests
pytest -v   # 32 passed
```

### 2. 构建多 Schema 生产数据集与 5 套零泄露评测基准

```bash
# 生成 3,200 条三态生产样本（4 类 JSON API + 3 类代码/日志 + HotpotQA + 3/4 跳链）及零泄露划分
python train/run_a100_closed_loop.py --mode build-data
```

### 3. 单卡 A100 两阶段后训练（Stage-1 BF16 SFT → Stage-2 Recall-RLVR GRPO）

```bash
# Stage 1: 原生 BF16 eager LoRA SFT（自动校验 is_causal / cache_parity / reload_parity）
python train/run_a100_closed_loop.py \
  --mode run-loop \
  --batch-size 2 --grad-accum 2 --max-seq-length 8192 --epochs 1

# 构建零泄露 GRPO 长文强化学习提示集（2WikiMQA + MuSiQue + 长 HotpotQA + 3/4 跳链 + OOD 锚点）
python data_pipeline/build_grpo_dataset.py \
  --sft-train-file data/processed/splits_v5/train_5090.jsonl \
  --exclude-jsonl data/benchmarks/longbench_qa.jsonl data/benchmarks/longbench_qa_16k.jsonl \
                  data/benchmarks/ruler_v2_4k8k.jsonl data/benchmarks/unseen_tool_ood.jsonl \
                  data/processed/splits_v5/test.jsonl \
  --max-approx-tokens 8800 \
  --output data/processed/grpo_prompts.jsonl

# Stage 2: 单卡 A100 纯 PyTorch 双 Adapter (default + frozen ref) Recall-RLVR GRPO
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train/grpo_a100_closed_loop.py \
  --sft-adapter outputs/runs/<sft_run_id>/adapter \
  --reuse-base-eval outputs/runs/<sft_run_id>/eval_base.json \
  --grpo-train-file data/processed/grpo_prompts.jsonl \
  --longbench-file data/benchmarks/longbench_qa_16k.jsonl \
  --num-generations 4 --grad-accum 2 --max-steps 65 \
  --lr 1.5e-5 --kl-beta 0.04 --reward-profile recall_rlvr
```

### 4. 零 GPU 下游大模型端到端离线回放评测与曲线绘制

在本地 `.env`（已 `.gitignore`）中配置任意 OpenAI 兼容下游模型（如 `GLM_BASE_URL`、`GLM_API_KEY`、`GLM_MODEL=glm-5.4`），即可零 GPU 复现完整五臂对比与配对 95% 置信区间：

```bash
python eval/run_e2e_replay_suite.py \
  --run-dir outputs/runs/<grpo_run_id> \
  --suites unseen_ood,ruler_4k8k,longbench \
  --arms raw,bm25,base,sft \
  --downstream-model glm-5.4 \
  --reasoning-effort low --max-tokens 1536 --max-workers 4

# 重新生成训练与评测矢量图
python eval/plot_training_curves.py
```

### 5. 作为 Agent 中间件集成

```python
from ling_compress import ContextCompressor

compressor = ContextCompressor(
    base_url="http://127.0.0.1:8080/v1",
    model="ling-compress",
    mode="pure_pointer",
)
result = compressor.compress(
    query="Locate the root cause of the gRPC timeout and check whether retry policy is defined.",
    raw_text=tool_response_text,
    modality="code_log",
)
# result.compressed_text 保证 100% 原始字节无损；异常/越界自动 fail-open 回退原文
```
