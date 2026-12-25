# AI 使用策略报告（AI Usage Policy）

在本项目（`Ling-Compress`）的设计、数据构造、训练调试与评测体系建设全过程中，作者使用 AI 编程助手（Antigravity / Gemini）作为工程协作伙伴，覆盖了架构可行性评审、程序化造数脚本编写、PyTorch 训练与评测脚手架实现、单元测试编写以及双语文档整理等环节。具体而言，在方案设计阶段，作者与 AI 反复推演了 `Ling-3.0-tiny` 的 3:1 KDA 线性注意力 + MLA 混合结构与 128 专家 MoE 特性，最终确定以“无损纯指针 JSON 选择 + 原文按字节偏移无损回填 + 三态证据完整性识别”替代传统的摘要改写方案，避免代码缩进与关键数值被改写。

在真实云端实验过程中，AI 给出的初步方案也多次暴露出实践局限——例如早期参考通用脚本使用 `attn_implementation="sdpa"` 触发了 `modeling_bailing_moe_v3.py` 的无 padding 双向注意力静默泄露、直接调用 HF `generate()` 与 `DynamicCache` 在 KDA 混合架构上发生长度误报与卡死、以及 4-bit NF4 QLoRA 在 128 专家 MoE 上导致严重退化。所有核心结论均未依赖 AI 臆测，而是由作者通过显式因果掩码单测门禁（`check_causal_mask_integrity`）、Cached/Uncached 输出一致性校验（`cache_parity` / `reload_parity`）、32 项纯 Python 确定性回归测试以及在零泄露公开基准（Unseen OOD、RULER v2、LongBench 16K）上的双下游模型实测数据逐一核验落盘，确保仓库中的代码、配置与评测数字均来自真实运行产出。
