"""Build 70%-backbone verifiable training & evaluation data across code_log, web_doc, and json_api.

Key design guarantees:
1. Ground-truth block IDs are computed *after* running the exact production `chunk_document()`,
   guaranteeing zero train/serve boundary drift.
2. Evidence placement is uniformly balanced across head / middle / tail / multi-hop scattered positions
   to prevent position bias in KDA+MLA linear-attention models.
3. ~15% of samples are all-noise negatives requiring `relevance="none"` and `kept_blocks=[]`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from ling_compress.chunkers import Block, Modality, chunk_document, estimate_tokens
from ling_compress.prompts import build_messages
from ling_compress.schema import CompressorOutput

# ---------------------------------------------------------------------------
# Procedural multi-hop templates (offline-runnable, high structural diversity)
# ---------------------------------------------------------------------------

_CODE_BUG_SCENARIOS = [
    {
        "query": "定位 test_token_refresh 失败的根本原因，并找出涉及时区判断的函数与具体报错堆栈。",
        "gold_answer": "verify_expiry 在 auth/jwt_utils.py 中使用了 datetime.now() 本地时间而非 timezone.utc 导致 TokenExpiredError",
        "gold_snippets": [
            (
                "=== FILE: src/auth/jwt_utils.py ===\n"
                "from datetime import datetime, timezone\n\n"
                "def verify_expiry(payload: dict) -> bool:\n"
                "    exp_ts = int(payload['exp'])\n"
                "    # BUG: compares UTC timestamp against naive local time\n"
                "    now_ts = int(datetime.now().timestamp()) + 28800\n"
                "    if now_ts >= exp_ts:\n"
                "        raise TokenExpiredError(f'token expired at {exp_ts}, now={now_ts}')\n"
                "    return True\n"
            ),
            (
                "=== FILE: pytest_output.log ===\n"
                "_____________________ test_token_refresh ______________________\n"
                "Traceback (most recent call last):\n"
                "  File \"tests/test_auth.py\", line 84, in test_token_refresh\n"
                "    assert verify_expiry({'exp': int(time.time()) + 300}) is True\n"
                "  File \"src/auth/jwt_utils.py\", line 7, in verify_expiry\n"
                "    raise TokenExpiredError(f'token expired at {exp_ts}, now={now_ts}')\n"
                "TokenExpiredError: token expired at 1766280300, now=1766308800\n"
            ),
        ],
        "facts": [
            "auth/jwt_utils.py 中 verify_expiry 误加本地时区偏移导致提前过期",
            "pytest 日志显示 test_token_refresh 抛出 TokenExpiredError",
        ],
    },
    {
        "query": "排查订单并发扣减库存时出现负数库存的原因，找出数据库事务与锁相关的源码和单测断言失败处。",
        "gold_answer": "deduct_stock 未加 SELECT FOR UPDATE 锁且先读后写无原子条件校验，导致 test_concurrent_deduct 库存变为 -3",
        "gold_snippets": [
            (
                "=== FILE: src/inventory/service.py ===\n"
                "def deduct_stock(db, sku_id: str, qty: int) -> int:\n"
                "    row = db.execute('SELECT stock FROM sku_stock WHERE sku_id = %s', (sku_id,)).fetchone()\n"
                "    if row is None or row['stock'] < qty:\n"
                "        raise InsufficientStockError(sku_id)\n"
                "    # BUG: non-atomic read-modify-write without FOR UPDATE or WHERE stock >= qty\n"
                "    new_stock = row['stock'] - qty\n"
                "    db.execute('UPDATE sku_stock SET stock = %s WHERE sku_id = %s', (new_stock, sku_id))\n"
                "    db.commit()\n"
                "    return new_stock\n"
            ),
            (
                "=== FILE: ci_pytest.log ===\n"
                "FAILED tests/test_inventory.py::test_concurrent_deduct - AssertionError: expected stock >= 0, got -3\n"
                "Traceback (most recent call last):\n"
                "  File \"tests/test_inventory.py\", line 51, in test_concurrent_deduct\n"
                "    assert final_stock >= 0, f'expected stock >= 0, got {final_stock}'\n"
                "AssertionError: expected stock >= 0, got -3\n"
            ),
        ],
        "facts": [
            "inventory/service.py 的 deduct_stock 缺少行锁与原子库存条件更新",
            "test_concurrent_deduct 断言失败，并发扣减后库存变为 -3",
        ],
    },
    {
        "query": "查找 CI 构建中 Docker 镜像启动后 HealthCheck 一直返回 503 的原因和对应配置代码。",
        "gold_answer": "server/app.py 仅绑定 127.0.0.1:8080 且 readiness_probe 检查的 REDIS_URL 环境变量未注入",
        "gold_snippets": [
            (
                "=== FILE: src/server/app.py ===\n"
                "def start_server():\n"
                "    # BUG: binds loopback inside container instead of 0.0.0.0\n"
                "    uvicorn.run(app, host='127.0.0.1', port=8080)\n\n"
                "def readiness_probe():\n"
                "    if not os.getenv('REDIS_URL'):\n"
                "        return JSONResponse({'status': 'redis_missing'}, status_code=503)\n"
                "    return {'status': 'ok'}\n"
            ),
            (
                "=== FILE: ci_deploy.log ===\n"
                "2026-12-18 09:14:22 ERROR probe_runner: GET /readyz -> HTTP 503 {\"status\": \"redis_missing\"}\n"
                "2026-12-18 09:14:25 ERROR k8s_rollout: pod api-gateway-7f9d failed readiness probe 3/3 times\n"
            ),
        ],
        "facts": [
            "server/app.py 启动绑定了 127.0.0.1 且 /readyz 依赖 REDIS_URL",
            "ci_deploy.log 显示 /readyz 连续返回 503 redis_missing",
        ],
    },
]

_WEB_DOC_SCENARIOS = [
    {
        "query": "确认企业版 API v3 的每分钟限流上限（RPM）、突发上限，以及触发 429 后官方建议的退避重试头字段。",
        "gold_answer": "Enterprise v3 限流 6000 RPM、突发 12000，触发 429 需按 Retry-After 和 X-RateLimit-Reset 退避",
        "gold_snippets": [
            (
                "## API v3 Rate Limits by Tier\n\n"
                "Enterprise v3 workspaces receive a sustained quota of 6,000 requests per minute (RPM) "
                "with a short-window burst allowance up to 12,000 RPM per region. "
                "Standard Pro tiers remain capped at 600 RPM.\n\n"
            ),
            (
                "## Handling HTTP 429 Responses\n\n"
                "When throttled, the gateway returns HTTP 429 Too Many Requests alongside the "
                "`Retry-After` (integer seconds) and `X-RateLimit-Reset` (UTC epoch) headers. "
                "Clients must apply exponential backoff with full jitter respecting `Retry-After`.\n\n"
            ),
        ],
        "facts": [
            "Enterprise v3 持续限流 6000 RPM，突发上限 12000 RPM",
            "触发 429 时网关返回 Retry-After 与 X-RateLimit-Reset 退避头",
        ],
    },
    {
        "query": "查出 Ling-3.0-tiny 在 Tesla T4 显卡上部署 vLLM 为什么不能用 BF16/FP8，以及官方推荐使用的量化与 dtype 参数。",
        "gold_answer": "T4 为 Turing sm_75 架构不支持原生 BF16 与 FP8，应使用 Ling-3.0-tiny-int4 并显式设置 --dtype half",
        "gold_snippets": [
            (
                "## Hardware Compatibility Matrix (Turing sm_75)\n\n"
                "NVIDIA Tesla T4 GPUs use the Turing architecture (compute capability 7.5), which lacks "
                "native hardware tensor-core support for BF16 and FP8. Attempting to serve FP8 checkpoints "
                "on T4 raises an unsupported compute capability error.\n\n"
            ),
            (
                "## Recommended Serving Flags for 16GB Turing Cards\n\n"
                "For 16GB T4 deployments via vLLM, load the compressed-tensors checkpoint "
                "`inclusionAI/Ling-3.0-tiny-int4` and pass `--dtype half` to run W4A16 kernels safely "
                "within ~5-6 GiB weight footprint.\n\n"
            ),
        ],
        "facts": [
            "Tesla T4 (sm_75) 无原生 BF16/FP8 硬件支持，FP8 会报错",
            "16GB T4 推荐部署 inclusionAI/Ling-3.0-tiny-int4 并加 --dtype half",
        ],
    },
    {
        "query": "提取新数据隐私协议中关于 EU 用户日志保留天数，以及申请 GDPR 删除后最长完成时限的规定。",
        "gold_answer": "EU 区域审计日志默认保留 30 天，收到 GDPR 删除请求后必须在 14 个自然日内完成冷备清理",
        "gold_snippets": [
            (
                "## Regional Telemetry & Log Retention\n\n"
                "Under Policy Revision 2026.4, access and inference audit logs originating from European "
                "Union endpoints are automatically purged after 30 calendar days unless legal hold applies.\n\n"
            ),
            (
                "## GDPR Erasure SLA\n\n"
                "Verified right-to-erasure tickets submitted through the privacy portal must complete "
                "primary store deletion within 72 hours and cold-backup scrubbing within 14 calendar days.\n\n"
            ),
        ],
        "facts": [
            "EU 区域推理与访问审计日志默认保留 30 个自然日",
            "GDPR 删除请求需 72 小时内清主库、14 天内完成冷备清理",
        ],
    },
]

_JSON_API_SCENARIOS = [
    {
        "query": "从集群节点监控 JSON 中找出所有处于 CrashLoopBackOff 状态的 Pod 名称、所在节点及最近一次 OOMKilled 退出码。",
        "gold_answer": "pod=payments-worker-6c8f 在 node=eu-west-04 上 CrashLoopBackOff，exit_code=137 (OOMKilled)",
        "gold_items": [
            {
                "pod_name": "payments-worker-6c8f",
                "namespace": "billing",
                "node": "eu-west-04",
                "phase": "CrashLoopBackOff",
                "restarts": 19,
                "last_termination": {
                    "reason": "OOMKilled",
                    "exit_code": 137,
                    "memory_limit_mi": 512,
                },
            }
        ],
        "facts": [
            "payments-worker-6c8f 在 eu-west-04 处于 CrashLoopBackOff",
            "最近一次终止原因为 OOMKilled，exit_code=137，内存上限 512Mi",
        ],
    },
    {
        "query": "从电商订单 API 返回数据中查出订单号 ORD-2026-88412 的实付金额、优惠券码和退款拦截原因。",
        "gold_answer": "ORD-2026-88412 实付 1289.50 CNY，优惠券 VIP2026，退款被拦截因跨境清关已放行",
        "gold_items": [
            {
                "order_id": "ORD-2026-88412",
                "status": "REFUND_BLOCKED",
                "paid_amount": 1289.50,
                "currency": "CNY",
                "coupon_code": "VIP2026",
                "refund_block_reason": "CUSTOMS_CLEARED_NO_AUTO_CANCEL",
                "warehouse": "HZ-BONDED-02",
            }
        ],
        "facts": [
            "ORD-2026-88412 实付 1289.50 CNY，使用优惠券 VIP2026",
            "状态 REFUND_BLOCKED，拦截原因为 CUSTOMS_CLEARED_NO_AUTO_CANCEL",
        ],
    },
]


def _make_code_noise(idx: int, rng: random.Random) -> str:
    mod_name = rng.choice(["metrics", "billing", "cache", "scheduler", "mailer", "formatter", "router"])
    fn_name = f"helper_{mod_name}_{idx}"
    body_lines = [
        f"=== FILE: src/{mod_name}/utils_{idx}.py ===",
        "import logging",
        f"logger = logging.getLogger('{mod_name}.{idx}')",
        "",
        f"def {fn_name}(items: list[dict], threshold: int = {rng.randint(5, 90)}) -> dict:",
        f"    \"\"\"Routine utility routine #{idx} unrelated to target failure.\"\"\"",
        "    summary = {'processed': 0, 'skipped': 0, 'checksum': 0}",
        "    for pos, entry in enumerate(items):",
        "        val = int(entry.get('weight', pos))",
        "        if val > threshold:",
        "            summary['processed'] += 1",
        "            summary['checksum'] = (summary['checksum'] + val * 31) % 1000003",
        "        else:",
        "            summary['skipped'] += 1",
        "    logger.debug('completed %s: %s', len(items), summary)",
        "    return summary",
        "",
    ]
    return "\n".join(body_lines) + "\n"


def _make_web_noise(idx: int, rng: random.Random) -> str:
    topic = rng.choice(
        [
            "Changelog Archive",
            "Community Forum Digest",
            "SDK Migration Notes",
            "Browser Compatibility FAQ",
            "Footer Legal Notice",
            "Marketing Case Study",
            "Localization Glossary",
        ]
    )
    sentences = [
        f"Section {idx} outlines general platform release cadence and quarterly roadmap milestones across regions.",
        f"Developers upgrading from legacy v1 clients should review deprecated webhook headers documented in appendix {idx}.",
        "Routine maintenance windows occur every Sunday between 02:00 and 03:00 UTC with zero planned control-plane downtime.",
        f"Telemetry dashboards aggregate anonymized latency percentiles across {rng.randint(4, 24)} edge points of presence.",
        f"For billing inquiries or partner portal onboarding, contact regional account operations referencing ticket group #{1000 + idx}.",
    ]
    rng.shuffle(sentences)
    return f"## {topic} #{idx}\n\n" + " ".join(sentences) + "\n\n"


def _make_json_noise_item(idx: int, rng: random.Random) -> dict[str, Any]:
    return {
        "record_id": f"rec-{10000 + idx}",
        "service": rng.choice(["catalog", "search", "ads", "profile", "notify", "analytics"]),
        "region": rng.choice(["us-east-1", "ap-southeast-1", "cn-hangzhou", "eu-central-1"]),
        "status": "HEALTHY",
        "cpu_millicores": rng.randint(20, 450),
        "memory_mi": rng.randint(64, 384),
        "restarts": 0,
        "checksum": f"sha256:{rng.getrandbits(64):016x}",
        "tags": ["env:prod", f"shard:{idx % 16}", "tier:standard"],
    }


def _find_gold_block_ids(blocks: list[Block], markers: list[str]) -> list[str]:
    """Identify exact block IDs containing any gold marker substring."""
    gold_ids: list[str] = []
    for block in blocks:
        if any(marker in block.text for marker in markers):
            gold_ids.append(block.block_id)
    return gold_ids


def _build_single_sample(
    sample_id: str,
    modality: Modality,
    target_tokens: int,
    is_negative: bool,
    rng: random.Random,
) -> dict[str, Any]:
    if modality == "code_log":
        scenario = rng.choice(_CODE_BUG_SCENARIOS)
        gold_chunks = [] if is_negative else list(scenario["gold_snippets"])
        markers = [s.splitlines()[1] for s in gold_chunks] if gold_chunks else []

        noise_chunks: list[str] = []
        est = sum(estimate_tokens(g) for g in gold_chunks)
        idx = 1
        while est < target_tokens:
            chunk = _make_code_noise(idx, rng)
            noise_chunks.append(chunk)
            est += estimate_tokens(chunk)
            idx += 1

        # Place gold chunks uniformly at head / middle / tail / scattered
        combined = list(noise_chunks)
        for g in gold_chunks:
            pos = rng.randint(0, len(combined))
            combined.insert(pos, g)
        raw_text = "\n".join(combined)

    elif modality == "web_doc":
        scenario = rng.choice(_WEB_DOC_SCENARIOS)
        gold_chunks = [] if is_negative else list(scenario["gold_snippets"])
        markers = [s.splitlines()[0] for s in gold_chunks] if gold_chunks else []

        noise_chunks = []
        est = sum(estimate_tokens(g) for g in gold_chunks)
        idx = 1
        while est < target_tokens:
            chunk = _make_web_noise(idx, rng)
            noise_chunks.append(chunk)
            est += estimate_tokens(chunk)
            idx += 1

        combined = list(noise_chunks)
        for g in gold_chunks:
            pos = rng.randint(0, len(combined))
            combined.insert(pos, g)
        raw_text = "".join(combined)

    else:  # json_api
        scenario = rng.choice(_JSON_API_SCENARIOS)
        gold_items = [] if is_negative else list(scenario["gold_items"])
        markers = [
            item.get("pod_name") or item.get("order_id") or ""
            for item in gold_items
        ]
        markers = [m for m in markers if m]

        items: list[dict[str, Any]] = []
        est = sum(estimate_tokens(json.dumps(g)) for g in gold_items)
        idx = 1
        while est < target_tokens:
            n_item = _make_json_noise_item(idx, rng)
            items.append(n_item)
            est += estimate_tokens(json.dumps(n_item))
            idx += 1

        for g in gold_items:
            pos = rng.randint(0, len(items))
            items.insert(pos, g)

        payload = {
            "api_version": "2026-12",
            "request_id": f"req-{sample_id}",
            "total_count": len(items),
            "items": items,
        }
        raw_text = json.dumps(payload, ensure_ascii=False, indent=2)

    blocks = chunk_document(raw_text, modality=modality)
    valid_ids = [b.block_id for b in blocks]

    if is_negative:
        gold_blocks: list[str] = []
        output = CompressorOutput(
            modality=modality,
            relevance="none",
            kept_blocks=[],
            key_facts=[],
            missing_info="上下文中全部为无关噪声，未找到回答目标任务所需的证据。",
        )
    else:
        gold_blocks = _find_gold_block_ids(blocks, markers)
        assert gold_blocks, f"Failed to locate gold markers for {sample_id}"
        annotated_facts = [
            f"{gold_blocks[min(i, len(gold_blocks) - 1)]}: {fact}"
            for i, fact in enumerate(scenario["facts"])
        ]
        output = CompressorOutput(
            modality=modality,
            relevance="high",
            kept_blocks=gold_blocks,
            key_facts=annotated_facts[:3],
            missing_info=None,
        )

    messages = build_messages(query=scenario["query"], blocks=blocks, modality=modality)
    assistant_json = json.dumps(output.model_dump(), ensure_ascii=False)
    messages.append({"role": "assistant", "content": assistant_json})

    approx_input_tokens = sum(estimate_tokens(m["content"]) for m in messages[:-1])
    if approx_input_tokens <= 4200:
        bucket = "2k-4k"
    elif approx_input_tokens <= 8500:
        bucket = "8k"
    elif approx_input_tokens <= 17000:
        bucket = "16k"
    else:
        bucket = "32k"

    return {
        "id": sample_id,
        "source": f"synthetic_{modality}",
        "modality": modality,
        "length_bucket": bucket,
        "approx_input_tokens": approx_input_tokens,
        "query": scenario["query"],
        "raw_text": raw_text,
        "valid_block_ids": valid_ids,
        "gold_blocks": gold_blocks,
        "gold_answer": None if is_negative else scenario["gold_answer"],
        "is_negative": is_negative,
        "messages": messages,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verifiable 3-modality synthetic dataset.")
    parser.add_argument("--num-per-modality", type=int, default=60, help="Samples per modality.")
    parser.add_argument(
        "--length-schedule",
        type=str,
        default="2200,3200,6000",
        help="Comma-separated target context token lengths to sample from.",
    )
    parser.add_argument("--negative-ratio", type=float, default=0.15, help="All-noise refusal ratio.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/processed/synthetic_mvp.jsonl"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    lengths = [int(x.strip()) for x in args.length_schedule.split(",") if x.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    modalities: list[Modality] = ["code_log", "web_doc", "json_api"]
    total = 0
    with args.output.open("w", encoding="utf-8") as fh:
        for modality in modalities:
            for i in range(args.num_per_modality):
                target_len = lengths[i % len(lengths)]
                is_neg = rng.random() < args.negative_ratio
                sample_id = f"{modality}_{i + 1:05d}"
                record = _build_single_sample(
                    sample_id=sample_id,
                    modality=modality,
                    target_tokens=target_len,
                    is_negative=is_neg,
                    rng=rng,
                )
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += 1

    print(f"Wrote {total} verifiable samples to {args.output}")


if __name__ == "__main__":
    main()
