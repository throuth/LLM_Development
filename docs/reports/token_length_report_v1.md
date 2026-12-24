# Token 长度实测报告 · V1 数据（contract_dataset_final_v2）

- 日期：2026-12-24；用途：确定 `max_seq_length` 与 `max_new_tokens`
- tokenizer：`Qwen/Qwen2.5-7B-Instruct`（本地实测，非估算）
  - `tokenizer.json` sha256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`
  - `tokenizer_config.json` sha256 `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583`
  - transformers 4.49.0 / tokenizers 0.21.4，fast tokenizer
- 样本：`contracts_train.jsonl` / `contracts_val.jsonl` / `contracts_test.jsonl` 全量 **3000 条**（train 2000 / val 500 / test 500），未抽样
- 脚本：随交付 zip 提供 `tooling/measure_token_lengths.py`；原始统计见 `token_stats.json`

## 1. 实测口径

| 指标 | 构造方式 |
| --- | --- |
| `input.text` tokens | `tokenizer(input.text, add_special_tokens=False)`，即合同原文本身 |
| `output JSON` tokens | `json.dumps(output, ensure_ascii=False, separators=(",", ":"))` 后编码（训练目标用同一序列化） |
| 整条样本 tokens | `apply_chat_template([system, user, assistant])`，system 为 contract_review_v1 系统提示，词表 347 token |
| assistant 目标段 | 整条样本 − `apply_chat_template([system, user], add_generation_prompt=True)`，即真正计算 loss 的段 |

## 2. 全量 3000 条结果（token）

| 对象 | mean | p50 | p90 | p95 | p99 | p99.9 | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `input.text` | 1059 | 1033 | 1263 | **1353** | **1484** | 1613 | **1689** |
| `output` JSON | 274 | 257 | 384 | **461** | **539** | 634 | **721** |
| 整条样本 | 1695 | 1668 | 1935 | **2025** | **2229** | 2415 | **2532** |

分 split：

| split | input.text p95 / p99 / max | output JSON p95 / p99 / max | 整条样本 p99 / max | 原文汉字数 p50 / p95 / max |
| --- | --- | --- | --- | --- |
| train（2000） | 1357 / 1474 / 1689 | 464 / 540 / 662 | 2225 / 2532 | 1682 / 2190 / 2716 |
| val（500） | 1379 / 1563 / 1680 | 454 / 481 / 581 | 2287 / 2415 | 1670 / 2224 / 2720 |
| test（500） | 1315 / 1471 / 1595 | 449 / 525 / 721 | 2177 / 2453 | 1656 / 2103 / 2586 |

## 3. 阈值命中情况

| 阈值 | 超过的样本数 |
| --- | ---: |
| 整条样本 > 4096 | **0 / 3000** |
| 整条样本 > 5120 | 0 / 3000 |
| 整条样本 > 6144 | 0 / 3000 |
| output JSON > 1024 | **0 / 3000** |
| output JSON > 1536 / 2048 | 0 / 3000 |

## 4. 结论与最终配置

**实测结论：原 4096 / 1024 对 V1 数据是放得下的**（整条样本最大 2532，是 4096 的 62%；output 最大 721，是 1024 的 70%）。

按用户预案仍上调到 6144 / 2048，作为真实长合同的 margin（V1 数据偏短，1500~2700 字，不代表线上分布；6240 字合同约 3900 token，线上还要留成长空间）：

| 配置项 | 原值 | 新值 | 依据 |
| --- | --- | ---: | --- |
| `data.max_seq_length` | 4096 | **6144** | 实测 max 2532 / p99 2229 → 2.4x~2.8x headroom；`packing: false` + 动态 padding，未变长的样本不额外占显存 |
| `generate.max_new_tokens`（train 配置新增） | 无 | **2048** | 实测 output max 721 / p99 539 → 2.8x~3.8x headroom，生成式快检不会截断 |
| `generate.max_new_tokens`（eval 配置） | 1024 | **2048** | 与训练配置对齐，保证评测口径一致 |

已同步 `configs/train/qlora_qwen25_7b.yaml`（`data.max_seq_length` + 新增 `generate` 段）与 `configs/eval/eval_contract.yaml` 的 `generate.max_new_tokens`。

**未改动、需全栈侧确认**：`configs/serve/api.yaml` 的 `max_input_chars: 20000` 约合 13000+ token，超出 6144 上下文；V1 output 实测 721 token 时 `max_new_tokens: 1024` 尚够用，但建议全栈侧把 `max_input_chars` 收敛到 ≈7000（6144 − 2048 输出预算后约 4096 token ≈ 6000~7000 汉字），或对超长输入显式返回 413 `text_too_long`。

## 5. 复现

```bash
uv venv /tmp/tokvenv && uv pip install --python /tmp/tokvenv/bin/python "transformers>=4.46,<4.50" jinja2
# tokenizer 文件下载到本地目录（本次用 hf-mirror.com，huggingface.co 直连 TLS 会断）
/tmp/tokvenv/bin/python tooling/measure_token_lengths.py
```

## 6. 说明

- 系统提示按 contract_review_v1 的任务与七字段 schema 撰写，占 347 token；`input.text` 原样作为 user 内容，未加包裹指令。若后续 prompt 模板变长，token 数整体上浮同等量级（347 token 量级，可忽略）。
- 目标序列化固定为紧凑 JSON（`separators=(",", ":")`）；若改成带缩进的风格，output token 会明显增加，训练、评测、服务三处必须统一同一序列化。
