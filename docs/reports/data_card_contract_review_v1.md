# 合同审查助手 · V1 数据集 Data Card（contract_dataset_final_v2，训练前修订版 r2）

- 生成时间：2026-12-24T17:24:07+08:00；随机种子：20261224；schema：v0.2（冻结）
- 规模：**3000 份合同级样本**，每条为 {contract_id, input.text=整份合同, output=v0.2 七字段报告}
- 切分：train 2000 / val 500 / test 500
- 本版差异：仅修订描述与校验口径（train 重平衡表述、O7 历史规则失效、训练/加载只读 input/output、token 适配），**数据文件与 sha256 未变**（见 `v1_final/manifest.json`）

## 1. 数据构成

| split | 合同数 | 说明 |
| --- | ---: | --- |
| train | 2000 | **已重平衡后的 train**（旧 600 基线 + 1400 重组）：按 v0.2 类型配额重平衡，未做去重与错标修复 |
| val | 500 | 保留 contracts_final_val.jsonl 150 份 + 用这 150 份条款重组补 350 份 |
| test | 500 | 保留 contracts_final_test.jsonl 151 份 + 用锁定 151 父合同条款重组补 349 份 |

来源（meta.source）：

| split | 来源构成 |
| --- | --- |
| train | {"cuad_zh": 133, "recombined": 566, "variant": 834, "synthetic": 467} |
| val | {"cuad_zh": 17, "recombined": 158, "variant": 192, "synthetic": 133} |
| test | {"cuad_zh": 18, "recombined": 163, "variant": 186, "synthetic": 133} |

新生成部分（val/test）variant 比例：val = 54.9%，test = 53.3%（variant = 合同中至少含 1 条程序性扩写条款；比例见 distribution.json）。

## 2. 生成参数（val / test 补样，仅本 split 内）

- 生成器：`train_shards/rules_core_snapshot`（与 train 同一套 recombine + shard_builder + global_ledger）
- 复用上限 K=3（verbatim/variant 各自 ≤3）；近重复阈值 5-gram Jaccard ≥0.50 拒绝、0.45~0.50 告警
- 条款池：只取本 split 保留合同的条款（排除 CUAD 机翻条款与 classifier 兜底类型，与 train 同口径）；父合同不跨 split
- 未做类型配额；按可用 (contract_type, our_side) 组轮转产出，`其他` 类型因缺 `争议解决` 条款无法重组（与 train 一致）

实际补样量（按类型/立场）：

- test|保密/披露方: 36
- test|保密/接收方: 17
- test|劳动与劳务/劳动者: 16
- test|劳动与劳务/用工方: 35
- test|服务/受托方: 26
- test|服务/委托方: 48
- test|租赁/出租方: 32
- test|租赁/承租方: 43
- test|采购/买方: 48
- test|销售/卖方: 48
- val|保密/披露方: 36
- val|保密/接收方: 32
- val|劳动与劳务/劳动者: 19
- val|劳动与劳务/用工方: 11
- val|服务/受托方: 44
- val|服务/委托方: 47
- val|租赁/出租方: 34
- val|租赁/承租方: 34
- val|采购/买方: 47
- val|销售/卖方: 46

## 3. 已知局限

1. **旧 600 基线的历史问题（原样保留，未清洗）**：600 份基线来自早期合成+机翻流程，存在已知重复/错标；901 份基线内完全重复正文 0 份、跨 split 重复正文 0 组；条款级重复更明显：901 基线共 10970 条可用条款，其中跨 split 重复 2062 条，旧 600 内重复条款实例 866 条（593 种文本）。按用户要求 train 保留这批样本，不做去重/修正。
2. **O7（风险项/缺失计数）属历史规则，V1 不适用**：O7 要求 `risk_items` 1~3 且 `missing_clauses` 非空，是旧 600 基线时期的规则。旧 600 中 `risk_items=4` 197 条、`missing_clauses` 空 49 条（16 条重叠），**去重后 230 条不达标**；加上 val/test 保留样本（46 + 43），全量 319 条不满足 O7。V1 训练**显式关闭 O7 过滤**，319 条全部保留，不修补标签。
3. **O9（模板重复）**：旧 600 的 risk_reason 唯一率 4.5%（73/1640），revision_suggestion 唯一率 75/1640；文案高度模板化，suggestion ROUGE 不宜作主指标。
4. **类型分布偏差（偏服务）**：train 已按 v0.2 配额重平衡（{"采购": 467, "服务": 400, "销售": 300, "保密": 267, "其他": 233, "劳动与劳务": 200, "租赁": 133}）；val 为 {"服务": 121, "保密": 83, "租赁": 83, "采购": 77, "销售": 76, "劳动与劳务": 45, "其他": 15}，test 为 {"服务": 105, "租赁": 90, "采购": 78, "销售": 78, "保密": 68, "劳动与劳务": 66, "其他": 15}。val/test 补样未做类型配额、按可用组轮转，**服务类占比偏高**，`其他` 仅保留 15 份（补样为 0），存在明显偏差；val/test 指标需按类型分别看，不能只看总体。
5. **variant 比例**：val 54.9%、test 53.3% 的新生成合同含程序性扩写条款；variant 只在 verbatim 供给耗尽时补位，属生成器既有行为，非新规则。
6. **未做人工抽检**：全量 `meta.reviewed=false`，无人工抽读；标签为规则生成（train 旧 600 为规则/机翻标注）。
7. **未清洗基线**：train 虽已按类型配额重平衡，但**未去重、未修复错标**；val/test 保留部分亦原样保留。
8. 新补样与保留合同同源条款，5-gram 相似度偏高（大量 0.45~0.50 告警带），不代表真实合同多样性；短合同（1500~2700 字）与 CUAD 机翻短合同均非真实长合同。
9. **train 血缘含非合同来源**：train 重组合同的 `meta.recombined_from` 中混有旧补充条款库 `ext-*` 来源（216 条记录、共 1028 处，全部在 train）；这类来源不是合同，无 split 归属，未纳入「父合同不跨 split」判定。val/test 新补样未使用 `ext-*` 来源。

## 4. 训练前校验（三项，O7 关闭，零过滤）

| 检查 | train | val | test | 合计 |
| --- | --- | --- | --- | --- |
| output JSON 可解析 | PASS | PASS | PASS | PASS（0 违规） |
| output 七字段齐全 | PASS | PASS | PASS | PASS（0 违规） |
| evidence 为 `input.text` 精确子串 | PASS | PASS | PASS | PASS（6550 条 evidence，0 违规） |
| 保留 / 过滤 | 2000 / 0 | 500 / 0 | 500 / 0 | **3000 / 0** |

详见 `docs/reports/pretrain_validation_v1.md`。

## 5. 训练适配（Qwen2.5-7B-Instruct tokenizer 实测，3000 条全量）

| 对象 | p95 | p99 | max |
| --- | ---: | ---: | ---: |
| `input.text` | 1353 | 1484 | 1689 |
| `output` JSON（紧凑序列化） | 461 | 539 | 721 |
| 整条样本（system 347 + user + assistant） | 2025 | 2229 | 2532 |

- 最终配置：`max_seq_length = 6144`、`max_new_tokens = 2048`（4096 / 1024 对 V1 数据本已够用，按预案上调留 margin）
- 无样本被截断：整条样本 > 4096 的为 0 条，> 6144 的为 0 条；output > 1024 的为 0 条
- 详见 `docs/reports/token_length_report_v1.md`

## 6. 使用约束

- **训练/加载只读 `input.text` 与 `output`**：`meta` 不参与训练，禁止用 `meta.recombined_from` 反查父合同、禁止用 `meta.split` 重新切分；`ext-*` 血缘只作来源说明，不影响训练。
- 训练时按 `contract_id` 分组，避免同一合同跨集合泄漏（本数据集一份合同只出现一次）。
- test 仅用于最终一次性评测，不参与训练/调参/提示词迭代；模型选择在 val 上完成。
- 每条样本的 `input.text` 为整份合同，`output` 为 v0.2 七字段完整报告。
