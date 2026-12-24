# V1 训练前校验报告（三项）

- 日期：2026-12-24；范围：`/home/trae/contract_data_work/v1_final/contracts_{train,val,test}.jsonl`
- 原则：**只查三项，不额外加门禁**，零过滤
- 脚本：随交付 zip 提供 `tooling/validate_v1.py`；原始结果 `validation_v1.json`

## 1. 校验项（与实现一一对应）

| # | 检查 | 判定方式 |
| --- | --- | --- |
| 1 | output JSON 可解析 | `output` 为 dict，或字符串可 `json.loads` 为 dict |
| 2 | output 七字段齐全 | `contract_type` / `contract_type_secondary` / `overall_risk` / `risk_items` / `missing_clauses` / `summary` / `needs_human_review` 全部存在 |
| 3 | evidence 为 `input.text` 精确子串 | 每条 `risk_item.evidence` 必须 `evidence in input.text`（区分大小写、不改标点、不做空白归一） |

## 2. 结果

| split | 条数 | ① JSON 可解析 | ② 七字段齐全 | ③ evidence 子串 | 保留 | 过滤 |
| --- | ---: | --- | --- | --- | ---: | ---: |
| train | 2000 | PASS（0 违规） | PASS（0） | PASS（4393 条 evidence，0 违规） | 2000 | 0 |
| val | 500 | PASS（0） | PASS（0） | PASS（1081 条 evidence，0 违规） | 500 | 0 |
| test | 500 | PASS（0） | PASS（0） | PASS（1076 条 evidence，0 违规） | 500 | 0 |
| **合计** | **3000** | **PASS** | **PASS** | **PASS（6550 条 evidence，0 违规）** | **3000** | **0** |

结论：**三项全部通过，3000 条全部进入训练可用池，0 条被丢弃。**

## 3. O7 已关闭

- O7 原规则：`risk_items` 数量 ∈ [1,3] 且 `missing_clauses` 非空 才保留。**属旧 600 基线时期的历史规则，V1 不适用，本次显式关闭（`o7_filter: false`）。**
- 若误开 O7，会过滤 **319 / 3000** 条，全部来自「901 基线」保留样本（新生成的 1400+350+349 条 0 违规）：

| 分组 | 违规条数 | 明细 |
| --- | ---: | --- |
| train 旧 600 | **230** | `risk_items=4` 197 条、`missing_clauses` 空 49 条，其中 **16 条两者重叠** |
| val 保留 150 | 46 | 同上口径 |
| test 保留 151 | 43 | 同上口径 |
| 合计 | 319 | — |

> 数字校正：此前口头的「246 条」是 197 + 49 的**重复计数**（同一批样本同时命中两个子条件），去重后旧 600 里 O7 不达标为 **230 条**；全部保留，未做任何筛选或修补。

## 4. 未做的检查（有意为之）

`contract_id` 全局唯一 / 不跨 split / 父合同不跨 split 等已在数据审核阶段由 `validation_report.json` 验收（`passed: true`，`cross_split_ids: 0`，`parent_violations: 0`），本阶段不重复加门禁。

## 5. 数据文件指纹（供训练 run.json 记录）

| 文件 | 条数 | sha256 |
| --- | ---: | --- |
| contracts_train.jsonl | 2000 | `82ff88326b2862bda7c769c211973328764afc83f9cd3620fa91db293e40bcbf` |
| contracts_val.jsonl | 500 | `dd25a4a4593316e8f6ad14144ae0748a1c49b655e34d690e4ce513b09b9e73f8` |
| contracts_test.jsonl | 500 | `a10da3c083cbb1ffaa3d795e781e4b34aabbd93f5d407146bc9023a325e81135` |

与 `v1_final/manifest.json` 记录一致，数据本体未做任何修改（含 `data_card.md` 原文件，未原地改写以免 manifest 校验漂移）。

## 6. 训练/加载只读 input / output

- 训练与加载链路只消费 `input.text`（prompt）与 `output`（目标），`meta` 不参与，**禁止用 `meta.recombined_from` 反查父合同、禁止用 `meta.split` 重切分**。
- `ext-*` 血缘（train 中 216 条记录的 `recombined_from` 含 `ext-*`，共 1028 处）只影响数据来源说明，不影响训练；仓库当前无训练/加载代码（`src/llmdev/` 未落地），无既有脚本依赖可移除，该约束已写入训练配置注释与 data card。
- 配置新增的三个键 `data.read_meta` / `data.preflight_checks` / `data.o7_filter` 目前只作声明；`src/llmdev/common/config.py` 落地时需同步 pydantic 模型（否则严格校验会因未知键报错）。

## 7. 复现

```bash
python3 tooling/validate_v1.py   # 纯标准库，无第三方依赖
```
