#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练 / 评测 / 推理共用的 prompt 构造（唯一真源）。

目标：让 eval/infer/check_token_length 拼出的 prompt 与 LLaMA Factory 训练时
「Alpaca 数据 + template=qwen」实际喂给模型的输入**逐 token 一致**。

关键点（对应 LLaMA Factory 的行为）：
  1. Alpaca 格式：user 内容 = instruction + "\\n" + input（`AlpacaDatasetConverter` 用单个换行拼接）。
  2. 我们的数据没有 system 列，但 LLaMA Factory 的 `qwen` 模板会为缺 system 的样本补上
     default_system="You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
     因此这里 SYSTEM 取同一个 Qwen 默认 system——**训练 prompt 是含 system 的**，
     不是「训练时无 system」。
     一致性不靠人眼：服务器上必须跑 check_prompt_consistency.py，用 LLaMA Factory
     自己的数据管线 dump 一条样本的 input_ids 与本模块结果逐位比对。
  3. qwen 模板格式：
        <|im_start|>system\n{{default_system}}<|im_end|>\n
        <|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n{{response}}<|im_end|>\n
  4. 「逐 token 一致」不靠人眼保证：服务器上必须跑 check_prompt_consistency.py，
     用 LLaMA Factory 自己的数据管线 dump 一条样本的 input_ids 与本模块结果比对。

任何一处改动都必须同步重跑 check_prompt_consistency.py（本地无法伪造该结论）。
"""

from __future__ import annotations

import hashlib
import os
import sys

# ---- 结构常量（与 LLaMA Factory qwen 模板一致）-----------------------------
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
USER_JOIN = "\n"          # Alpaca: instruction + "\n" + input
# 与 LLaMA Factory `qwen` 模板的 default_system 一致：数据缺 system 列时训练也会补这一条
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

# 固定合同审查指令：训练数据、评测、推理三处唯一来源。
# 要求完全自包含：只说角色、任务、输出格式与硬约束，不提任何内部文档名/版本号/计划名。
INSTRUCTION = (
    "你是一名资深中文合同审查律师。请通读给出的合同全文，完成结构化风险审查，"
    "并只输出一个 JSON 对象作为审查报告。\n"
    "输出方式：\n"
    "- 只输出这一个 JSON 对象本身，不要用 Markdown 代码块包裹，不要输出任何解释、前言或结语。\n"
    "- 对象必须且只能包含以下 7 个字段。\n"
    "字段定义：\n"
    "1. contract_type：字符串，合同主类型，只能取：采购、销售、服务、租赁、劳动与劳务、保密、其他。\n"
    "2. contract_type_secondary：字符串数组，合同次要类型，取值同上；没有则输出 []。\n"
    "3. overall_risk：字符串，合同整体风险等级，只能取：高、中、低。\n"
    "4. risk_items：对象数组，逐条给出审查发现的风险；没有任何风险时输出 []。每个对象包含 6 个键：\n"
    "   - clause_id：字符串，风险所在条款的编号（例如“第5条”）；原条款没有编号时省略该键，"
    "不要输出空字符串。\n"
    "   - clause_type：字符串，条款类型，只能取：付款与发票、交付与验收、违约责任、赔偿与责任限制、"
    "争议解决、保密、知识产权、期限终止与续约、不可抗力、其他。\n"
    "   - risk_level：字符串，该条风险等级，只能取：高、中、低。\n"
    "   - evidence：字符串，支撑该风险的合同原文片段，必须是合同原文中连续出现的一段文字，"
    "逐字照抄，不得改写、概括、拼接或编造；无法逐字命中原文即为错误。\n"
    "   - risk_reason：字符串，说明该片段存在什么风险、为何构成风险。\n"
    "   - revision_suggestion：字符串，给出可直接执行的修改建议。\n"
    "5. missing_clauses：字符串数组，只列出该合同类型必备、但合同全文确实没有约定的条款类型，"
    "元素取自条款类型清单（付款与发票、交付与验收、违约责任、赔偿与责任限制、争议解决、保密、"
    "知识产权、期限终止与续约、不可抗力、其他）；没有缺失时输出 []。\n"
    "6. summary：字符串，用不超过 100 个字概括整体风险与主要问题。\n"
    "7. needs_human_review：布尔值，true 表示需要人工复核，false 表示不需要。\n"
    "以下是合同全文："
)

INSTRUCTION_SHA256 = hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest()


def build_user_content(instruction: str, contract_text: str, join: str = USER_JOIN) -> str:
    """Alpaca user 内容：instruction + 单换行 + 合同原文。"""
    return f"{instruction}{join}{contract_text}"


def build_prompt(
    instruction: str = INSTRUCTION,
    contract_text: str = "",
    system: str = SYSTEM,
) -> str:
    """生成推理/评测用的 prompt 文本（含 assistant 起始标记，不含回答）。"""
    parts = []
    if system:
        parts.append(f"{IM_START}system\n{system}{IM_END}\n")
    parts.append(f"{IM_START}user\n{build_user_content(instruction, contract_text)}{IM_END}\n")
    parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def build_response_text(output: str) -> str:
    """训练目标文本：assistant 回答 + im_end 结束符（qwen 模板 format_assistant）。"""
    return f"{output}{IM_END}\n"


def build_training_text(
    instruction: str = INSTRUCTION,
    contract_text: str = "",
    output: str = "",
    system: str = SYSTEM,
) -> str:
    """完整训练序列文本 = prompt + response（用于 token 长度统计）。"""
    return build_prompt(instruction, contract_text, system) + build_response_text(output)


def describe() -> dict:
    return {
        "instruction_sha256": INSTRUCTION_SHA256,
        "instruction_chars": len(INSTRUCTION),
        "system": SYSTEM,
        "user_join": repr(USER_JOIN),
        "template": "qwen",
        "formatting": "alpaca",
        "module": os.path.abspath(__file__),
    }


def demo() -> None:
    print("prompt_utils 自检")
    for k, v in describe().items():
        print(f"  {k}: {v}")
    p = build_prompt(contract_text="第1条 测试。")
    print("\n--- prompt 预览 ---")
    print(p)
    print("--- 结尾 repr ---")
    print(repr(p[-60:]))


if __name__ == "__main__":
    demo()
    sys.exit(0)
