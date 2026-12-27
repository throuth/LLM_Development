"""条款模板库（clause_library 的种子部分）。

三类模板：
- normal：无风险条款，用作正常干扰项
- risk  ：植入风险项，risk_sentence 会被切成 evidence 的候选片段
- weak  ：条款存在但缺少必备要素（弱覆盖），用于产生
          「missing_clauses 与 risk_items 同一 clause_type 共存」的合法样本（V4 告警路径）

占位符只有两个：{payer} 付款方、{deliverer} 交付方，由 generator 按
(contract_type, our_side) 渲染成甲方/乙方，从而让采购与销售的文本方向不同、
而模板本身只维护一份。
"""

from __future__ import annotations

from typing import Literal

from taxonomy import CLAUSE_TYPES

Kind = Literal["normal", "risk", "weak"]

CLAUSE_TEMPLATES: list[dict] = [
    # ---------------- 付款与发票 ----------------
    {
        "id": "pay-normal-01",
        "clause_type": "付款与发票",
        "kind": "normal",
        "text": "{payer}应在收到{deliverer}开具的合规发票后三十个工作日内，以银行转账方式支付相应价款，发票类型为增值税专用发票。",
    },
    {
        "id": "pay-normal-02",
        "clause_type": "付款与发票",
        "kind": "normal",
        "text": "本合同价款分两期支付：{payer}于合同生效后十个工作日内支付百分之三十作为预付款，余款于验收合格后三十个工作日内付清。",
    },
    {
        "id": "pay-risk-01",
        "clause_type": "付款与发票",
        "kind": "risk",
        "applies_to": ["采购", "销售", "服务", "其他"],
        "risk_level": "高",
        "risk_sentence": "无论{deliverer}是否完成交付，{payer}均应在合同签订后三日内一次性支付全部价款，且在任何情形下不予退还。",
        "risk_reason": "付款义务与交付义务完全脱钩，且约定款项在任何情形下不予退还，付款方承担全部履约风险。",
        "revision_suggestion": "建议改为按交付与验收进度分期付款，并约定交付不符合约定时的退款与抵扣机制。",
    },
    {
        "id": "pay-risk-02",
        "clause_type": "付款与发票",
        "kind": "risk",
        "applies_to": ["采购", "销售", "服务", "其他"],
        "risk_level": "中",
        "lead": "双方应按约定及时结算合同价款。",
        "risk_sentence": "{payer}逾期付款的，应按未付金额每日千分之五向{deliverer}支付违约金。",
        "risk_reason": "逾期付款违约金按日千分之五计算，折年利率约百分之一百八十二，明显超出通常可接受水平。",
        "revision_suggestion": "建议将逾期付款违约金调整为日万分之五，并设置累计上限。",
    },
    {
        "id": "pay-risk-03",
        "clause_type": "付款与发票",
        "kind": "risk",
        "applies_to": ["采购", "销售", "服务", "其他"],
        "risk_level": "低",
        "risk_sentence": "发票类型、税率与开票时间由双方经办人另行沟通确定。",
        "risk_reason": "发票要素未在合同中明确，仅依赖经办人沟通，存在结算口径与税务合规的不确定性。",
        "revision_suggestion": "建议在合同中明确发票类型、税率、开票时间及发票不合规时的补开义务。",
    },
    # ---------------- 交付与验收 ----------------
    {
        "id": "deliv-normal-01",
        "clause_type": "交付与验收",
        "kind": "normal",
        "text": "{deliverer}应于合同生效之日起六十日内完成交付，交付地点为{payer}指定地点；{payer}应在收到交付物后十个工作日内完成验收并出具书面确认。",
    },
    {
        "id": "deliv-normal-02",
        "clause_type": "交付与验收",
        "kind": "normal",
        "text": "交付物不符合约定质量标准的，{deliverer}应在收到{payer}书面通知后十五日内予以更换或修复，相关费用由{deliverer}承担。",
    },
    {
        "id": "deliv-risk-01",
        "clause_type": "交付与验收",
        "kind": "risk",
        "risk_level": "高",
        "risk_sentence": "验收标准以{payer}单方确认为准，{payer}有权以任何理由拒绝验收且不承担因此产生的任何责任。",
        "risk_reason": "验收标准完全由一方单方决定，且拒绝验收不承担任何后果，交付方无法预期履约风险。",
        "revision_suggestion": "建议明确可量化的验收标准与验收期限，并约定拒收须书面说明具体不符合项。",
    },
    {
        "id": "deliv-risk-02",
        "clause_type": "交付与验收",
        "kind": "risk",
        "risk_level": "中",
        "lead": "交付完成后双方应办理验收手续。",
        "risk_sentence": "{payer}在交付物送达后未在七日内提出异议的，视为验收合格。",
        "risk_reason": "异议期仅七日且自送达起算，短于通常检验所需时间，隐蔽瑕疵将难以主张。",
        "revision_suggestion": "建议将异议期延长至十五至三十日，并明确隐蔽瑕疵不受异议期限制。",
    },
    {
        "id": "deliv-weak-01",
        "clause_type": "交付与验收",
        "kind": "weak",
        "weak_missing": "交付与验收",
        "risk_level": "中",
        "text": "{deliverer}应按约定时间完成交付。",
        "risk_reason": "仅约定交付时间，未约定交付地点、验收标准与验收期限，交付是否合格的判断依据缺失。",
        "revision_suggestion": "建议补充交付地点、可量化的验收标准以及验收期限与异议程序。",
    },
    # ---------------- 违约责任 ----------------
    {
        "id": "breach-normal-01",
        "clause_type": "违约责任",
        "kind": "normal",
        "text": "任何一方违反本合同约定的，应赔偿对方因此遭受的直接损失；违约金不足以弥补损失的，应就差额部分予以补足。",
    },
    {
        "id": "breach-normal-02",
        "clause_type": "违约责任",
        "kind": "normal",
        "text": "因一方违约导致合同目的不能实现的，另一方有权解除本合同，并要求违约方赔偿实际损失。",
    },
    {
        "id": "breach-risk-01",
        "clause_type": "违约责任",
        "kind": "risk",
        "risk_level": "高",
        "risk_sentence": "若{deliverer}逾期交付超过十五日，{payer}有权解除合同且不承担任何责任。",
        "risk_reason": "仅赋予一方单方解除权并免除其全部责任，双方权利义务明显不对等。",
        "revision_suggestion": "建议改为双方对等的解除条件，并为{deliverer}设置经催告后的合理补救期。",
    },
    {
        "id": "breach-risk-02",
        "clause_type": "违约责任",
        "kind": "risk",
        "risk_level": "高",
        "lead": "双方应严格履行本合同项下义务。",
        "risk_sentence": "{deliverer}违约的，应按合同总金额的百分之三百支付违约金；{payer}违约的，仅需返还已收款项。",
        "risk_reason": "违约金畸高且双方违约救济严重不对等，明显超出可预见的损失范围。",
        "revision_suggestion": "建议将违约金上限调整至合同总金额的百分之二十，并统一双方的违约救济标准。",
    },
    # ---------------- 赔偿与责任限制 ----------------
    {
        "id": "liab-normal-01",
        "clause_type": "赔偿与责任限制",
        "kind": "normal",
        "text": "除故意或重大过失情形外，任何一方就本合同承担的赔偿责任累计不超过合同总金额。",
    },
    {
        "id": "liab-normal-02",
        "clause_type": "赔偿与责任限制",
        "kind": "normal",
        "text": "任何一方因违约给对方造成损失的，赔偿范围以订立合同时可预见的直接损失为限。",
    },
    {
        "id": "liab-risk-01",
        "clause_type": "赔偿与责任限制",
        "kind": "risk",
        "risk_level": "高",
        "risk_sentence": "{deliverer}应就其履约行为产生的任何及全部损失向{payer}承担无限赔偿责任，包括间接损失、可得利益损失及第三方索赔。",
        "risk_reason": "约定无限赔偿责任并涵盖间接损失与可得利益，责任范围远超订立合同时可预见的范围。",
        "revision_suggestion": "建议设置以合同总金额为上限的责任限制条款，并明确排除间接损失与可得利益损失。",
    },
    {
        "id": "liab-risk-02",
        "clause_type": "赔偿与责任限制",
        "kind": "risk",
        "risk_level": "中",
        "risk_sentence": "本合同项下的责任限制约定在任何情形下均不适用，双方均不得主张责任限制。",
        "risk_reason": "责任限制被整体排除，与本合同其他条款的责任分配逻辑相互冲突。",
        "revision_suggestion": "建议保留责任限制条款，仅对故意或重大过失情形作除外约定。",
    },
    {
        "id": "liab-weak-01",
        "clause_type": "赔偿与责任限制",
        "kind": "weak",
        "weak_missing": "赔偿与责任限制",
        "risk_level": "低",
        "text": "双方应就违约行为造成的损失承担赔偿责任。",
        "risk_reason": "未约定赔偿范围与责任上限，赔偿范围可能被扩张解释至间接损失。",
        "revision_suggestion": "建议明确赔偿范围为直接损失，并设置与合同金额挂钩的责任上限。",
    },
    # ---------------- 保密 ----------------
    {
        "id": "conf-normal-01",
        "clause_type": "保密",
        "kind": "normal",
        "text": "双方应对因履行本合同知悉的对方商业秘密承担保密义务，未经对方书面同意不得向任何第三方披露，保密期限为合同终止后三年。",
    },
    {
        "id": "conf-normal-02",
        "clause_type": "保密",
        "kind": "normal",
        "text": "接收方应将保密信息的使用限于履行本合同之目的，并在本合同终止后按披露方要求返还或销毁全部保密信息载体。",
    },
    {
        "id": "conf-risk-01",
        "clause_type": "保密",
        "kind": "risk",
        "risk_level": "高",
        "risk_sentence": "接收方对保密信息承担永久保密义务，且保密范围包括披露方以任何形式提供的全部信息。",
        "risk_reason": "保密期限无终止点且保密范围无限扩张，接收方的义务无法预期亦难以履行。",
        "revision_suggestion": "建议将保密期限限定为合同终止后三至五年，并明确已公开信息、独立开发成果等排除情形。",
    },
    {
        "id": "conf-risk-02",
        "clause_type": "保密",
        "kind": "risk",
        "risk_level": "中",
        "lead": "双方应妥善保管因合作获取的保密信息。",
        "risk_sentence": "接收方违反保密义务的，应按每次违约向披露方支付五十万元违约金。",
        "risk_reason": "违约金按次计算且未设累计上限，与可能发生的实际损失缺乏对应关系。",
        "revision_suggestion": "建议改为按实际损失赔偿，或设置与合同金额挂钩的违约金累计上限。",
    },
    {
        "id": "conf-weak-01",
        "clause_type": "保密",
        "kind": "weak",
        "weak_missing": "保密",
        "risk_level": "中",
        "text": "接收方应对保密信息予以保密。",
        "risk_reason": "仅笼统约定保密义务，未明确保密信息范围、保密期限与违约救济，条款难以执行。",
        "revision_suggestion": "建议补充保密信息范围、保密期限、允许披露的例外情形及违约责任。",
    },
    # ---------------- 知识产权 ----------------
    {
        "id": "ip-normal-01",
        "clause_type": "知识产权",
        "kind": "normal",
        "text": "因履行本合同产生的交付成果，其著作权归{payer}所有；{deliverer}保留其在合同签订前已拥有的背景知识产权。",
    },
    {
        "id": "ip-normal-02",
        "clause_type": "知识产权",
        "kind": "normal",
        "text": "履行本合同过程中双方各自独立完成的改进成果归各自所有，不影响对方依本合同已取得的权利。",
    },
    {
        "id": "ip-risk-01",
        "clause_type": "知识产权",
        "kind": "risk",
        "risk_level": "高",
        "risk_sentence": "因履行本合同产生的全部知识产权（包括背景知识产权）均归{payer}所有，{deliverer}不得在其他项目中使用相关技术。",
        "risk_reason": "知识产权归属条款将交付方背景知识产权一并转移并限制其后续使用，超出本次交易目的。",
        "revision_suggestion": "建议区分背景知识产权与前景知识产权，仅约定前景成果归委托方，并保留交付方的通用技术复用权。",
    },
    {
        "id": "ip-risk-02",
        "clause_type": "知识产权",
        "kind": "risk",
        "risk_level": "中",
        "risk_sentence": "交付成果涉及第三方知识产权的，由{payer}自行承担全部侵权责任及相关费用。",
        "risk_reason": "将第三方侵权责任完全转移给接收方，与知识产权瑕疵担保的通常分配方式不符。",
        "revision_suggestion": "建议约定由{deliverer}保证交付成果不侵犯第三方权利，并承担相应的瑕疵担保责任。",
    },
    # ---------------- 期限终止与续约 ----------------
    {
        "id": "term-normal-01",
        "clause_type": "期限终止与续约",
        "kind": "normal",
        "text": "本合同有效期为一年，自双方签署之日起算；期满前三十日，任何一方均可书面通知对方不再续约。",
    },
    {
        "id": "term-normal-02",
        "clause_type": "期限终止与续约",
        "kind": "normal",
        "text": "本合同于双方义务履行完毕之日终止，终止不影响保密、赔偿及争议解决条款的效力。",
    },
    {
        "id": "term-risk-01",
        "clause_type": "期限终止与续约",
        "kind": "risk",
        "risk_level": "高",
        "risk_sentence": "本合同期满后自动续约一年，除非一方在期满前七日书面通知对方不再续约。",
        "risk_reason": "自动续约且不续约通知期仅七日，极易因疏忽导致非预期续约并产生持续付款义务。",
        "revision_suggestion": "建议将不续约通知期延长至三十日，并约定续约须经双方书面确认。",
    },
    {
        "id": "term-risk-02",
        "clause_type": "期限终止与续约",
        "kind": "risk",
        "risk_level": "中",
        "lead": "本合同期限届满后，双方应就未完成事项另行协商。",
        "risk_sentence": "{payer}有权随时单方终止本合同且无需承担任何违约责任，{deliverer}已投入的成本由{deliverer}自行承担。",
        "risk_reason": "单方任意终止权且免除全部责任，交付方的前期投入缺乏任何保障。",
        "revision_suggestion": "建议约定终止须提前三十日书面通知，并按已完成工作量结算，或约定合理的补偿机制。",
    },
    {
        "id": "term-weak-01",
        "clause_type": "期限终止与续约",
        "kind": "weak",
        "weak_missing": "期限终止与续约",
        "risk_level": "低",
        "text": "本合同自双方签署之日起生效。",
        "risk_reason": "未约定合同有效期、终止条件与续约机制，履行期限与退出安排均不明确。",
        "revision_suggestion": "建议补充合同有效期、终止条件、终止后的结算安排以及续约方式。",
    },
    # ---------------- 争议解决 ----------------
    {
        "id": "disp-normal-01",
        "clause_type": "争议解决",
        "kind": "normal",
        "text": "因本合同引起的争议，双方应友好协商解决；协商不成的，提交{payer}所在地有管辖权的人民法院诉讼解决。",
    },
    {
        "id": "disp-normal-02",
        "clause_type": "争议解决",
        "kind": "normal",
        "text": "双方因本合同发生争议的，可提交合同签订地有管辖权的人民法院诉讼解决，并适用中华人民共和国法律。",
    },
    {
        "id": "disp-risk-01",
        "clause_type": "争议解决",
        "kind": "risk",
        "risk_level": "中",
        "lead": "双方应本着诚信原则处理合同履行中的分歧。",
        "risk_sentence": "因本合同发生的争议，协商不成的，由{deliverer}所在地人民法院管辖。",
        "risk_reason": "管辖法院约定在对方所在地，争议发生时本方需异地应诉，显著增加维权成本。",
        "revision_suggestion": "建议改为本方所在地法院管辖，或约定双方所在地法院均有管辖权。",
    },
    {
        "id": "disp-risk-02",
        "clause_type": "争议解决",
        "kind": "risk",
        "risk_level": "高",
        "risk_sentence": "因本合同产生的任何争议，双方均放弃诉讼权利，且不得向任何机构申请仲裁或提起诉讼。",
        "risk_reason": "争议解决途径被完全排除，当事人权利无法获得救济，该约定本身也可能被认定无效。",
        "revision_suggestion": "建议明确约定诉讼或仲裁其中之一作为争议解决方式，并确定具体的管辖法院或仲裁机构。",
    },
    {
        "id": "disp-weak-01",
        "clause_type": "争议解决",
        "kind": "weak",
        "weak_missing": "争议解决",
        "risk_level": "中",
        "text": "因本合同发生争议的，双方应友好协商解决。",
        "risk_reason": "仅约定协商解决，未约定仲裁机构或管辖法院，协商不成时缺乏可执行的争议解决路径。",
        "revision_suggestion": "建议补充约定有管辖权的法院，或明确仲裁机构与仲裁规则。",
    },
    # ---------------- 不可抗力 ----------------
    {
        "id": "fm-normal-01",
        "clause_type": "不可抗力",
        "kind": "normal",
        "text": "因不可抗力导致不能履行本合同的，受影响方应及时通知对方并在合理期限内提供证明，可根据影响程度部分或全部免除责任。",
    },
    {
        "id": "fm-normal-02",
        "clause_type": "不可抗力",
        "kind": "normal",
        "text": "不可抗力事件持续超过九十日致使合同目的无法实现的，任何一方均有权书面通知对方解除本合同。",
    },
    {
        "id": "fm-risk-01",
        "clause_type": "不可抗力",
        "kind": "risk",
        "risk_level": "中",
        "risk_sentence": "不可抗力条款不适用于本合同，任何原因导致的迟延履行均不免除{deliverer}的违约责任。",
        "risk_reason": "排除不可抗力免责事由，将完全不可控的风险全部转由交付方承担。",
        "revision_suggestion": "建议保留不可抗力的通知、证明与免责机制，并明确不可抗力的定义范围。",
    },
    {
        "id": "fm-risk-02",
        "clause_type": "不可抗力",
        "kind": "risk",
        "risk_level": "低",
        "risk_sentence": "本合同所称不可抗力，仅指地震、洪水等自然灾害。",
        "risk_reason": "不可抗力定义过窄，未涵盖政府行为、疫情管制等常见情形，免责事由可能无法适用。",
        "revision_suggestion": "建议扩充不可抗力的定义范围，并保留通知、证明与减损义务的约定。",
    },
    # ---------------- 其他 ----------------
    {
        "id": "misc-normal-01",
        "clause_type": "其他",
        "kind": "normal",
        "text": "本合同未尽事宜，由双方另行协商并签订书面补充协议，补充协议与本合同具有同等效力。",
    },
    {
        "id": "misc-normal-02",
        "clause_type": "其他",
        "kind": "normal",
        "text": "本合同自双方加盖公章之日起生效，一式两份，双方各执一份，具有同等法律效力。",
    },
    {
        "id": "misc-risk-01",
        "clause_type": "其他",
        "kind": "risk",
        "risk_level": "中",
        "risk_sentence": "本合同任何条款如与双方此前达成的口头约定冲突，以口头约定为准。",
        "risk_reason": "以口头约定优先于书面合同，书面条款的效力处于不确定状态，举证亦困难。",
        "revision_suggestion": "建议删除该约定，并明确合同的完整性以及任何变更均须以书面形式作出。",
    },
    # ================= 类型专用条款（applies_to 生效时优先于通用条款）=================
    {
        "id": "pay-labor-01",
        "clause_type": "付款与发票",
        "kind": "normal",
        "applies_to": ["劳动与劳务"],
        "text": "{payer}应于每月十日前以银行转账方式向{deliverer}支付上月工资，并依法代扣代缴个人所得税。",
    },
    {
        "id": "pay-labor-add-01",
        "clause_type": "付款与发票",
        "kind": "normal",
        "applies_to": ["劳动与劳务"],
        "additive": True,
        "text": "工资标准、绩效奖金及调整机制以双方签署的岗位确认书为准，调整须经双方书面同意。",
    },
    {
        "id": "pay-labor-risk-01",
        "clause_type": "付款与发票",
        "kind": "risk",
        "applies_to": ["劳动与劳务"],
        "risk_level": "中",
        "risk_sentence": "{payer}有权根据经营情况单方调整{deliverer}的工资标准与工作岗位，{deliverer}应在收到通知后三日内到岗。",
        "risk_reason": "单方调岗调薪权未设任何限制，实质变更了劳动报酬与工作内容的核心约定。",
        "revision_suggestion": "建议约定调岗调薪须经双方协商一致并书面确认，或明确调整的合理事由与幅度上限。",
    },
    {
        "id": "pay-lease-01",
        "clause_type": "付款与发票",
        "kind": "normal",
        "applies_to": ["租赁"],
        "text": "{payer}应于每月五日前支付当月租金，逾期支付的按未付金额每日万分之五支付违约金。",
    },
    {
        "id": "pay-lease-add-01",
        "clause_type": "付款与发票",
        "kind": "normal",
        "applies_to": ["租赁"],
        "additive": True,
        "text": "租金不含水电、物业及公共能耗费用，该等费用由{payer}按实际发生额另行结算。",
    },
    {
        "id": "pay-lease-risk-01",
        "clause_type": "付款与发票",
        "kind": "risk",
        "applies_to": ["租赁"],
        "risk_level": "高",
        "risk_sentence": "{payer}应一次性支付全部租期租金，无论租赁物是否实际交付使用，已付租金均不予退还。",
        "risk_reason": "租金一次性全额预付且不因交付不能而退还，承租方承担全部履约与占有风险。",
        "revision_suggestion": "建议改为按月或按季支付，并约定租赁物未按约定交付时的租金减免与解除权。",
    },
    # ================= 可叠加条款（additive）=================
    # 同一 clause_type 需要出现第二次时只能使用这些模板：内容与首条互补而非互相矛盾，
    # 避免出现「两条争议解决分别约定不同管辖法院」这类不真实的合成样本。
    {
        "id": "pay-add-01",
        "clause_type": "付款与发票",
        "kind": "normal",
        "additive": True,
        "text": "双方应就每期款项单独核对发票，发票金额与实际验收金额不一致的，以验收确认金额为准。",
    },
    {
        "id": "deliv-add-01",
        "clause_type": "交付与验收",
        "kind": "normal",
        "additive": True,
        "text": "分批交付的，各批次应分别办理验收手续，前一批次的验收结果不影响后续批次的验收。",
    },
    {
        "id": "breach-add-01",
        "clause_type": "违约责任",
        "kind": "normal",
        "additive": True,
        "text": "一方违约时，守约方可书面催告其在十五日内纠正；逾期未纠正的，守约方可主张本合同约定的相应救济。",
    },
    {
        "id": "liab-add-01",
        "clause_type": "赔偿与责任限制",
        "kind": "normal",
        "additive": True,
        "text": "责任限制约定不适用于因故意或重大过失造成的损失，亦不影响守约方依本合同解除合同的权利。",
    },
    {
        "id": "conf-add-01",
        "clause_type": "保密",
        "kind": "normal",
        "additive": True,
        "text": "双方应确保其员工、关联方及外部顾问遵守本条保密义务，并对上述人员的违约行为承担责任。",
    },
    {
        "id": "ip-add-01",
        "clause_type": "知识产权",
        "kind": "normal",
        "additive": True,
        "text": "双方在履约中使用的自有商标、标识及既有软件仍归各自所有，本条约定的成果归属不影响该等权利。",
    },
    {
        "id": "term-add-01",
        "clause_type": "期限终止与续约",
        "kind": "normal",
        "additive": True,
        "text": "本合同终止不影响双方在终止前已发生的付款、赔偿及保密义务。",
    },
    {
        "id": "disp-add-01",
        "clause_type": "争议解决",
        "kind": "normal",
        "additive": True,
        "text": "争议解决期间，除争议事项本身外，双方应继续履行本合同其他条款。",
    },
    {
        "id": "fm-add-01",
        "clause_type": "不可抗力",
        "kind": "normal",
        "additive": True,
        "text": "主张不可抗力的一方应在事件发生后十五日内，提供事发地有关机构出具的证明文件。",
    },
    {
        "id": "misc-add-01",
        "clause_type": "其他",
        "kind": "normal",
        "additive": True,
        "text": "双方指定的联系人与送达地址以本合同首部记载为准，变更应提前五日书面通知对方。",
    },
]


def _index(kind: Kind) -> dict[str, list[dict]]:
    table: dict[str, list[dict]] = {}
    for tpl in CLAUSE_TEMPLATES:
        if tpl["kind"] == kind:
            table.setdefault(tpl["clause_type"], []).append(tpl)
    return table


NORMAL_BY_TYPE = _index("normal")
RISK_BY_TYPE = _index("risk")
WEAK_BY_TYPE = _index("weak")

# 首条（非叠加）与第二条（叠加）分开索引：同一 clause_type 出现第二次时只允许叠加模板
NORMAL_BASE_BY_TYPE = {
    ct: [t for t in tpls if not t.get("additive")] for ct, tpls in NORMAL_BY_TYPE.items()
}
ADDITIVE_BY_TYPE = {
    ct: [t for t in tpls if t.get("additive")] for ct, tpls in NORMAL_BY_TYPE.items()
}

RISK_CAPABLE_TYPES = [ct for ct in CLAUSE_TYPES if ct in RISK_BY_TYPE]
WEAK_CAPABLE_TYPES = [ct for ct in CLAUSE_TYPES if ct in WEAK_BY_TYPE]


def render(text: str, payer: str, deliverer: str) -> str:
    return text.replace("{payer}", payer).replace("{deliverer}", deliverer)


def library_stats() -> dict[str, int]:
    stats = {"normal": 0, "normal_additive": 0, "risk": 0, "weak": 0}
    for tpl in CLAUSE_TEMPLATES:
        if tpl["kind"] == "normal" and tpl.get("additive"):
            stats["normal_additive"] += 1
        else:
            stats[tpl["kind"]] += 1
    return stats


if __name__ == "__main__":
    import json

    print(json.dumps(library_stats(), ensure_ascii=False, indent=2))
    print("风险可用类型:", RISK_CAPABLE_TYPES)
    print("弱覆盖可用类型:", WEAK_CAPABLE_TYPES)
    for ct in CLAUSE_TYPES:
        print(
            f"  {ct:<10} normal={len(NORMAL_BASE_BY_TYPE.get(ct, []))}"
            f" additive={len(ADDITIVE_BY_TYPE.get(ct, []))}"
            f" risk={len(RISK_BY_TYPE.get(ct, []))}"
        )

