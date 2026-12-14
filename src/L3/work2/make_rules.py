"""L3 作业2：构造带条件、否定、例外的英文规则句，以及可程序核查的中文关键词。"""

from __future__ import annotations

import json
from pathlib import Path

RULES = [
    {
        "en": "Only authorized personnel may enter the restricted area with a valid access badge, except maintenance staff accompanied by security.",
        "terms": ["授权人员", "限制区域", "门禁卡"],
        "patterns": ["只有|仅", "除非"],
    },
    {
        "en": "Visitors must not enter the laboratory unless a supervisor approves the request in writing.",
        "terms": ["访客", "实验室", "主管"],
        "patterns": ["不得|禁止|不允许", "除非"],
    },
    {
        "en": "Contractors may access the server room only after completing safety training, and they must be accompanied at all times.",
        "terms": ["承包商", "机房", "安全培训"],
        "patterns": ["只有|仅", "必须|全程"],
    },
    {
        "en": "Staff are not permitted to remove confidential documents from the office without prior authorization.",
        "terms": ["员工", "机密文件", "办公室", "授权"],
        "patterns": ["不得|禁止|不允许", "未经|没有"],
    },
    {
        "en": "If the alarm sounds, all personnel shall leave the building immediately, except emergency responders.",
        "terms": ["警报", "人员", "大楼", "应急人员"],
        "patterns": ["如果|当", "立即|马上", "除"],
    },
    {
        "en": "Temporary badges expire after 24 hours and cannot be renewed without manager approval.",
        "terms": ["临时", "门禁卡", "24|二十四", "经理"],
        "patterns": ["过期|失效", "未经|没有"],
    },
    {
        "en": "Members of the public may view the exhibition free of charge, but photography is prohibited in the gallery.",
        "terms": ["公众", "展览", "免费", "摄影|拍照"],
        "patterns": ["但", "禁止|不得"],
    },
    {
        "en": "All deliveries must be inspected at the loading dock before they are accepted.",
        "terms": ["所有", "货物", "装卸|装卸区", "检查"],
        "patterns": ["必须", "之前|前"],
    },
    {
        "en": "Employees who fail to complete the training by Friday will lose access to the system.",
        "terms": ["员工", "培训", "周五|星期五", "系统"],
        "patterns": ["未|没有", "失去|无法"],
    },
    {
        "en": "The medical records may be shared only with the patient's written consent, unless required by law.",
        "terms": ["病历", "患者", "书面同意"],
        "patterns": ["只有|仅", "除非", "法律"],
    },
    {
        "en": "No one may smoke in the warehouse, including during breaks.",
        "terms": ["任何人|无人", "仓库", "吸烟"],
        "patterns": ["不得|禁止|不允许", "包括"],
    },
    {
        "en": "Vehicles without a parking permit will be towed at the owner's expense.",
        "terms": ["车辆", "停车许可证", "拖走|拖车", "车主"],
        "patterns": ["没有|无", "费用"],
    },
]


def main() -> None:
    out = Path("data/l3_rules")
    out.mkdir(parents=True, exist_ok=True)
    (out / "rules.json").write_text(
        json.dumps(RULES, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {len(RULES)} rules to {out/'rules.json'}")
    print(json.dumps(RULES[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
