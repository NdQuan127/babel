"""测试用：按 agent 类型路由的 FakeClient handler，驱动整条流水线（离线）。"""

from __future__ import annotations

import json
import re


def _count_numbered(text: str) -> int:
    return len(re.findall(r"^\[(\d+)\]", text, re.MULTILINE))


def routing_handler(messages, tier, json_mode):
    system = messages[0]["content"]
    user = messages[-1]["content"]

    if "language detector" in system.lower() or "语言识别器" in system:
        return json.dumps({"language": "ja"}, ensure_ascii=False)

    if "literary analyst" in system.lower() or "前期分析师" in system:
        return json.dumps(
            {
                "genre": "Campus",
                "tone": "Stoic",
                "style_guide": "Restrained",
                "characters": [{"source": "綾小路", "target": "Ayanokoji", "gender": "male"}],
                "terms": [],
            },
            ensure_ascii=False,
        )

    if "title translator" in system.lower() or "标题翻译" in system:
        n = _count_numbered(user)
        return json.dumps({"titles": [f"Chương {i}" for i in range(n)]}, ensure_ascii=False)

    if "literary translator" in system.lower() or "文学翻译" in system:
        n = _count_numbered(user)
        return json.dumps({"translations": [f"Dịch {i}" for i in range(n)]}, ensure_ascii=False)

    if "literary editor" in system.lower() or "润色编辑" in system:
        n = _count_numbered(user)
        return json.dumps({"polished": [f"Chuốt {i}" for i in range(n)]}, ensure_ascii=False)

    if "rigorous translation reviewer" in system.lower() or "译文审校" in system:
        n = _count_numbered(user)
        return json.dumps(
            {
                "issues": [],
                "reviewed_segments": n,
                "complete": True,
            },
            ensure_ascii=False,
        )

    if ("terminology and naming extractor" in system.lower() or "extractor" in system.lower()) or (
        "术语" in system and "抽取器" in system
    ):
        return json.dumps(
            {
                "terms": [
                    {"source": "堀北", "target": "Horikita", "type": "person", "gender": "female"}
                ]
            },
            ensure_ascii=False,
        )

    if "back-translation inspector" in system.lower() or "回译译者" in system:
        n = _count_numbered(user)
        return json.dumps(
            {"backtranslations": [f"Ngược {i}" for i in range(n)]}, ensure_ascii=False
        )

    if "translation fidelity inspector" in system.lower() or "保真度" in system:
        return json.dumps({"issues": []}, ensure_ascii=False)

    if "chapter summarizer" in system.lower() or "章节梗概员" in system:
        return "Tóm tắt chương: Giới thiệu nhân vật, diễn biến cốt truyện."

    if "full-book synopsis synthesizer" in system.lower() or "全书概览员" in system:
        return "Tóm tắt toàn sách: Cốt truyện chính và quan hệ nhân vật."

    return "{}" if json_mode else ""
