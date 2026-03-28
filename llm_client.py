"""
国内兼容 OpenAI 协议的 Chat API 客户端（默认 DeepSeek，可改 base_url 对接通义/智谱等）。

隐私与费用：请求仅发送本题统计与题干选项，不建议在 Prompt 中粘贴学生姓名；同一数据集+题目会由 app 侧 session 缓存，减少重复计费。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
REQUEST_TIMEOUT = 120.0


def question_data_fingerprint(raw: pd.DataFrame, question_id: str) -> str:
    sub = raw[raw["question_id"] == question_id].copy()
    if sub.empty:
        return hashlib.sha256(b"").hexdigest()[:32]
    sub = sub.sort_values(["student_id", "submit_time"])
    # 指纹包含作答记录但不包含姓名列，减少误缓存且略保护隐私
    cols = [c for c in sub.columns if c != "student_name"]
    payload = sub[cols].to_csv(index=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def build_analysis_messages(
    selected_q: str,
    raw: pd.DataFrame,
    distractor_rows: pd.DataFrame,
    overview_snippets: Dict[str, Any],
) -> List[Dict[str, str]]:
    meta = raw[raw["question_id"] == selected_q].iloc[0]
    sub = raw[raw["question_id"] == selected_q]
    total = len(sub)
    wrong_n = int(sub["wrong_flag"].sum())
    opt_counts = sub["student_option"].value_counts().to_dict()
    opt_counts_serializable = {str(k): int(v) for k, v in opt_counts.items()}

    distractor_list: List[Dict[str, Any]] = []
    if distractor_rows is not None and len(distractor_rows):
        dr = distractor_rows[distractor_rows["题目ID"] == selected_q]
        for _, r in dr.iterrows():
            distractor_list.append(
                {
                    "错误选项": r.get("错误选项", ""),
                    "错误选项内容": r.get("错误选项内容", ""),
                    "错误人数": int(r.get("错误人数", 0)),
                    "错误占本题错题比": float(r.get("错误占比", 0)),
                    "规则基线误因": r.get("常见误因", ""),
                }
            )

    context = {
        "题目ID": selected_q,
        "知识点": str(meta.get("knowledge_point", "")),
        "难度档": str(meta.get("difficulty_group", "")),
        "题干": str(meta.get("question_text", "")),
        "选项A": str(meta.get("option_a", "")),
        "选项B": str(meta.get("option_b", "")),
        "选项C": str(meta.get("option_c", "")),
        "选项D": str(meta.get("option_d", "")),
        "正确答案": str(meta.get("correct_option", "")),
        "本题作答人次": total,
        "本题错题人次": wrong_n,
        "各选项选择人数": opt_counts_serializable,
        "错误选项统计": distractor_list,
        "班级概况": overview_snippets,
    }

    system = (
        "你是一名资深中学教研员，擅长从认知心理学角度诊断选择题错因并给出可操作的课堂讲评。"
        "请严格根据提供的题干与选项全文、人数统计进行推断，不要编造未出现的信息。"
        "输出必须使用简体中文，且严格使用下列 Markdown 二级标题组织（不要省略标题）：\n"
        "## 错选心理路径\n"
        "## 与正确概念的混淆点\n"
        "## 课堂口述讲评（用于朗读）\n"
        "（本小节用第一人称或「同学们」等口语，2～4 句，适合直接朗读，勿用表格）\n"
        "## 口头追问与变式方向\n"
    )

    user = (
        "请基于以下结构化数据完成深度错题与学情分析。若本题无错题，请说明共性掌握较好并给出巩固建议。\n"
        + json.dumps(context, ensure_ascii=False, indent=2)
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def chat_complete(
    messages: List[Dict[str, str]],
    *,
    api_key: str,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    key = api_key.strip()
    if not key:
        raise ValueError("未配置 API Key")

    base = (base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    m = model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL
    url = f"{base}/chat/completions"

    payload = {
        "model": m,
        "messages": messages,
        "temperature": 0.6,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
        resp = client.post(url, headers=headers, json=payload)

    try:
        data = resp.json()
    except Exception as exc:
        raise RuntimeError(f"API 返回非 JSON（HTTP {resp.status_code}）: {resp.text[:500]}") from exc

    if resp.status_code >= 400:
        err = data.get("error", data) if isinstance(data, dict) else data
        raise RuntimeError(f"API 错误 HTTP {resp.status_code}: {err}")

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"API 无 choices 字段: {json.dumps(data, ensure_ascii=False)[:800]}")

    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if not content:
        raise RuntimeError("API 返回空 content")
    return str(content).strip()


def extract_script_for_tts(markdown_text: str) -> str:
    """
    从模型 Markdown 中取出「课堂口述讲评」小节供 TTS；缺失则退回全文（截断过长）。
    """
    text = markdown_text.strip()
    m = re.search(
        r"##\s*课堂口述讲评（用于朗读）\s*\n+([\s\S]*?)(?=\n##\s|\Z)",
        text,
    )
    if m:
        body = m.group(1).strip()
        lines = [ln for ln in body.splitlines() if not ln.strip().startswith("#")]
        body = "\n".join(lines).strip()
        if body:
            return _truncate(body, 2500)

    return _truncate(text, 2500)


def _truncate(s: str, max_chars: int) -> str:
    s = s.strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1] + "…"
