"""
数字人 MVP：Edge TTS 生成朗读音频（免 Key）。可直接替换为 DashScope/讯飞等国内 TTS，只需保持 text_to_speech_mp3 接口。
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import edge_tts

# 项目内默认头像，可替换为任意 PNG/JPG
AVATAR_REL = Path(__file__).resolve().parent / "assets" / "avatar_teacher.png"
DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"


async def _tts_to_mp3_bytes_async(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(text.strip(), voice)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


def text_to_speech_mp3(text: str, voice: str = DEFAULT_VOICE) -> bytes:
    if not text.strip():
        raise ValueError("朗读文本为空")
    return asyncio.run(_tts_to_mp3_bytes_async(text, voice))


def avatar_path() -> Path:
    return AVATAR_REL
