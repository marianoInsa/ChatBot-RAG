import re
from typing import Any


def extract_text_content(content: Any) -> str:
    """Normaliza contenido de AIMessage (str o lista de bloques) a texto plano."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


def strip_markdown(text: str) -> str:
    """Elimina sintaxis Markdown residual preservando símbolos de dominio (#HEX, precios, emails)."""
    cleaned = re.sub(r"```(?:[a-zA-Z0-9_-]+)?\n?(.*?)```", r"\1", text, flags=re.DOTALL)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        lambda m: m.group(1) if m.group(2) in m.group(1) else f"{m.group(1)} ({m.group(2)})",
        cleaned,
    )
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*•]\s+", "", cleaned)
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.+?)__", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def clean_model_response(content: Any) -> str:
    """Extrae texto, elimina bloques <think>...</think> y normaliza a texto plano."""
    text = extract_text_content(content)
    without_think = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return strip_markdown(without_think)
