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


def clean_model_response(content: Any) -> str:
    """Extrae texto y elimina bloques <think>...</think>."""
    text = extract_text_content(content)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
