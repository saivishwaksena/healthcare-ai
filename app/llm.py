"""Multimodal LLM providers behind one small interface.

Every provider implements:
    describe_image(image_bytes, mime, note) -> str
    generate(system, history, user_turn, image) -> str   (JSON string)
"""
from __future__ import annotations

import base64
import json
import logging
import re

from . import config
from .prompts import IMAGE_DESCRIPTION_PROMPT

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


# ------------------------------------------------------------------ Gemini
class GeminiProvider:
    name = "gemini"
    supports_vision = True

    def __init__(self):
        if not config.GEMINI_API_KEY:
            raise LLMError("GEMINI_API_KEY is not set")
        from google import genai
        from google.genai import types

        self.types = types
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.model = config.GEMINI_MODEL

    def _image_part(self, image):
        return self.types.Part.from_bytes(data=image["bytes"], mime_type=image["mime"])

    def describe_image(self, image: dict, note: str) -> str:
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[self._image_part(image), IMAGE_DESCRIPTION_PROMPT.format(note=note or "none")],
            config=self.types.GenerateContentConfig(temperature=0.2),
        )
        return (resp.text or "").strip()

    def generate(self, system: str, history: list[dict], user_turn: str, image: dict | None) -> str:
        t = self.types
        contents = [
            t.Content(role="user" if m["role"] == "user" else "model", parts=[t.Part.from_text(text=m["content"])])
            for m in history
        ]
        parts = [t.Part.from_text(text=user_turn)]
        if image:
            parts.insert(0, self._image_part(image))
        contents.append(t.Content(role="user", parts=parts))
        resp = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=t.GenerateContentConfig(
                system_instruction=system,
                temperature=config.LLM_TEMPERATURE,
                response_mime_type="application/json",
            ),
        )
        return resp.text or ""


# ------------------------------------------------------------------ OpenAI-compatible
class OpenAICompatibleProvider:
    """One client for every OpenAI-compatible API: OpenAI, xAI Grok, Groq, Ollama."""

    supports_vision = True

    def __init__(self, name: str, api_key: str, model: str, base_url: str | None = None,
                 key_var: str = "OPENAI_API_KEY"):
        if not api_key and not base_url:
            raise LLMError(f"{key_var} is not set")
        from openai import OpenAI

        self.name = name
        self.model = model
        self.client = OpenAI(api_key=api_key or "ollama", base_url=base_url, timeout=60)

    @staticmethod
    def _image_block(image):
        b64 = base64.b64encode(image["bytes"]).decode()
        return {"type": "image_url", "image_url": {"url": f"data:{image['mime']};base64,{b64}"}}

    def describe_image(self, image: dict, note: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": IMAGE_DESCRIPTION_PROMPT.format(note=note or "none")},
                self._image_block(image),
            ]}],
        )
        return (resp.choices[0].message.content or "").strip()

    def generate(self, system: str, history: list[dict], user_turn: str, image: dict | None) -> str:
        content = [{"type": "text", "text": user_turn}]
        if image:
            content.append(self._image_block(image))
        messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": content}]
        kwargs = dict(model=self.model, temperature=config.LLM_TEMPERATURE, messages=messages)
        try:
            resp = self.client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
        except Exception:  # some compatible servers do not support JSON mode
            resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""


# ------------------------------------------------------------------ Offline
class OfflineProvider:
    """No LLM: builds a structured answer directly from retrieved passages.

    Lets the whole app run (and be demonstrated) without any API key.
    """

    name = "offline"
    supports_vision = False

    def __init__(self):
        self.last_sources: list[dict] = []

    def describe_image(self, image, note):
        return ""

    @staticmethod
    def _field(text: str, label: str) -> list[str]:
        m = re.search(rf"{label}[^:]*:\s*(.+?)(?=\n[A-Z][\w ()/–-]*:|\Z)", text, flags=re.S | re.I)
        if not m:
            return []
        items = re.split(r"(?<=[.])\s+", m.group(1).strip())
        out = []
        for i in items:
            i = i.strip().rstrip(".")
            if len(i) > 3:
                out.append(i[0].upper() + i[1:] + ".")
        return out

    def generate(self, system, history, user_turn, image) -> str:
        src = self.last_sources
        if not src:
            data = {
                "summary": "I couldn't find information about that in my medical knowledge base. "
                           "Could you describe your symptoms in a bit more detail?",
                "urgency": "consult_doctor",
                "urgency_reason": "Not enough information to assess; a doctor can help if you're worried.",
                "image_observations": None, "possible_conditions": [],
                "follow_up_questions": ["What symptoms do you have?", "How long have you had them?"],
                "recommendations": [], "warning_signs": [],
            }
            return json.dumps(data)

        top = src[0]
        conditions = [
            {"name": s["section"], "likelihood": "medium" if i == 0 else "low",
             "reason": f"Closest match #{i + 1} in the knowledge base (similarity {s['score']:.2f}) [S{i + 1}]."}
            for i, s in enumerate(src[:3])
        ]
        recs = (self._field(top["text"], "Self-care") or self._field(top["text"], "Action")
                or self._field(top["text"], "Management") or self._field(top["text"], "First aid"))[:4]
        warns = (self._field(top["text"], "Red flags") or self._field(top["text"], "Warning signs")
                 or self._field(top["text"], "When to see a doctor"))[:4]
        text_all = " ".join(s["text"].lower() for s in src[:1])
        urgency = "emergency" if "category: emergency" in text_all else "consult_doctor"
        data = {
            "summary": f"Based on what you described, the closest match in the knowledge base is "
                       f"**{top['section']}** [S1]. This is offline mode (no AI model connected), so the answer "
                       f"is assembled directly from the reference text.",
            "urgency": urgency,
            "urgency_reason": "Offline mode cannot fully assess severity, so a cautious level is shown.",
            "image_observations": "Image analysis requires an AI model. Add an API key to enable it." if image else None,
            "possible_conditions": conditions,
            "follow_up_questions": [
                "How long have you had these symptoms?",
                "Do you have a fever, and how high is it?",
                "Do you have any existing medical conditions or take regular medicines?",
            ],
            "recommendations": recs,
            "warning_signs": warns,
        }
        return json.dumps(data)


# ------------------------------------------------------------------ factory
def get_provider():
    c = config
    factories = {
        "openai": lambda: OpenAICompatibleProvider("openai", c.OPENAI_API_KEY, c.OPENAI_MODEL, c.OPENAI_BASE_URL),
        "grok": lambda: OpenAICompatibleProvider("grok", c.XAI_API_KEY, c.XAI_MODEL, c.XAI_BASE_URL, "XAI_API_KEY"),
        "groq": lambda: OpenAICompatibleProvider("groq", c.GROQ_API_KEY, c.GROQ_MODEL, c.GROQ_BASE_URL, "GROQ_API_KEY"),
        "gemini": GeminiProvider,
    }
    factory = factories.get(c.LLM_PROVIDER)
    if factory:
        try:
            return factory()
        except Exception as exc:
            log.warning("%s provider unavailable: %s — using offline mode.", c.LLM_PROVIDER, exc)
    return OfflineProvider()


def parse_json(raw: str) -> dict:
    """Robustly extract a JSON object from an LLM reply."""
    raw = (raw or "").strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()  # reasoning models (e.g. Qwen 3)
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {"summary": raw or "Sorry, I couldn't generate a response.", "_unparsed": True}
