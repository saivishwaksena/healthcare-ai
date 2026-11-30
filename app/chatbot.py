"""Orchestrates one chat turn:

  user text + image
     -> safety red-flag check (rule-based)
     -> image -> text findings (multimodal LLM)
     -> query building (text + image findings + recent context)
     -> FAISS semantic retrieval (RAG)
     -> multimodal LLM generation with context + chat history (JSON)
     -> validation + safety post-processing
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict

from . import config
from .knowledge_base import get_kb
from .llm import OfflineProvider, get_provider, parse_json
from .prompts import SYSTEM_PROMPT, build_user_turn
from .safety import DISCLAIMER, check_red_flags

log = logging.getLogger(__name__)

URGENCY_ORDER = ["self_care", "consult_doctor", "urgent", "emergency"]
LIKELIHOODS = {"high", "medium", "low"}


class ChatSession:
    def __init__(self):
        self.history: list[dict] = []          # [{"role": "user"|"assistant", "content": str}]
        self.created = time.time()
        self.turns = 0
        self.conditions_seen: dict[str, str] = {}
        self.highest_urgency = "self_care"


class HealthChatbot:
    def __init__(self):
        self.kb = get_kb()
        self.llm = get_provider()
        self.sessions: dict[str, ChatSession] = defaultdict(ChatSession)
        log.info("Chatbot ready. LLM provider: %s", self.llm.name)

    # ------------------------------------------------------------ helpers
    def _retrieval_query(self, session: ChatSession, text: str, image_findings: str) -> str:
        query = " ".join(p for p in [text, image_findings] if p)
        # Short follow-ups ("it started 3 days ago") need the earlier context to retrieve well.
        if len(text.split()) < 8:
            prev_user = [m["content"] for m in session.history if m["role"] == "user"][-2:]
            query = " ".join(prev_user + [query])
        return query.strip()

    @staticmethod
    def _format_context(sources: list[dict]) -> str:
        return "\n\n".join(
            f"[S{i + 1}] {s['document']} > {s['section']}\n{s['text']}" for i, s in enumerate(sources)
        )

    @staticmethod
    def _validate(data: dict) -> dict:
        def str_list(key, limit):
            vals = data.get(key) or []
            if isinstance(vals, str):
                vals = [vals]
            return [str(v).strip() for v in vals if str(v).strip()][:limit]

        conditions = []
        for c in (data.get("possible_conditions") or [])[:4]:
            if isinstance(c, dict) and c.get("name"):
                lk = str(c.get("likelihood", "medium")).lower()
                conditions.append({
                    "name": str(c["name"]).strip(),
                    "likelihood": lk if lk in LIKELIHOODS else "medium",
                    "reason": str(c.get("reason", "")).strip(),
                })
        urgency = str(data.get("urgency", "consult_doctor")).lower().strip()
        obs = data.get("image_observations")
        return {
            "summary": str(data.get("summary", "")).strip(),
            "urgency": urgency if urgency in URGENCY_ORDER else "consult_doctor",
            "urgency_reason": str(data.get("urgency_reason", "") or "").strip(),
            "image_observations": str(obs).strip() if obs and str(obs).lower() != "null" else None,
            "possible_conditions": conditions,
            "follow_up_questions": str_list("follow_up_questions", 3),
            "recommendations": str_list("recommendations", 5),
            "warning_signs": str_list("warning_signs", 4),
        }

    @staticmethod
    def _history_entry(result: dict) -> str:
        """Compact text version of the assistant reply, kept in chat history."""
        conds = ", ".join(c["name"] for c in result["possible_conditions"]) or "none"
        qs = " ".join(result["follow_up_questions"])
        return f"{result['summary']}\n(Conditions considered: {conds}. Urgency: {result['urgency']}. Asked: {qs})"

    # ------------------------------------------------------------ main entry
    @staticmethod
    def _clean_history(raw) -> list[dict]:
        """History sent by the browser (stateless mode, used on Vercel)."""
        out = []
        for m in raw if isinstance(raw, list) else []:
            if isinstance(m, dict) and m.get("role") in {"user", "assistant"} and isinstance(m.get("content"), str):
                out.append({"role": m["role"], "content": m["content"][:3000]})
        return out[-config.MAX_HISTORY_TURNS * 2:]

    def chat(self, session_id: str, text: str, image: dict | None = None, client_history=None) -> dict:
        t0 = time.time()
        session = self.sessions[session_id]
        if client_history is not None:
            # Serverless instances don't share memory, so the browser is the source of truth.
            session.history = self._clean_history(client_history)
        text = (text or "").strip()
        timings = {}

        # 1. Rule-based red-flag screen (runs even if the LLM fails)
        red_flag = check_red_flags(text)

        # 2. Image -> text findings (used to improve retrieval)
        image_findings = ""
        if image and self.llm.supports_vision:
            try:
                t = time.time()
                image_findings = self.llm.describe_image(image, text)
                timings["image_analysis_ms"] = int((time.time() - t) * 1000)
            except Exception as exc:
                log.warning("Image description failed: %s", exc)

        # 3. Retrieval
        t = time.time()
        query = self._retrieval_query(session, text, image_findings)
        search_error = None
        try:
            sources = self.kb.search(query) if query else []
        except Exception as exc:  # e.g. embedding API down / out of credit
            log.exception("Retrieval failed")
            sources, search_error = [], f"Knowledge-base search failed: {exc}"[:300]
        timings["retrieval_ms"] = int((time.time() - t) * 1000)

        # 4. Generation
        if isinstance(self.llm, OfflineProvider):
            self.llm.last_sources = sources
        user_turn = build_user_turn(text, self._format_context(sources), image_findings, bool(image))
        history = session.history[-config.MAX_HISTORY_TURNS * 2:]
        error = None
        t = time.time()
        try:
            raw = self.llm.generate(SYSTEM_PROMPT, history, user_turn, image)
            result = self._validate(parse_json(raw))
        except Exception as exc:
            log.exception("LLM generation failed")
            error = f"AI model error: {getattr(exc, 'message', None) or exc}"[:220]
            fallback = OfflineProvider()
            fallback.last_sources = sources
            result = self._validate(parse_json(fallback.generate(SYSTEM_PROMPT, history, user_turn, image)))
            result["summary"] = ("⚠️ The AI model could not be reached, so this answer was built directly "
                                 "from the knowledge base. " + result["summary"])
        timings["generation_ms"] = int((time.time() - t) * 1000)

        # 5. Safety post-processing: a detected red flag can only raise urgency
        result["model_urgency"] = result["urgency"]  # before the rule layer (kept for evaluation)
        if red_flag:
            if red_flag["category"] != "self_harm":
                result["urgency"] = "emergency"
            result["alert"] = red_flag["message"]
            result["alert_category"] = red_flag["category"]
        else:
            result["alert"] = None
            result["alert_category"] = None

        # 6. Update session memory + stats
        user_hist = text + (" [image attached]" if image else "")
        if image_findings:
            user_hist += f" (image findings: {image_findings})"
        new_turns = [
            {"role": "user", "content": user_hist or "[image attached]"},
            {"role": "assistant", "content": self._history_entry(result)},
        ]
        session.history += new_turns
        session.turns += 1
        for c in result["possible_conditions"]:
            session.conditions_seen[c["name"]] = c["likelihood"]
        if URGENCY_ORDER.index(result["urgency"]) > URGENCY_ORDER.index(session.highest_urgency):
            session.highest_urgency = result["urgency"]

        timings["total_ms"] = int((time.time() - t0) * 1000)
        return {
            **result,
            "sources": [
                {"id": f"S{i + 1}", "document": s["document"], "section": s["section"],
                 "score": s["score"], "text": s["text"]}
                for i, s in enumerate(sources)
            ],
            "image_findings": image_findings or None,
            "provider": self.llm.name,
            "history_append": new_turns,
            "timings": timings,
            "error": error or search_error,
            "disclaimer": DISCLAIMER,
            "session": self.session_summary(session_id),
        }

    def session_summary(self, session_id: str) -> dict:
        s = self.sessions[session_id]
        return {
            "turns": s.turns,
            "highest_urgency": s.highest_urgency,
            "conditions_seen": [{"name": k, "likelihood": v} for k, v in s.conditions_seen.items()],
        }

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
