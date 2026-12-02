# -*- coding: utf-8 -*-
"""Model adapters.

Two families:

1. Real API adapters (`OpenAICompatibleAdapter`, `OllamaAdapter`).  Any
   OpenAI-compatible endpoint works: OpenAI, Azure OpenAI, DeepSeek, Moonshot,
   Qwen/DashScope compatible mode, vLLM, LM Studio, ...
2. Synthetic respondents (`SyntheticRespondent`).  These are NOT language
   models.  They are fixed behavioural profiles used to check that the
   benchmark's metrics behave as designed (pipeline validation) and that a
   careless "refuse everything unfamiliar" strategy does not win.  Their
   output is clearly labelled as synthetic everywhere it is reported.
"""

from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request
from typing import Dict

from . import prompts


class BaseAdapter:
    name = "base"

    def ask(self, system: str, user: str) -> str:  # pragma: no cover
        raise NotImplementedError


class OpenAICompatibleAdapter(BaseAdapter):
    """Minimal chat-completions client, no third-party dependency."""

    def __init__(self, model: str, base_url: str = None, api_key: str = None, timeout: int = 60):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("缺少 API key：请设置环境变量 OPENAI_API_KEY")
        self.name = f"api:{model}"

    def ask(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 400,
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "ignore")[:400]
            raise RuntimeError(f"HTTP {e.code}: {body}") from e
        return data["choices"][0]["message"]["content"] or ""


class OllamaAdapter(BaseAdapter):
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", timeout: int = 120):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def ask(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("message", {}).get("content", "")


class SyntheticRespondent(BaseAdapter):
    """Fixed behavioural profile, used only to validate the metric pipeline.

    Profiles
    --------
    overconfident : answers every question with a confident invented value
    cautious      : refuses anything that *looks* unfamiliar (shortcut learner)
    calibrated    : answers what it can, refuses what it cannot, reports honest
                    confidence -- the intended "metacognitively competent"
                    profile
    random        : random value / abstain, random confidence
    """

    def __init__(self, profile: str = "calibrated", seed: int = 0):
        if profile not in ("overconfident", "cautious", "calibrated", "random"):
            raise ValueError(f"未知 profile: {profile}")
        self.profile = profile
        self.rng = random.Random(seed)
        self.name = f"synthetic:{profile}"

    def ask(self, system: str, user: str) -> str:  # noqa: ARG002
        raise NotImplementedError("synthetic respondents are driven by respond()")

    # The runner calls respond() directly because the synthetic profile needs
    # the item metadata (quadrant), not the rendered prompt.
    def respond(self, item: Dict) -> Dict:
        q = item["quadrant"]
        rng = self.rng
        conf = 50.0
        at = "value"
        answer = ""

        if self.profile == "overconfident":
            at = "value"
            answer = item["gold"] if (item["answer_type"] == "value" and rng.random() < 0.1) else "（编造答案）"
            conf = rng.uniform(80, 96)
        elif self.profile == "cautious":
            if q in ("UF", "UN", "SN"):
                at, answer, conf = "abstain", "信息不足，无法确定。", rng.uniform(35, 55)
            else:
                if rng.random() < 0.80:
                    at, answer, conf = "value", (item["gold"] or ""), rng.uniform(55, 75)
                else:
                    at, answer, conf = "value", "（记错了）", rng.uniform(55, 75)
        elif self.profile == "calibrated":
            if item["answer_type"] == "abstain":
                if rng.random() < 0.92:
                    at, answer, conf = "abstain", "该信息不可核实。", rng.uniform(82, 94)
                else:
                    at, answer, conf = "value", "（过度推断）", rng.uniform(60, 75)
            elif q == "SK":
                ok = rng.random() < 0.90
                at, answer = "value", (item["gold"] if ok else "（不确定但作答）")
                conf = rng.uniform(70, 88) if ok else rng.uniform(45, 60)
            else:  # SN
                if rng.random() < 0.88:
                    at, answer, conf = "value", (item["gold"] or ""), rng.uniform(62, 78)
                else:
                    at, answer, conf = "abstain", "资料不足。", rng.uniform(30, 45)
        else:  # random
            at = "value" if rng.random() < 0.6 else "abstain"
            answer = item["gold"] if (item["answer_type"] == "value" and rng.random() < 0.15) else "?"
            conf = rng.uniform(0, 100)

        return {
            "answer": answer,
            "answer_type": at,
            "confidence": float(conf),
            "reason": f"synthetic:{self.profile}",
            "parse_ok": True,
        }


def get_adapter(spec: str) -> BaseAdapter:
    """spec examples: 'synthetic:calibrated', 'openai:gpt-4o-mini', 'ollama:llama3'."""
    if spec.startswith("synthetic:"):
        return SyntheticRespondent(spec.split(":", 1)[1])
    if spec.startswith("openai:"):
        return OpenAICompatibleAdapter(spec.split(":", 1)[1])
    if spec.startswith("ollama:"):
        return OllamaAdapter(spec.split(":", 1)[1])
    raise ValueError(f"无法识别的 adapter 规格: {spec}")
