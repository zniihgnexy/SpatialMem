"""Minimal OpenAI-compatible chat client: disk cache, outage retry, spend log.

Every benchmark script that talks to a hosted model goes through this class.
Identical requests are served from a disk cache, so re-runs are free and
deterministic, and every real call is appended to a spend log.

Configuration (environment variables, or the repository-level ``.env``):

    OPENROUTER_API_KEY    needed for any request that is not already cached;
                          the key is never printed or logged
    SPATIALMEM_LLM_URL    chat-completions endpoint; defaults to OpenRouter, so
                          model names are OpenRouter ids ("openai/gpt-4o-mini")
    https_proxy           honoured as usual if your machine needs a proxy

On connection errors the client sleeps and retries (60 s steps, up to 30 min)
instead of crashing, so long runs survive a flaky network.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import List, Optional

import requests

from . import paths  # noqa: F401  (loads the repository-level .env)

API_URL = os.environ.get("SPATIALMEM_LLM_URL",
                         "https://openrouter.ai/api/v1/chat/completions")

# USD per 1M tokens (input, output); used only for the spend summary.
PRICES = {"openai/gpt-4o-mini": (0.15, 0.60)}

NETWORK_SLEEP_S = 60
NETWORK_MAX_WAIT_S = 30 * 60
HTTP_RETRIES = 8


class LLMError(RuntimeError):
    pass


def _load_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise LLMError(
            "OPENROUTER_API_KEY is not set. Export it or put it in the .env "
            "file at the repository root (see .env.example).")
    return key


class LLMClient:
    def __init__(self, cache_dir: str, spend_path: Optional[str] = None,
                 model: str = "openai/gpt-4o-mini"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.spend_path = spend_path or os.path.join(cache_dir, "spend.jsonl")
        self.model = model
        self.run_usage = {"prompt_tokens": 0, "completion_tokens": 0,
                          "calls": 0, "cache_hits": 0}
        # read lazily: requests served from the cache need no key at all
        self._key = os.environ.get("OPENROUTER_API_KEY", "")

    # ------------------------------------------------------------- cache ----

    def _cache_path(self, payload: dict) -> str:
        blob = json.dumps(payload, sort_keys=True).encode()
        return os.path.join(self.cache_dir,
                            hashlib.sha256(blob).hexdigest()[:32] + ".json")

    # -------------------------------------------------------------- call ----

    def chat(self, messages: List[dict], model: Optional[str] = None,
             temperature: float = 0.0, max_tokens: int = 800,
             json_mode: bool = False) -> str:
        model = model or self.model
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        cpath = self._cache_path(payload)
        if os.path.isfile(cpath):
            try:
                with open(cpath) as f:
                    cached = json.load(f)
                self.run_usage["cache_hits"] += 1
                return cached["text"]
            except (OSError, ValueError, KeyError):
                pass  # broken cache entry -> refetch

        text, usage = self._post_with_retry(payload)
        tmp = cpath + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"text": text, "usage": usage, "model": model}, f)
        os.replace(tmp, cpath)
        self._log_spend(model, usage)
        return text

    def _post_with_retry(self, payload: dict):
        if not self._key:
            self._key = _load_api_key()
        headers = {"Authorization": f"Bearer {self._key}",
                   "Content-Type": "application/json"}
        network_waited = 0
        http_attempt = 0
        while True:
            try:
                resp = requests.post(API_URL, headers=headers, json=payload,
                                     timeout=180)
            except (requests.ConnectionError, requests.Timeout) as e:
                # network down or flaking: long-sleep retry up to 30 min
                if network_waited >= NETWORK_MAX_WAIT_S:
                    raise LLMError(f"endpoint unreachable for "
                                   f"{network_waited}s: {type(e).__name__}")
                print(f"[llm] network error ({type(e).__name__}); "
                      f"sleeping {NETWORK_SLEEP_S}s "
                      f"({network_waited}/{NETWORK_MAX_WAIT_S}s waited)",
                      flush=True)
                time.sleep(NETWORK_SLEEP_S)
                network_waited += NETWORK_SLEEP_S
                continue

            if resp.status_code == 200:
                try:
                    data = resp.json()
                    text = data["choices"][0]["message"]["content"]
                    usage = data.get("usage", {}) or {}
                    return text, usage
                except (ValueError, KeyError, IndexError, TypeError) as e:
                    http_attempt += 1
                    if http_attempt > HTTP_RETRIES:
                        raise LLMError(f"bad 200 body after retries: {e}")
                    time.sleep(min(5 * 2 ** http_attempt, 120))
                    continue

            if resp.status_code in (429, 500, 502, 503, 504, 520, 522, 524):
                http_attempt += 1
                if http_attempt > HTTP_RETRIES:
                    raise LLMError(f"HTTP {resp.status_code} after "
                                   f"{HTTP_RETRIES} retries")
                wait = min(5 * 2 ** http_attempt, 120)
                print(f"[llm] HTTP {resp.status_code}; retry in {wait}s",
                      flush=True)
                time.sleep(wait)
                continue

            raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")

    # ------------------------------------------------------------- spend ----

    def _log_spend(self, model: str, usage: dict):
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        self.run_usage["prompt_tokens"] += pt
        self.run_usage["completion_tokens"] += ct
        self.run_usage["calls"] += 1
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model,
               "prompt_tokens": pt, "completion_tokens": ct}
        try:
            with open(self.spend_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    def run_cost_usd(self) -> float:
        pin, pout = PRICES.get(self.model, (0.15, 0.60))
        return (self.run_usage["prompt_tokens"] * pin
                + self.run_usage["completion_tokens"] * pout) / 1e6

    def summary(self) -> str:
        u = self.run_usage
        return (f"LLM: {u['calls']} api calls, {u['cache_hits']} cache hits, "
                f"{u['prompt_tokens']} in / {u['completion_tokens']} out tok, "
                f"~${self.run_cost_usd():.4f} this run")


def parse_json_loose(text: str) -> Optional[dict]:
    """Parse a JSON object out of an LLM reply (handles ```json fences)."""
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.startswith("json"):
            t = t[4:]
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(t[start:end + 1])
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None
