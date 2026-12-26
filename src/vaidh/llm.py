"""Single LLM entry point for the whole project (UI, CLI adapter, all experiments).

Supports provider presets ('gemini', 'groq', 'mock'), disk response caching in runs/cache/,
per-model daily call ledger in runs/llm_ledger.json, cross-process rate limiting, and
immediate BudgetExhausted on daily cap or RPD 429s.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
_CACHE_DIR = ROOT / "runs" / "cache"
_LEDGER_PATH = ROOT / "runs" / "llm_ledger.json"
_LEDGER_LOCK = ROOT / "runs" / ".llm_ledger.lock"

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "default_model": "gemini-3.1-flash-lite",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "default_model": "openai/gpt-oss-120b",
    },
}

DEFAULT_DAILY_CAPS: dict[str, int] = {
    "gemini-3.1-flash-lite": 450,
    "gemini-3.5-flash-lite": 450,
    "gemma-4-26b-a4b-it": 12000,
    "openai/gpt-oss-120b": 90,
    "openai/gpt-oss-20b": 90,
}

DEFAULT_RPM_LIMITS: dict[str, int] = {
    "gemini-3.1-flash-lite": 15,
    "gemini-3.5-flash-lite": 15,
    "gemma-4-26b-a4b-it": 15,
    "openai/gpt-oss-120b": 25,
    "openai/gpt-oss-20b": 25,
}


def load_env(path: Path | None = None) -> None:
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _utc_day() -> str:
    # Key Gemini quota on Pacific day (midnight Pacific = 13:30 IST)
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")


def get_daily_cap(model: str) -> int:
    env_cap = os.environ.get("LLM_DAILY_CAP")
    if env_cap:
        return int(env_cap)
    return DEFAULT_DAILY_CAPS.get(model, 450)


def read_ledger() -> dict[str, Any]:
    if not _LEDGER_PATH.exists():
        return {}
    try:
        return json.loads(_LEDGER_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _check_and_reserve_ledger(model: str) -> None:
    """Enforce hard per-model daily cap before making a real API call."""
    cap = get_daily_cap(model)
    day = _utc_day()
    _LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LEDGER_LOCK.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            data = read_ledger()
            day_rec = data.setdefault(day, {})
            m_rec = day_rec.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            if m_rec["calls"] >= cap:
                raise BudgetExhausted(
                    f"Daily cap reached for '{model}' on {day}: {m_rec['calls']}/{cap} calls"
                )
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _record_ledger(model: str, in_tok: int, out_tok: int) -> None:
    day = _utc_day()
    _LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LEDGER_LOCK.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            data = read_ledger()
            day_rec = data.setdefault(day, {})
            m_rec = day_rec.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            m_rec["calls"] += 1
            m_rec["input_tokens"] += int(in_tok)
            m_rec["output_tokens"] += int(out_tok)
            fd, tmp = tempfile.mkstemp(dir=str(_LEDGER_PATH.parent), prefix=".ledger_", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as tf:
                json.dump(data, tf, indent=2)
            os.replace(tmp, _LEDGER_PATH)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _acquire_rate_slot(model: str, est_tokens: int) -> None:
    """Per-model cross-process sliding-window rate limiter (one file per model)."""
    safe_m = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model)
    rate_path = ROOT / "runs" / f".ratelimit_{safe_m}.json"
    lock_file = ROOT / "runs" / f".ratelimit_{safe_m}.lock"
    rpm_limit = int(os.environ.get("LLM_RPM_LIMIT", str(DEFAULT_RPM_LIMITS.get(model, 15))))
    tpm_limit = int(os.environ.get("LLM_TPM_LIMIT", "200000"))
    if rpm_limit <= 0 and tpm_limit <= 0:
        return
    rate_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with lock_file.open("w", encoding="utf-8") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                now = time.time()
                window_start = now - 62.0
                if rate_path.exists():
                    try:
                        entries = json.loads(rate_path.read_text(encoding="utf-8"))
                    except Exception:
                        entries = []
                else:
                    entries = []
                entries = [e for e in entries if e.get("t", 0) > window_start]
                used_reqs = len(entries)
                used_toks = sum(int(e.get("tok", 0)) for e in entries)
                if (rpm_limit <= 0 or used_reqs < rpm_limit) and (
                    tpm_limit <= 0 or used_toks + est_tokens <= tpm_limit or used_reqs == 0
                ):
                    entries.append({"t": now, "tok": est_tokens})
                    rate_path.write_text(json.dumps(entries), encoding="utf-8")
                    return
                oldest = entries[0]["t"] if entries else now
                wait_s = max(1.0, min(15.0, (oldest + 62.0) - now))
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
        time.sleep(wait_s)


@dataclass
class LLMConfig:
    name: str = "default"
    model: str = ""
    base_url: str = ""
    temperature: float = 0.0
    max_output_tokens: int = 1024
    timeout_s: float = 60.0
    max_retries: int = 8
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    provider: str = ""  # "gemini" (default when GEMINI_API_KEY set) | "groq" | "mock"
    use_cache: bool = True
    extra: dict = field(default_factory=dict)

    def resolved(self) -> "LLMConfig":
        load_env()
        c = LLMConfig(**asdict(self))
        if not c.provider:
            c.provider = os.environ.get(
                "LLM_PROVIDER",
                "gemini" if os.environ.get("GEMINI_API_KEY") else "groq",
            )
        preset = PROVIDER_PRESETS.get(c.provider, PROVIDER_PRESETS["gemini"])
        c.base_url = c.base_url or preset["base_url"]
        env_model = os.environ.get("LLM_MODEL", "")
        if not c.model:
            if c.provider == "gemini" and (env_model.startswith("gemini") or env_model.startswith("gemma")):
                c.model = env_model
            elif c.provider == "groq" and env_model and not (env_model.startswith("gemini") or env_model.startswith("gemma")):
                c.model = env_model
            else:
                c.model = preset["default_model"]
        return c


@dataclass
class Usage:
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_seconds: float = 0.0
    cost_usd: float = 0.0
    failed_calls: int = 0
    retries: int = 0
    cache_hits: int = 0

    def add(self, o: "Usage") -> None:
        for k in asdict(self):
            setattr(self, k, getattr(self, k) + getattr(o, k))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["elapsed_seconds"] = round(d["elapsed_seconds"], 3)
        d["cost_usd"] = round(d["cost_usd"], 6)
        return d


class LLMError(RuntimeError):
    pass


class BudgetExhausted(LLMError):
    """Raised immediately when per-model daily cap or RPD limit is hit."""


class LLM:
    """chat(messages, tools=None) -> {"text", "tool_calls", "usage", "model", "finish", "cached"}."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        mock_fn: Callable[[list, list | None], dict] | None = None,
    ):
        self.config = (config or LLMConfig()).resolved()
        self.usage = Usage()
        self.log: list[dict] = []
        self._lock = threading.Lock()
        self._mock_fn = mock_fn
        self._client = None

    def snapshot(self) -> Usage:
        with self._lock:
            return Usage(**asdict(self.usage))

    def since(self, snap: Usage) -> Usage:
        cur = self.snapshot()
        return Usage(**{k: getattr(cur, k) - getattr(snap, k) for k in asdict(cur)})

    @staticmethod
    def _cache_key(
        model: str,
        messages: list[dict],
        tools: list[dict] | None,
        temperature: float,
        json_mode: bool,
        cache_salt: str = "",
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "tools": tools,
                "temperature": temperature,
                "json_mode": json_mode,
                "cache_salt": cache_salt,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        label: str = "",
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        json_mode: bool = False,
        bypass_cache: bool = False,
        cache_salt: str = "",
    ) -> dict:
        c = self.config
        eff_temp = c.temperature if temperature is None else temperature
        t0 = time.time()

        # 1. Disk cache check (real providers only)
        cache_path: Path | None = None
        if c.use_cache and not bypass_cache and c.provider != "mock":
            ckey = self._cache_key(c.model, messages, tools, eff_temp, json_mode, cache_salt=cache_salt or label)
            cache_path = _CACHE_DIR / f"{ckey}.json"
            if cache_path.exists():
                cached_res = json.loads(cache_path.read_text(encoding="utf-8"))
                dt = cached_res.get("orig_dt", time.time() - t0)
                u = Usage(1, cached_res.get("in_tok", 0), cached_res.get("out_tok", 0), dt, 0.0, 0, 0, 1)
                with self._lock:
                    self.usage.add(u)
                    self.log.append(
                        {
                            "label": label,
                            "model": c.model,
                            "in": u.input_tokens,
                            "out": u.output_tokens,
                            "seconds": round(dt, 3),
                            "retries": 0,
                            "cached": True,
                            "tool_calls": [t["name"] for t in cached_res.get("tool_calls", [])],
                            "token_source": "cached",
                        }
                    )
                return {
                    "text": cached_res["text"],
                    "tool_calls": cached_res["tool_calls"],
                    "assistant_message": cached_res.get("assistant_message"),
                    "usage": u.to_dict(),
                    "model": c.model,
                    "finish": cached_res.get("finish", "stop"),
                    "token_source": "cached",
                    "cached": True,
                }

        # 2. Live or mock call
        retries = 0
        last_err: Exception | None = None
        for attempt in range(c.max_retries + 1):
            try:
                if c.provider == "mock":
                    res = self._mock(messages, tools)
                else:
                    _check_and_reserve_ledger(c.model)
                    res = self._real(messages, tools, eff_temp, max_output_tokens, json_mode)
                break
            except BudgetExhausted:
                raise
            except Exception as e:
                last_err = e
                retries += 1
                with self._lock:
                    self.usage.failed_calls += 1
                resp_txt = getattr(getattr(e, "response", None), "text", "")
                msg = (str(e) + " " + resp_txt).lower()
                if "401" in msg or "invalid api key" in msg or "authentication" in msg or "error code: 400" in msg:
                    raise LLMError(f"non-retryable error: {e}") from e
                if any(k in msg for k in ("requests per day", "requestsperday", "rpd", "free_tier_requests")):
                    raise BudgetExhausted(f"Provider quota/RPD exhausted for {c.model}: {e}") from e
                if "tokens per minute" in msg or "tpm" in msg:
                    time.sleep(min(8.0 * (attempt + 1), 25.0))
                elif "503" in msg or "unavailable" in msg or "500" in msg or "502" in msg or "504" in msg:
                    time.sleep(min(5.0 * (2 ** attempt), 60.0))
                elif "429" in msg or "rate" in msg or "resource_exhausted" in msg:
                    time.sleep(min(20.0 * (attempt + 1), 40.0))
                else:
                    time.sleep(min(2 ** attempt, 10))
        else:
            raise LLMError(f"LLM call failed after {c.max_retries + 1} attempts: {last_err}") from last_err

        dt = time.time() - t0
        if c.provider != "mock":
            _record_ledger(c.model, res["in_tok"], res["out_tok"])
            if cache_path is not None:
                _CACHE_DIR.mkdir(parents=True, exist_ok=True)
                to_cache = {**res, "orig_dt": round(dt, 3)}
                fd, tmp = tempfile.mkstemp(dir=str(_CACHE_DIR), prefix=".cache_", suffix=".tmp")
                with os.fdopen(fd, "w", encoding="utf-8") as tf:
                    json.dump(to_cache, tf, ensure_ascii=False)
                os.replace(tmp, cache_path)
        u = Usage(
            1,
            res["in_tok"],
            res["out_tok"],
            dt,
            res["in_tok"] * c.price_in_per_m / 1e6 + res["out_tok"] * c.price_out_per_m / 1e6,
            0,
            retries,
            0,
        )
        with self._lock:
            self.usage.add(u)
            self.log.append(
                {
                    "label": label,
                    "model": c.model,
                    "in": res["in_tok"],
                    "out": res["out_tok"],
                    "seconds": round(dt, 3),
                    "retries": retries,
                    "cached": False,
                    "tool_calls": [t["name"] for t in res["tool_calls"]],
                    "token_source": res["token_source"],
                }
            )
        return {
            "text": res["text"],
            "tool_calls": res["tool_calls"],
            "assistant_message": res.get("assistant_message"),
            "usage": u.to_dict(),
            "model": c.model,
            "finish": res["finish"],
            "token_source": res["token_source"],
            "cached": False,
        }

    def json_chat(self, messages: list[dict], *, label: str = "", **kw) -> dict:
        r = self.chat(messages, label=label, json_mode=True, **kw)
        txt = re.sub(r"<thought>.*?</thought>", "", r["text"], flags=re.DOTALL).strip()
        if txt.startswith("```"):
            txt = txt.strip("`")
            txt = txt[txt.find("{") :] if "{" in txt else txt
        try:
            obj = json.loads(txt[txt.find("{") : txt.rfind("}") + 1])
        except Exception:
            obj = {"_parse_error": txt[:300]}
        obj["_usage"] = r["usage"]
        return obj

    def _real(self, messages, tools, temperature, max_out, json_mode) -> dict:
        c = self.config
        if self._client is None:
            preset = PROVIDER_PRESETS.get(c.provider, {})
            key_env = preset.get("key_env", "GEMINI_API_KEY")
            key = os.environ.get("LLM_API_KEY") or os.environ.get(key_env) or os.environ.get("GEMINI_API_KEY") or os.environ.get("GROQ_API_KEY")
            if not key and "localhost" not in c.base_url and "127.0.0.1" not in c.base_url:
                raise LLMError(f"401 no API key: set {key_env} in vaidh/.env")
            from openai import OpenAI

            self._client = OpenAI(api_key=key or "none", base_url=c.base_url, timeout=c.timeout_s, max_retries=0)
        kw: dict[str, Any] = dict(
            model=c.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_out or c.max_output_tokens,
        )
        if tools:
            kw["tools"] = tools
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        kw.update(c.extra)
        est_in = sum(len(str(x.get("content", ""))) for x in messages) // 4 + 300
        _acquire_rate_slot(c.model, est_in)
        r = self._client.chat.completions.create(**kw)
        m = r.choices[0].message
        calls = []
        for tc in m.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
        if r.usage:
            it, ot, src = r.usage.prompt_tokens, r.usage.completion_tokens, "measured"
        else:
            it = sum(len(str(x.get("content", ""))) for x in messages) // 4
            ot = len(m.content or "") // 4
            src = "estimated_chars_div_4"
        raw_text = m.content or ""
        clean_text = re.sub(r"<thought>.*?</thought>", "", raw_text, flags=re.DOTALL).strip()
        return {
            "text": clean_text,
            "tool_calls": calls,
            "assistant_message": m.model_dump(exclude_none=True),
            "in_tok": it,
            "out_tok": ot,
            "finish": r.choices[0].finish_reason,
            "token_source": src,
        }

    def _mock(self, messages, tools) -> dict:
        if not self._mock_fn:
            raise LLMError("mock provider needs mock_fn")
        out = self._mock_fn(messages, tools)
        it = sum(len(str(x.get("content", ""))) for x in messages) // 4
        return {
            "text": out.get("text", ""),
            "tool_calls": out.get("tool_calls", []),
            "in_tok": it,
            "out_tok": len(out.get("text", "")) // 4,
            "finish": "stop",
            "token_source": "MOCK_NOT_A_MEASUREMENT",
        }
