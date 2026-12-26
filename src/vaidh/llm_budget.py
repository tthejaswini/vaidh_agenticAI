"""CLI budget inspector: python -m vaidh.llm_budget"""

from __future__ import annotations

from vaidh.llm import DEFAULT_DAILY_CAPS, _utc_day, get_daily_cap, read_ledger


def main() -> None:
    day = _utc_day()
    ledger = read_ledger().get(day, {})
    models = sorted(set(DEFAULT_DAILY_CAPS.keys()) | set(ledger.keys()))
    print(f"=== LLM Budget ({day} UTC) ===")
    for m in models:
        rec = ledger.get(m, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        cap = get_daily_cap(m)
        left = max(0, cap - rec["calls"])
        print(
            f"{m:26s} | used={rec['calls']:4d}/{cap:5d} | left={left:5d} | "
            f"in_tok={rec['input_tokens']:7d} | out_tok={rec['output_tokens']:7d}"
        )


if __name__ == "__main__":
    main()
