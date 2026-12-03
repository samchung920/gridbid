"""Check the course API settings in .env without ever printing the key.

  uv run python scripts/check_api.py            # checks .env, lists models the router serves (free)
  uv run python scripts/check_api.py --ping     # also sends one tiny request per COURSE_MODELS id (< $0.01 total)
"""

from __future__ import annotations

import argparse
import os
import sys

from gridbid.llm.client import load_env, make_client, spent_so_far


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ping", action="store_true")
    args = ap.parse_args()
    load_env()
    url = os.environ.get("COURSE_API_BASE_URL", "").strip()
    key = os.environ.get("COURSE_API_KEY", "").strip()
    style = os.environ.get("COURSE_API_STYLE", "openai").strip().lower()
    models = [m.strip() for m in os.environ.get("COURSE_MODELS", "").split(",") if m.strip()]
    cap = os.environ.get("SPEND_CAP_USD", "1.0")

    ok = True
    print(f"COURSE_API_BASE_URL  {'set: ' + url if url else 'MISSING'}")
    if url and not url.startswith("http"):
        print("  -> should start with https://"); ok = False
    print(f"COURSE_API_KEY       {'set (' + str(len(key)) + ' characters, not shown)' if key else 'MISSING'}")
    if key and (key != key.strip("\"'") or " " in key):
        print("  -> remove quotes and spaces around the key"); ok = False
    print(f"COURSE_API_STYLE     {style}")
    if style not in ("openai", "anthropic"):
        print("  -> must be openai or anthropic"); ok = False
    print(f"COURSE_MODELS        {models if models else 'MISSING'}")
    print(f"SPEND_CAP_USD        {cap}  (already spent ${spent_so_far():.4f})")
    if not (url and key and models) or not ok:
        sys.exit("\nFix the items above in .env, save, and run this again.")

    if style == "openai":
        try:
            from openai import OpenAI

            served = sorted(m.id for m in OpenAI(base_url=url, api_key=key, timeout=30).models.list())
            print(f"\nRouter lists {len(served)} models (free call):")
            for m in served:
                print(f"  {m}")
            missing = [m for m in models if m not in served]
            if served and missing:
                print(f"  -> not in that list, check spelling: {missing}")
        except Exception as exc:
            print(f"\nCould not list models ({type(exc).__name__}: {str(exc)[:200]}). "
                  "A 401 means the key is wrong; a 404 or connection error usually means the base URL is.")

    if args.ping:
        print("\nOne tiny request per model:")
        for m in models:
            try:
                c = make_client(m, max_tokens=300, tag="check_api").complete(
                    [{"role": "user", "content": "Reply with the single word OK."}])
                print(f"  {m:40s} OK  reply={c.text.strip()[:20]!r}  tokens {c.input_tokens}/{c.output_tokens}  ${c.cost_usd:.5f}")
            except Exception as exc:
                print(f"  {m:40s} FAILED  {type(exc).__name__}: {str(exc)[:200]}")
        print(f"Total spent so far: ${spent_so_far():.4f}")


if __name__ == "__main__":
    main()
