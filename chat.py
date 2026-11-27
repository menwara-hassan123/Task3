#!/usr/bin/env python3
import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime

# Load OPENAI_API_KEY (and optional OPENAI_MODEL / OPENAI_BASE_URL) from .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
PRICING_PER_1M = {

    "gpt-6-luna":    {"input": 0.10, "cached_input": 0.01, "output": 0.50},
    "gpt-4o":        {"input": 2.50, "output": 10.00},
    "gpt-4o-mini":   {"input": 0.15, "output": 0.60},
    "gpt-4.1":       {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini":  {"input": 0.40, "output": 1.60},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
}

_ENCODER_CACHE = {}


def get_encoder(model: str):
    """Return a tiktoken encoder, or None (-> chars/4 heuristic) if unavailable."""
    if model in _ENCODER_CACHE:
        return _ENCODER_CACHE[model]
    enc = None
    try:
        import tiktoken
        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            
            enc = tiktoken.get_encoding("o200k_base")
    except ImportError:
        print("[warn] tiktoken not installed; using rough estimate (chars/4).")
    except Exception as e:  # e.g. no internet to download the encoding file
        print(f"[warn] tiktoken encoding unavailable ({type(e).__name__}); using rough estimate.")
    _ENCODER_CACHE[model] = enc
    return enc


def estimate_prompt_tokens(messages: list[dict], model: str) -> int:
    """
    Approximate the prompt token count the way OpenAI chat models do:
    ~3 overhead tokens per message + content tokens, +3 for the reply primer.
    Falls back to a rough chars/4 heuristic if tiktoken is missing.
    """
    enc = get_encoder(model)
    tokens_per_message = 3
    total = 0
    for msg in messages:
        total += tokens_per_message
        for key, value in msg.items():
            if enc:
                total += len(enc.encode(str(value)))
            else:
                total += max(1, len(str(value)) // 4)
            if key == "name":
                total += 1
    total += 3  
    return total


def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int,
                   cached_tokens: int = 0) -> dict:

    price = PRICING_PER_1M.get(model)
    if price is None:
        matches = [k for k in PRICING_PER_1M if model.startswith(k)]
        price = PRICING_PER_1M[max(matches, key=len)] if matches else None
    if price is None:
        print(f"[warn] No pricing for '{model}'. Cost set to 0 — add it to PRICING_PER_1M.")
        price = {"input": 0.0, "output": 0.0}

    cached_price = price.get("cached_input", price["input"])
    uncached = prompt_tokens - cached_tokens
    input_cost = (uncached * price["input"] + cached_tokens * cached_price) / 1_000_000
    output_cost = completion_tokens * price["output"] / 1_000_000
    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }

@dataclass
class RequestRecord:
    timestamp: str
    model: str
    prompt_preview: str
    estimated_prompt_tokens: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    total_tokens: int
    estimation_error_pct: float
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float
    latency_s: float
    tokens_per_second: float

class _FakeUsage:
    def __init__(self, p, c):
        self.prompt_tokens, self.completion_tokens, self.total_tokens = p, c, p + c


class _FakeResponse:
    """Used by --dry-run so the pipeline can be tested without an API key."""
    def __init__(self, text, p, c):
        msg = type("M", (), {"content": text})()
        self.choices = [type("C", (), {"message": msg})()]
        self.usage = _FakeUsage(p, c)


def call_chat_completion(client, model, messages, max_tokens, temperature, dry_run):
    if dry_run:
        text = "This is a simulated response used for offline testing of the cost pipeline."
        p = estimate_prompt_tokens(messages, model)
        c = len(text) // 4
        time.sleep(0.2)
        return _FakeResponse(text, p, c)

    params = {"model": model, "messages": messages, "max_completion_tokens": max_tokens}
    if temperature is not None:
        params["temperature"] = temperature
    return client.chat.completions.create(**params)


def run_prompt(client, prompt, args) -> tuple[str, RequestRecord]:
    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": prompt},
    ]

    estimated = estimate_prompt_tokens(messages, args.model)

    start = time.perf_counter()
    response = call_chat_completion(
        client, args.model, messages, args.max_tokens, args.temperature, args.dry_run
    )
    latency = time.perf_counter() - start

    usage = response.usage
    answer = response.choices[0].message.content or ""
    details = getattr(usage, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
    cost = calculate_cost(args.model, usage.prompt_tokens, usage.completion_tokens, cached)

    err_pct = (
        (estimated - usage.prompt_tokens) / usage.prompt_tokens * 100
        if usage.prompt_tokens else 0.0
    )

    record = RequestRecord(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        model=args.model,
        prompt_preview=prompt[:60].replace("\n", " "),
        estimated_prompt_tokens=estimated,
        prompt_tokens=usage.prompt_tokens,
        cached_tokens=cached,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        estimation_error_pct=round(err_pct, 2),
        input_cost_usd=round(cost["input_cost"], 8),
        output_cost_usd=round(cost["output_cost"], 8),
        total_cost_usd=round(cost["total_cost"], 8),
        latency_s=round(latency, 3),
        tokens_per_second=round(usage.completion_tokens / latency, 2) if latency else 0.0,
    )
    return answer, record

def print_request_report(answer: str, r: RequestRecord):
    print("\n" + "=" * 64)
    print(f"Prompt   : {r.prompt_preview}")
    print(f"Response : {answer[:300]}{'...' if len(answer) > 300 else ''}")
    print("-" * 64)
    print(f"{'Estimated prompt tokens':<28}{r.estimated_prompt_tokens:>12}")
    print(f"{'Actual prompt tokens':<28}{r.prompt_tokens:>12}")
    print(f"{'  of which cached':<28}{r.cached_tokens:>12}")
    print(f"{'Estimation error':<28}{r.estimation_error_pct:>11}%")
    print(f"{'Completion tokens':<28}{r.completion_tokens:>12}")
    print(f"{'Total tokens':<28}{r.total_tokens:>12}")
    print("-" * 64)
    print(f"{'Input cost (USD)':<28}{r.input_cost_usd:>12.6f}")
    print(f"{'Output cost (USD)':<28}{r.output_cost_usd:>12.6f}")
    print(f"{'Total cost (USD)':<28}{r.total_cost_usd:>12.6f}")
    print(f"{'Latency (s)':<28}{r.latency_s:>12}")
    print(f"{'Output speed (tok/s)':<28}{r.tokens_per_second:>12}")


def print_summary(records: list[RequestRecord]):
    if not records:
        return
    n = len(records)
    tot_p = sum(r.prompt_tokens for r in records)
    tot_c = sum(r.completion_tokens for r in records)
    tot_cost = sum(r.total_cost_usd for r in records)
    print("\n" + "#" * 64)
    print("SESSION SUMMARY")
    print("#" * 64)
    print(f"{'Requests':<28}{n:>12}")
    print(f"{'Total prompt tokens':<28}{tot_p:>12}")
    print(f"{'Total completion tokens':<28}{tot_c:>12}")
    print(f"{'Total tokens':<28}{tot_p + tot_c:>12}")
    print(f"{'Total cost (USD)':<28}{tot_cost:>12.6f}")
    print(f"{'Avg cost / request (USD)':<28}{tot_cost / n:>12.6f}")
    print(f"{'Avg latency (s)':<28}{sum(r.latency_s for r in records) / n:>12.3f}")
    print(f"{'Projected cost / 1,000 req':<28}{tot_cost / n * 1000:>12.4f}")


def save_csv(records: list[RequestRecord], path: str):
    if not records:
        return
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
        if new_file:
            writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))
    print(f"\nLog appended to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Chat Completion API with token & cost analysis")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="A single user prompt")
    src.add_argument("--prompts-file", help="Text file with one prompt per line")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--system", default="You are a helpful assistant.")
    p.add_argument("--max-tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=None,
                   help="Optional; omitted by default (some models reject it)")
    p.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"),
                   help="OpenAI-compatible endpoint (optional)")
    p.add_argument("--log", default="usage_log.csv", help="CSV log file")
    p.add_argument("--dry-run", action="store_true", help="Simulate the API call (no key needed)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.prompt:
        prompts = [args.prompt]
    else:
        with open(args.prompts_file, encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]

    client = None
    if not args.dry_run:
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("Error: OPENAI_API_KEY not found. Put it in a .env file "
                     "(see .env.example) or use --dry-run.")
        from openai import OpenAI
        client = OpenAI(base_url=args.base_url) if args.base_url else OpenAI()

    records = []
    for prompt in prompts:
        try:
            answer, record = run_prompt(client, prompt, args)
        except Exception as e:  # keep going if one request fails
            print(f"\n[error] Request failed for '{prompt[:40]}': {e}")
            continue
        print_request_report(answer, record)
        records.append(record)

    print_summary(records)
    save_csv(records, args.log)


if __name__ == "__main__":
    main()
