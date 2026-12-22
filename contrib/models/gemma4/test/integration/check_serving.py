# SPDX-License-Identifier: Apache-2.0
"""Correctness check for a running ``vllm serve`` of this model (the "7/7" check in the README).

Sends seven checks to the OpenAI-compatible server, all greedy (``temperature`` 0) through ``/v1/chat/completions``:

1. ``/health`` returns HTTP 200;
2. ``/v1/models`` lists the served model name;
3. "What is the capital of France?" -> the answer contains ``Paris``;
4. "What is 2 plus 2?" -> the answer contains ``4``;
5. to 7. a passcode placed at 5 %, 50 % and 95 % of a long filler prompt of about ``--context`` tokens -> the answer
   contains the passcode, and the prompt the server counted is within ``--context`` + 512 tokens.

The long prompts cross the sliding window and, with the README recipes, several prefill chunks, so they exercise the
segmented prefill path and the global layers. Standard library only; run it next to the server:

    python contrib/models/gemma4/test/integration/check_serving.py --url http://127.0.0.1:8000 --model gemma4 \\
        --context 16000 --out check.json

Exit status 0 when every check passes, 1 otherwise. ``--out`` writes each check's result and the model's answer.
"""

import argparse
import json
import sys
import urllib.request

PASSCODE = "KESTREL-4412"
SENTENCE = "Rivers carry sediment from the mountains down to the sea over many years. "


def _get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.read().decode()


def ask(url, model, prompt, max_tokens=32):
    """One greedy chat request; returns (answer text, prompt tokens counted by the server)."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        out = json.loads(resp.read().decode())
    return out["choices"][0]["message"]["content"], out["usage"]["prompt_tokens"]


def needle_prompt(context, fraction):
    # ~14 tokens per sentence with the Gemma tokenizers; the server's count is checked against --context below.
    n = max(40, context // 14)
    before = int(n * fraction)
    return (
        SENTENCE * before
        + f"Remember this: the passcode is {PASSCODE}. "
        + SENTENCE * (n - before)
        + "\nWhat is the passcode? Reply with the passcode only."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument(
        "--model", default="gemma4", help="--served-model-name of the server"
    )
    ap.add_argument(
        "--context",
        type=int,
        default=3000,
        help="approximate prompt tokens of the needle checks (keep below --max-model-len)",
    )
    ap.add_argument("--out", default=None, help="write the results as JSON")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    results = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001 - a failed request is a failed check
            ok, detail = False, f"{type(e).__name__}: {e}"
        results.append({"check": name, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)

    def health():
        status, _ = _get(url + "/health")
        return status == 200, f"HTTP {status}"

    def listed():
        names = [m["id"] for m in json.loads(_get(url + "/v1/models")[1])["data"]]
        return args.model in names, f"models {names}"

    def contains(prompt, expected):
        def run():
            text, _ = ask(url, args.model, prompt)
            return expected.lower() in text.lower(), repr(text)

        return run

    def needle(fraction):
        def run():
            text, n = ask(url, args.model, needle_prompt(args.context, fraction))
            ok = PASSCODE in text and n <= args.context + 512
            return ok, f"{n} prompt tokens -> {text!r}"

        return run

    check("health", health)
    check("model listed", listed)
    check(
        "capital",
        contains("What is the capital of France? Answer in one word.", "Paris"),
    )
    check(
        "arithmetic",
        contains("What is 2 plus 2? Answer with the number only.", "4"),
    )
    for frac in (0.05, 0.50, 0.95):
        check(f"needle at {int(frac * 100)} %", needle(frac))

    passed = sum(r["pass"] for r in results)
    print(f"RESULT {passed}/{len(results)} passed")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(
                {"passed": passed, "total": len(results), "checks": results},
                f,
                indent=2,
            )
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
