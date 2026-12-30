# SPDX-License-Identifier: Apache-2.0
"""Write the two generic text corpora of the routing census as JSON lines.

  extract_text.py --c4 <C4 sample> --chat <trl-lib/Capybara train parquet> --out <dir>

  c4.jsonl    one C4 web document per line (a JSON string). ``--c4`` is the 2,000-document C4 sample that torchtitan
              ships as tests/assets/c4_test/data.json (JSON lines with a "text" field), or the same records as a
              datasets .arrow file or a .parquet file.
  chat.jsonl  one Capybara conversation per line (a JSON list of {"role", "content"}).

The docs and code corpora need no extraction: route_census.py reads them from a vllm-neuron source tree.
Prints EXTRACT_TEXT_DONE.
"""

import argparse
import json
import os


def read_c4(path: str) -> list[str]:
    if path.endswith(".arrow"):
        import pyarrow as pa

        with pa.memory_map(path) as src:
            try:
                t = pa.ipc.open_stream(src).read_all()
            except Exception:  # noqa: BLE001  (file format instead of stream format)
                t = pa.ipc.open_file(src).read_all()
        return t.column("text").to_pylist()
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        return pq.read_table(path).column("text").to_pylist()
    with open(path) as f:
        return [json.loads(line)["text"] for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c4", required=True)
    ap.add_argument("--chat", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    docs = read_c4(a.c4)
    with open(os.path.join(a.out, "c4.jsonl"), "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    print("c4 docs", len(docs), "chars", sum(map(len, docs)))

    import pyarrow.parquet as pq

    ct = pq.read_table(a.chat)
    col = "messages" if "messages" in ct.schema.names else ct.schema.names[0]
    n = 0
    with open(os.path.join(a.out, "chat.jsonl"), "w") as f:
        for conv in ct.column(col).to_pylist():
            f.write(json.dumps([{"role": m["role"], "content": m["content"]} for m in conv]) + "\n")
            n += 1
    print("chat conversations", n)
    print("EXTRACT_TEXT_DONE")


if __name__ == "__main__":
    main()
