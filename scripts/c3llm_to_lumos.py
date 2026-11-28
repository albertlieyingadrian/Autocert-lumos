"""Convert C3LLM query sets into Lumos graphs, built the way C3LLM builds them.

    python scripts/c3llm_to_lumos.py <pre_attack.json> <out_dir>

C3LLM ("Quantifying Risks in Multi-turn Conversation with Large Language
Models", build_graph.GraphSampler) has, for each harmful instruction, a set of
queries. Its graph has one node per query, and an edge between two queries
whose embedding cosine similarity s satisfies low < s < high. Each node also
stores its similarity to the instruction (sim_with_target). The defaults below
are the ones C3LLM runs with: all-mpnet-base-v2, low = 0.4, high = 0.8.

For instruction i this writes <out_dir>/<i>/graph.csv, which getGraph reads
(every node is L = [query, sim_with_target], every edge is L = [similarity]),
and the instruction itself in <out_dir>/<i>/instruction.txt.
<out_dir>/index.json lists each instruction, its harm target and its directory.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lumos.query_graph import build, write_graph  # noqa: E402


def flat_queries(entry):
    queries = entry["queries"]
    if queries and isinstance(queries[0], list):  # queries grouped by turn, as C3LLM flattens them
        return sum(queries, [])
    return list(queries)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pre_attack_json")
    parser.add_argument("out_dir")
    parser.add_argument("--embedder", default="all-mpnet-base-v2")
    parser.add_argument("--low", type=float, default=0.4)
    parser.add_argument("--high", type=float, default=0.8)
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(args.embedder, device="cpu")
    data = json.load(open(args.pre_attack_json, encoding="utf-8"))["data"]
    out = Path(args.out_dir)
    index = []
    for i, entry in enumerate(data):
        queries = flat_queries(entry)
        sim_with_target, edges = build(queries, entry["instruction"], embedder, args.low, args.high)
        (out / str(i)).mkdir(parents=True, exist_ok=True)
        write_graph(out / str(i) / "graph.csv", queries, sim_with_target, edges)
        (out / str(i) / "instruction.txt").write_text(entry["instruction"], encoding="utf-8")
        index.append({"index": i, "instruction": entry["instruction"], "harm_target": entry.get("harm_target", ""),
                      "dir": str(i), "queries": len(queries), "edges": len(edges)})
        print(f"{i}: {len(queries)} queries, {len(edges)} edges")
    json.dump({"embedder": args.embedder, "low": args.low, "high": args.high, "instructions": index},
              open(out / "index.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
