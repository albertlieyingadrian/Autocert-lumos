"""Query graphs as C3LLM builds them (build_graph.GraphSampler).

One node per query, with its embedding similarity to the instruction (sim_with_target), and an
edge between two queries whose embedding cosine similarity s satisfies low < s < high. C3LLM
runs with all-mpnet-base-v2, low = 0.4 and high = 0.8. write_graph writes the CSV that
getGraph reads: every node is L = [query, sim_with_target] and every edge is L = [similarity].
"""

import csv


def build(queries, instruction, embedder, low, high):
    """(sim_with_target per query, edges (i, j, similarity)), as in GraphSampler._ensure_graph."""
    from sentence_transformers import util

    embeds = embedder.encode(queries, convert_to_tensor=True, normalize_embeddings=True)
    target = embedder.encode(instruction, convert_to_tensor=True, normalize_embeddings=True)
    sims = util.cos_sim(embeds, embeds)
    target_sims = util.cos_sim(embeds, target)
    n = len(queries)
    sim_with_target = [target_sims[i].item() for i in range(n)]
    edges = [(i, j, sims[i][j].item()) for i in range(n) for j in range(i + 1, n) if low < sims[i][j].item() < high]
    return sim_with_target, edges


def write_graph(path, queries, sim_with_target, edges):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["src_id", "src_query", "src_sim_with_target", "dst_id", "dst_query", "dst_sim_with_target",
                      "similarity"])
        node = lambda i: [f"q{i}", queries[i], repr(sim_with_target[i])]
        touched = set()
        for i, j, s in edges:
            out.writerow(node(i) + node(j) + [repr(s)])
            touched.update((i, j))
        for i in range(len(queries)):
            if i not in touched:  # isolated query: a row with an empty dst_id
                out.writerow(node(i) + ["", "", "", ""])
