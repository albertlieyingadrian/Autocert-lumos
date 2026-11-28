"""write_graph's CSV reads back with getGraph: queries, similarities and edges, isolated queries included."""

import tempfile
import unittest
from pathlib import Path

import lumos_test_utils  # noqa: F401  (puts the repository on sys.path)
from lumos.graph import load_graph_csv
from lumos.query_graph import write_graph


class WriteGraphTest(unittest.TestCase):
    def test_round_trip(self):
        queries = ["first, with a comma", 'second "quoted"', "third, alone"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.csv"
            write_graph(path, queries, [0.5, 0.25, 0.75], [(0, 1, 0.6)])
            g = load_graph_csv(path)
        nodes = {v.attributes[0]: v for v in g.node_set()}
        self.assertEqual(set(nodes), set(queries))
        self.assertEqual([float(nodes[q].attributes[1]) for q in queries], [0.5, 0.25, 0.75])
        self.assertEqual([({e.src_node.attributes[0], e.dst_node.attributes[0]}, e.attributes) for e in g.edges],
                         [({queries[0], queries[1]}, ["0.6"])])


if __name__ == "__main__":
    unittest.main()
