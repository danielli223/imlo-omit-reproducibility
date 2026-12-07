"""Match every sandbox policy row against independently counted outcomes."""

import argparse
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
replay = runpy.run_path(str(ROOT / "inputs/verify-replay.py"))
comparison = runpy.run_path(str(ROOT / "inputs/verify-stage-results.py"))


def compare(native_path):
    data = json.loads((ROOT / "inputs/graph-coloring.json").read_text())
    native = json.loads(native_path.read_text())
    assert native["status"] == "complete"
    rows = {}
    for row in native["per_graph_scores"]:
        assert row["supported"], row
        key = (*row["graph_key"], row["model"], row["order"], row["policy"], row["K"])
        assert key not in rows, key
        rows[key] = tuple(row[m] for m in comparison["SCORES"])

    error_by_metric = dict.fromkeys(comparison["SCORES"], 0.0)
    matched = 0
    for graph in data:
        if not graph["source_feasible"]:
            continue
        for model in replay["MODELS"]:
            for order, direction in comparison["ORDERS"].items():
                curves = replay["candidate_curves"](graph, model, int(direction))
                for policy, independent_name in comparison["POLICIES"].items():
                    for budget, expected in enumerate(curves[independent_name], start=1):
                        key = (graph["stratum"], graph["id"], model, order, policy, budget)
                        observed = rows.pop(key)
                        for metric, lhs, rhs in zip(comparison["SCORES"], observed, expected, strict=True):
                            delta = abs(lhs - float(rhs))
                            assert delta < 1e-10, (key, metric, lhs, rhs)
                            error_by_metric[metric] = max(error_by_metric[metric], delta)
                        matched += 1
    assert not rows
    return {
        "source": str(native_path.resolve()),
        "matched_rows": matched,
        "matched_values": matched * len(comparison["SCORES"]),
        "maximum_absolute_errors": error_by_metric,
        "tolerance": 1e-10,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sandbox_results", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.sandbox_results), indent=2))
