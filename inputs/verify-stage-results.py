"""Compare the sandbox's frozen replay with the independent mask-count implementation."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICIES = {
    "exact_all_edge_first_pass": "exact",
    "schema_only_first_pass": "schema_only",
    "shared_all_but_one_edge_first_pass": "all_but_one_shared",
    "refreshed_all_but_one_edge_first_pass": "all_but_one_refreshed",
    "shared_floor_half_edge_first_pass": "half_shared",
    "refreshed_floor_half_edge_first_pass": "half_refreshed",
}
ORDERS = {"archive_order": "1", "reverse_archive_order": "-1"}
SCORES = ("valid_release", "invalid_release", "abstention", "expected_edge_checks")


def check_results(path):
    direct = json.loads(path.read_text())
    independent = json.loads((ROOT / "receipts" / "independent-replay-check.json").read_text())
    assert direct["status"] == "complete", direct.get("failure")
    assert direct["verification"]["passed"]
    assert direct["inventory"]["retained_graph_count"] == independent["data"]["n"]
    discrepancy_match = direct["inventory"]["source_oracle_discrepancies"]
    assert not discrepancy_match, discrepancy_match
    assert not independent["data"]["feasibility_discrepancies_across_all_graphs"]

    seen = set()
    cells = defaultdict(lambda: [[], [], [], []])
    for row in direct["per_graph_scores"]:
        assert row["supported"], row
        graph = tuple(row["graph_key"])
        model = row["model"]
        order = ORDERS[row["order"]]
        policy = POLICIES[row["policy"]]
        budget = row["K"]
        key = (graph, model, order, policy, budget)
        assert key not in seen, key
        seen.add(key)
        for stratum in (graph[0], "pooled"):
            scores = cells[model, order, stratum, policy, budget]
            for measure, values in zip(SCORES, scores):
                values.append(row[measure])

    assert len(seen) == independent["data"]["n"] * 3 * 2 * 6 * 5, len(seen)
    assert len(cells) == len(independent["curves"]) * 5
    max_difference = 0.0
    checks = 0
    for identifiers, values in cells.items():
        group = "/".join(identifiers[:-1])
        reference = independent["curves"][group][identifiers[-1] - 1]
        assert all(len(metric) for metric in values), group
        estimate = [math.fsum(metric) / len(metric) for metric in values]
        valid, invalid, _, _ = estimate
        estimate.append(invalid / (valid + invalid) if valid + invalid else None)
        for actual, expected in zip(estimate, reference):
            if expected is None:
                assert actual is None, (identifiers, actual)
            else:
                assert actual is not None and math.isclose(actual, expected, abs_tol=1e-10), (
                    identifiers, actual, expected,
                )
                max_difference = max(max_difference, abs(actual - expected))
            checks += 1

    main = direct["aggregates"]["primary_delta"]
    assert math.isclose(main["value"], 100 * independent["primary_delta"], abs_tol=1e-10)
    assert main["primary_defined_draws"] == 2000 and main["primary_undefined_draws"] == 0
    return {
        "source": str(path.resolve()),
        "matched_graph_policy_rows": len(seen),
        "matched_aggregate_cells": len(cells),
        "matched_aggregate_measurements": checks,
        "max_absolute_difference": max_difference,
        "primary_delta_percentage_points": main["value"],
        "native_bootstrap_95_percentage_points": main["interval_95"],
        "independent_bootstrap_95_percentage_points": [
            100 * point for point in independent["bootstrap_95"]
        ],
        "bootstrap_note": "The confidence intervals result from different bootstrap draw streams.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_results(args.results), indent=2))
