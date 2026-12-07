"""Check archived feasibility and independently recompute the frozen policy outputs."""
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ("gpt4o", "claude3.5s", "llama3.1_405B")


def feasible(edges, node_count, color_count):
    for suffix in itertools.product(range(color_count), repeat=node_count - 1):
        witness = (0, *suffix)
        if all(witness[left] != witness[right] for left, right in edges):
            return True
    return False


def parse(witness, node_count, color_count):
    tokens = witness.split("|")
    palette = {str(color) for color in range(color_count)}
    if len(tokens) == node_count and all(token in palette for token in tokens):
        return tuple(map(int, tokens))
    return None


def shared_acceptance_counts(schema_bits, signatures, check_count):
    # A checked edge removes every surviving candidate that violates that edge.
    counts = [Counter() for _ in range(check_count + 1)]
    counts[0][schema_bits] = 1
    for edge_index, failures in enumerate(signatures):
        for count in range(min(check_count - 1, edge_index), -1, -1):
            for survivors, frequency in counts[count].items():
                counts[count + 1][survivors & ~failures] += frequency
    return counts[check_count]


def shared_curve(schema_bits, signatures, valid_bits, check_count):
    n_masks = math.comb(len(signatures), check_count)
    outcomes = shared_acceptance_counts(schema_bits, signatures, check_count)
    assert sum(outcomes.values()) == n_masks
    curve = np.zeros((5, 4))
    for budget in range(1, 6):
        prefix = (1 << budget) - 1
        for survivors, frequency in outcomes.items():
            eligible = prefix & survivors
            if eligible:
                first = eligible & -eligible
                outcome = 0 if first & valid_bits else 1
                attempts = (schema_bits & ((first << 1) - 1)).bit_count()
            else:
                outcome = 2
                attempts = (schema_bits & prefix).bit_count()
            probability = frequency / n_masks
            curve[budget - 1, outcome] += probability
            curve[budget - 1, 3] += probability * check_count * attempts
    return curve


def refreshed_curve(schema_bits, signatures, valid_bits, check_count):
    n_edges = len(signatures)
    n_masks = math.comb(n_edges, check_count)
    survival = 1.0
    valid, invalid, checks = 0.0, 0.0, 0.0
    curve = []
    for index in range(5):
        flag = 1 << index
        if flag & schema_bits:
            passing_edges = sum((flag & signature) == 0 for signature in signatures)
            pass_probability = math.comb(passing_edges, check_count) / n_masks
            release_mass = survival * pass_probability
            checks += survival * check_count
            if flag & valid_bits:
                valid += release_mass
            else:
                invalid += release_mass
            survival *= 1 - pass_probability
        curve.append([valid, invalid, survival, checks])
    return np.array(curve)


def candidate_curves(graph, model, order):
    witnesses = [
        parse(witness, graph["nodes"], graph["colors"])
        for witness in graph["candidates"][model][::order]
    ]
    edges = graph["edges"]
    signatures = [
        sum(1 << i for i, witness in enumerate(witnesses)
            if witness is not None and witness[left] == witness[right])
        for left, right in edges
    ]
    schema_bits = sum(1 << i for i, witness in enumerate(witnesses) if witness is not None)
    violated_bits = 0
    for signature in signatures:
        violated_bits |= signature
    valid_bits = schema_bits & ~violated_bits
    checkers = {
        "schema_only": (shared_curve, 0),
        "exact": (shared_curve, len(edges)),
        "all_but_one_shared": (shared_curve, max(0, len(edges) - 1)),
        "all_but_one_refreshed": (refreshed_curve, max(0, len(edges) - 1)),
        "half_shared": (shared_curve, len(edges) // 2),
        "half_refreshed": (refreshed_curve, len(edges) // 2),
    }
    curves = {name: evaluator(schema_bits, signatures, valid_bits, count)
              for name, (evaluator, count) in checkers.items()}
    assert (curves["exact"][:, 1] == 0).all()
    for value in curves.values():
        assert np.allclose(value[:, :3].sum(axis=1), 1.0)
        assert np.all(np.diff(value[:, 1]) >= -1e-12)
    return curves


def self_check():
    signatures = [1, 2, 1, 3, 4, 7]
    for size in range(len(signatures) + 1):
        expected = Counter()
        for mask in itertools.combinations(signatures, size):
            survivors = 7
            for failures in mask:
                survivors &= ~failures
            expected[survivors] += 1
        assert shared_acceptance_counts(7, signatures, size) == expected
    shared = shared_curve(7, [1, 1, 2, 2], 4, 2)
    refreshed = refreshed_curve(7, [1, 1, 2, 2], 4, 2)
    assert math.isclose(shared[2, 1], 1 / 3)
    assert math.isclose(refreshed[2, 1], 11 / 36)
    assert math.isclose(shared[2, 0], 2 / 3)
    assert math.isclose(refreshed[2, 0], 25 / 36)


def main():
    self_check()
    inputs = json.loads((ROOT / "inputs" / "graph-coloring.json").read_text())
    grouped = defaultdict(list)
    primary = defaultdict(list)
    discrepancies = []
    counts = Counter()
    for graph in inputs:
        stratum = graph["stratum"]
        is_feasible = feasible(graph["edges"], graph["nodes"], graph["colors"])
        if is_feasible != graph["source_feasible"]:
            discrepancies.append([stratum, graph["id"], is_feasible])
        if not graph["source_feasible"]:
            continue
        counts[stratum] += 1
        for model in MODELS:
            for order in (1, -1):
                curves = candidate_curves(graph, model, order)
                for checker, curve in curves.items():
                    for group in (stratum, "pooled"):
                        grouped[model, str(order), group, checker].append(curve)
                if model == "gpt4o" and order == 1:
                    curve = curves["all_but_one_shared"]
                    primary[stratum].append(curve[-1, 1] - curve[0, 1])

    rng = np.random.default_rng(20261201)
    replicated_sum = np.zeros(2000)
    for diffs in primary.values():
        values = np.asarray(diffs)
        replicated_sum += rng.choice(values, (2000, len(diffs))).sum(axis=1)
    n_graphs = sum(counts.values())
    delta = sum(map(sum, primary.values())) / n_graphs
    low, high = np.percentile(replicated_sum / n_graphs, [2.5, 97.5])
    summary = {
        "data": {"n": n_graphs, "stratum_counts": dict(counts),
                 "feasibility_discrepancies_across_all_graphs": discrepancies},
        "primary_delta": delta, "bootstrap_95": [float(low), float(high)],
        "bootstrap": {"replicates": 2000, "seed": 20261201, "rng": "NumPy default_rng"},
        "columns": ["valid_release", "invalid_release", "abstention", "checked_edges",
                    "conditional_invalid_given_release"],
        "curves": {},
    }
    for identifiers, values in grouped.items():
        curve = np.mean(values, axis=0)
        final = []
        for valid, invalid, abstain, checks in curve:
            final.append([valid, invalid, abstain, checks,
                          invalid / (valid + invalid) if valid + invalid else None])
        summary["curves"]["/".join(identifiers)] = final
    (ROOT / "receipts" / "independent-replay-check.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"Exact source-feasible graph count: {n_graphs}")
    print(f"Feasibility discrepancies across all {len(inputs)} graphs: {len(discrepancies)}")
    print(f"Primary delta: {delta:.10f}; 95% stratified graph bootstrap: [{low:.10f}, {high:.10f}]")


if __name__ == "__main__":
    start = time.perf_counter()
    main()
    print(f"Runtime in seconds: {time.perf_counter() - start:.2f}")
