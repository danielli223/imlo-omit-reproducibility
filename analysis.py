"""Exact omission stress test and short reference-pipeline feasibility pilot."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import comb
from pathlib import Path
from time import perf_counter_ns
import argparse
import hashlib
import json
import platform
import random
import statistics
import sys


POLICIES = ('full', 'partial', 'staged')


def cluster_masks(vertex_count, edges):
    masks = [0] * vertex_count
    for index, (u, v) in enumerate(edges):
        masks[u] |= 1 << index
        masks[v] |= 1 << index
    return tuple(masks)


def refreshed_outcomes(conflicts, q):
    valid = invalid = 0.0
    remaining = 1.0
    for conflict in conflicts:
        if conflict is None:
            continue
        chance = q(conflict.bit_count())
        if conflict:
            invalid += remaining * chance
        else:
            valid += remaining * chance
        remaining *= 1 - chance
    return valid, invalid, remaining


def exact_outcomes(conflicts, omitted_masks):
    counts = Counter()
    for mask in omitted_masks:
        accepted = next((c for c in conflicts if c is not None and c & ~mask == 0), None)
        counts['abstain' if accepted is None else 'invalid' if accepted else 'valid'] += 1
    shared = tuple(counts[outcome] / len(omitted_masks) for outcome in ('valid', 'invalid', 'abstain'))
    valid = invalid = 0.0
    remaining = 1.0
    for conflict in conflicts:
        if conflict is None:
            continue
        chance = sum(conflict & ~mask == 0 for mask in omitted_masks) / len(omitted_masks)
        if conflict:
            invalid += remaining * chance
        else:
            valid += remaining * chance
        remaining *= 1 - chance
    return shared, (valid, invalid, remaining)


@lru_cache(maxsize=None)
def uniform_pass(edge_count, omitted_sizes, conflict_count):
    return sum(comb(edge_count - conflict_count, omitted - conflict_count) / comb(edge_count, omitted)
               for omitted in omitted_sizes if omitted >= conflict_count) / len(omitted_sizes)


def uniform_outcomes(conflicts, edge_count, omitted_sizes):
    def q(count):
        return uniform_pass(edge_count, omitted_sizes, count)

    signs = {0: 1}
    valid = invalid = 0.0
    for conflict in conflicts:
        if conflict is None:
            continue
        first = sum(sign * q((union | conflict).bit_count()) for union, sign in signs.items())
        if conflict:
            invalid += first
        else:
            valid += first
            break
        for union, sign in tuple(signs.items()):
            key = union | conflict
            signs[key] = signs.get(key, 0) - sign
    return (valid, invalid, 1.0 - valid - invalid), refreshed_outcomes(conflicts, q)


def greedy_proposal(adjacency, colors, rng):
    order = list(range(len(adjacency)))
    rng.shuffle(order)
    assignment = [-1] * len(order)
    for vertex in order:
        seen = {assignment[neighbor] for neighbor in adjacency[vertex]}
        allowed = [color for color in range(colors) if color not in seen]
        assignment[vertex] = rng.choice(allowed) if allowed else rng.randrange(colors)
    return tuple(assignment)


def first_pass(edges, candidates, policy):
    if policy == 'staged':
        return staged_first_pass(edges, candidates)
    attempted = checks = 0
    for candidate in candidates:
        attempted += 1
        stop = max(1, len(edges) // 2) if policy != 'full' else len(edges)
        failed = False
        for index, (u, v) in enumerate(edges):
            if index == stop and policy == 'partial':
                break
            checks += 1
            if candidate[u] == candidate[v]:
                failed = True
                break
        if not failed:
            return candidate, attempted, checks
    return None, attempted, checks


def staged_first_pass(edges, candidates):
    attempted = checks = 0
    split = max(1, len(edges) // 2)
    for candidate in candidates:
        attempted += 1
        for start, end in ((0, min(split, len(edges))), (min(split, len(edges)), len(edges))):
            for index in range(start, end):
                u, v = edges[index]
                checks += 1
                if candidate[u] == candidate[v]:
                    break
            else:
                continue
            break
        else:
            return candidate, attempted, checks
    return None, attempted, checks


def evaluate_archive(cohort, models):
    totals = defaultdict(lambda: defaultdict(lambda: [0.0] * 7))
    size = 0.0
    for graph, candidates in zip(cohort.graphs, cohort.candidates, strict=True):
        masks = cluster_masks(graph.nodes, graph.edges)
        sizes = tuple(sorted(mask.bit_count() for mask in masks))
        size += sum(sizes) / len(sizes)
        for model, row in zip(models, candidates, strict=True):
            assert all(candidate.present for candidate in row)
            conflicts = tuple(candidate.conflicts if candidate.schema_ok else None for candidate in row)
            for name, result in (
                ('cluster', exact_outcomes(conflicts, masks)),
                ('matched_uniform', uniform_outcomes(conflicts, len(graph.edges), sizes)),
                ('original_all_but_one', uniform_outcomes(conflicts, len(graph.edges), (1,))),
            ):
                flat = (*result[0], *result[1], result[1][1] - result[0][1])
                assert all(-1e-12 <= x <= 1 + 1e-12 for x in flat[:6])
                assert abs(sum(flat[:3]) - 1) < 1e-12 and abs(sum(flat[3:6]) - 1) < 1e-12
                for i, x in enumerate(flat):
                    totals[model][name][i] += x
    n = len(cohort.graphs)
    return size / n, {model: {mode: [x / n for x in values] for mode, values in cells.items()}
                      for model, cells in totals.items()}


def reference_cases(graphs):
    by_stratum = defaultdict(list)
    for graph in graphs:
        by_stratum[graph.key[0]].append(graph)
    sample_rng = random.Random(20261205)
    for graphs_in_stratum in by_stratum.values():
        for graph in sample_rng.sample(graphs_in_stratum, 48):
            neighbors = [[] for _ in range(graph.nodes)]
            for u, v in graph.edges:
                neighbors[u].append(v)
                neighbors[v].append(u)
            yield graph, tuple(tuple(row) for row in neighbors), sample_rng.getrandbits(64)


def reference_run(cases, policy):
    output = []
    for graph, adjacency, seed in cases:
        rng = random.Random(seed)
        values = (greedy_proposal(adjacency, graph.colors, rng) for _ in range(5))
        result = first_pass(graph.edges, values, policy)
        output.append(result)
    return output


def reference_summary(cases):
    results = {policy: reference_run(cases, policy) for policy in POLICIES}
    assert results['full'] == results['staged']
    durations = defaultdict(list)
    for i in range(21):
        order = POLICIES[i % 3:] + POLICIES[:i % 3]
        for policy in order:
            start = perf_counter_ns()
            timed = reference_run(cases, policy)
            elapsed = perf_counter_ns() - start
            assert results[policy] == timed
            durations[policy].append(elapsed / len(cases) / 1000)
    summary = {}
    for policy, rows in results.items():
        counts = Counter()
        for (graph, _, _), (candidate, attempts, checks) in zip(cases, rows, strict=True):
            counts['attempts'] += attempts
            counts['checks'] += checks
            if candidate is None:
                counts['abstain'] += 1
            elif any(candidate[u] == candidate[v] for u, v in graph.edges):
                counts['invalid'] += 1
            else:
                counts['valid'] += 1
        q1, _, q3 = statistics.quantiles(durations[policy], n=4)
        summary[policy] = {**dict(counts), 'median_us_per_graph': statistics.median(durations[policy]),
                           'q1_us_per_graph': q1, 'q3_us_per_graph': q3,
                           'all_us_per_graph': durations[policy]}
    assert summary['full'].get('invalid', 0) == summary['staged'].get('invalid', 0) == 0
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive_root', type=Path)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    root = args.archive_root
    sys.path.insert(0, str(root / 'pipeline-run/stage-10/experiment'))
    from config import MODEL_IDS
    from data import load_archive

    input_path = root / 'inputs/graph-coloring.json'
    cohort, _, _ = load_archive(input_path, lambda: None, binding_path=root / 'inputs/archive-binding.json')
    assert len(cohort.graphs) == 1482
    mean_omitted, outcomes = evaluate_archive(cohort, MODEL_IDS)
    original = outcomes['gpt4o']['original_all_but_one']
    assert round(100 * original[1], 4) == 2.8446 and round(100 * original[4], 4) == 4.4310
    sample = tuple(reference_cases(cohort.graphs))
    info = {
        'archive_sha256': hashlib.sha256(input_path.read_bytes()).hexdigest(),
        'graphs': len(cohort.graphs), 'mean_cluster_edges_omitted': mean_omitted,
        'outcome_order': ['shared_valid', 'shared_invalid', 'shared_abstain', 'refreshed_valid',
                          'refreshed_invalid', 'refreshed_abstain', 'refreshed_minus_shared_invalid'],
        'exact': outcomes,
        'pilot_n': len(sample), 'pilot_cases': [(g.key, seed) for g, _, seed in sample],
        'pilot_python': platform.python_version(), 'pilot_host': platform.platform(),
        'pilot_timing_rounds': 21, 'pilot': reference_summary(sample),
    }
    args.result.write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps({k: info[k] for k in ('graphs', 'mean_cluster_edges_omitted', 'exact', 'pilot_n', 'pilot')}, indent=2))


if __name__ == '__main__':
    main()
