"""Graph-weighted estimands, paired stratified bootstrap, and verification."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations, product
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from config import (
    ARCHIVE_ORDER, AUXILIARY_SEED_REPLICATES, BOOTSTRAP_BATCH_SIZE, BOOTSTRAP_PERCENTILES,
    BUDGETS, CONDITION_REGISTRY, CONDITION_REQUIRED_ESTIMANDS, DIAGNOSTIC_IDS,
    EXPECTED_GRAPH_COUNT, HYPOTHESIS_BUDGETS, MODEL_IDS, ORDERS, PRIMARY_BUDGETS,
    PRIMARY_METRIC, PRIMARY_METRIC_NAME, PRIMARY_SEED, PRIMARY_SEED_REPLICATES,
    RELEASE_POLICY_IDS, REPEAT_NAMES, REVERSE_ARCHIVE_ORDER, SCORE_FIELDS, SEEDS,
    STRATA, THRESHOLDS,
)
from data import (
    Cohort, DeadlineCheck, GraphRecord, canonicalize_graph, is_k_colorable,
    iter_archive_records, label_candidate, load_archive, prepare_sequences,
    require_frozen_inventory,
)
from model import (
    ExactAllEdgeFirstPass, PolicyScore, RefreshedAllButOneEdgeFirstPass,
    RefreshedFloorHalfEdgeFirstPass, RepeatConflictFirstPassMassExclusion,
    SchemaOnlyFirstPass, SharedAllButOneEdgeFirstPass, SharedFloorHalfEdgeFirstPass,
    ThreeWaySharedPassTermExclusion,
)

COVERAGE_POLICIES = {
    "all_but_one": ("shared_all_but_one_edge_first_pass", "refreshed_all_but_one_edge_first_pass"),
    "floor_half": ("shared_floor_half_edge_first_pass", "refreshed_floor_half_edge_first_pass"),
}
_EXACT = "exact_all_edge_first_pass"
_PRIMARY_POLICY = PRIMARY_METRIC["policy"]
_REPEAT, _TRIPLE = DIAGNOSTIC_IDS
_POLICY = {name: i for i, name in enumerate(RELEASE_POLICY_IDS)}
_ORDER = {name: i for i, name in enumerate(ORDERS)}
_MODEL = {name: i for i, name in enumerate(MODEL_IDS)}
_FIELD = {name: i for i, name in enumerate(SCORE_FIELDS)}
_ORACLE = _FIELD["oracle_coverage"]
_VALID = _FIELD["valid_release"]
_INVALID = _FIELD["invalid_release"]
_H2_GAP = Fraction(THRESHOLDS["H2_reversal_sequence_gap"])
_PP = "percentage_points"
_POOLED = "pooled"
_ALL = "all"
_PERCENTILE_KEYS = tuple(f"{p:g}" for p in BOOTSTRAP_PERCENTILES)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
Term = tuple[str, FloatArray, FloatArray | None]


@dataclass(frozen=True, slots=True)
class _Component:
    name: str
    unit: str
    terms: tuple[Term, ...]
    paired: bool = False
    details: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _Selection:
    graph_indices: IntArray
    model_ids: tuple[str, ...]
    metadata: dict
    unsupported_reason: str | None


@dataclass(frozen=True, slots=True)
class Estimator:
    id: str
    unit: str
    columns: tuple[tuple[str, int, int], ...]
    graph_indices: IntArray
    metadata: dict
    unsupported_reason: str | None
    paired: bool = False
    claim: str | None = None
    threshold: float | None = None


def _mean(name, values, unit="probability", *, paired=False):
    return _Component(name, unit, (("graph_mean", values, None),), paired)


def _model_selection(cell_graph_ids, model_ids):
    rows = np.asarray(cell_graph_ids, dtype=np.intp)
    models = np.asarray([_MODEL[model] for model in model_ids], dtype=np.intp)
    if not len(models):
        raise ValueError("A reporting cell requires at least one configured model.")
    return np.ix_(rows, models)


def _diagnostic_matrix(records, selection, fields):
    selected = records[selection]
    values = {name: np.empty(selected.shape, dtype=np.float64) for name in fields}
    for index, record in np.ndenumerate(selected):
        if not record["supported"]:
            raise ValueError("A supported cell contains an unsupported diagnostic.")
        for name in fields:
            values[name][index] = float(record[name])
    return values


def h1_components(diagnostic_records, cell_graph_ids, model_ids) -> tuple[_Component, ...]:
    low, high = HYPOTHESIS_BUDGETS["H1"]
    fields = (
        "refreshed_amplification", "shared_amplification", "refreshed_minus_shared",
        "contribution", "diagnostic_amplification", "attribution_margin",
    )
    selection = _model_selection(cell_graph_ids, model_ids)
    values = _diagnostic_matrix(diagnostic_records, selection, fields)
    selected = diagnostic_records[selection]
    positions = np.zeros(selected.shape, dtype=np.float64)
    for index, record in np.ndenumerate(selected):
        flags = record["qualification_flags"]
        if len(flags) != high or any(flags[:low]):
            raise ValueError("H1 qualification flags disagree with its prefix contrast.")
        positions[index] = sum(flags[low:high])
    graph = {name: vector.mean(axis=1) for name, vector in values.items()}
    components = [_mean(name, 100 * graph[name], _PP, paired=True) for name in fields]
    components.extend((
        _Component("attribution_share", "fraction", (
            ("removed_mass_over_total", graph["contribution"], graph["refreshed_amplification"]),
        )),
        _mean("qualifying_sequence_fraction", (positions > 0).mean(axis=1), "fraction"),
        _mean("qualifying_position_fraction", positions.mean(axis=1) / (high - low), "fraction"),
    ))
    return tuple(components)


def _difference(left, right):
    left_num, left_den = left
    right_num, right_den = right
    return left_num * right_den - right_num * left_den, left_den * right_den


def _meets_gap(pair, direction):
    numerator, denominator = pair
    return direction * numerator * _H2_GAP.denominator >= _H2_GAP.numerator * denominator


def h2_components(shared_scores, refreshed_scores, cell_graph_ids, model_ids) -> tuple[_Component, ...]:
    k2, k4 = HYPOTHESIS_BUDGETS["H2"]
    selection = _model_selection(cell_graph_ids, model_ids)
    shared, refreshed = shared_scores[selection], refreshed_scores[selection]
    graph_values = np.zeros((len(shared), 4), dtype=np.float64)
    for i, (shared_row, refreshed_row) in enumerate(zip(shared, refreshed, strict=True)):
        reversals = 0
        graph_gap = Fraction(0)
        for left, right in zip(shared_row, refreshed_row, strict=True):
            d2 = _difference(left.invalid_exact[k2 - 1], right.invalid_exact[k2 - 1])
            d4 = _difference(left.invalid_exact[k4 - 1], right.invalid_exact[k4 - 1])
            reversals += int(_meets_gap(d2, 1) and _meets_gap(d4, -1))
            graph_gap += Fraction(*d4)
        graph_gap /= len(model_ids)
        pair = (graph_gap.numerator, graph_gap.denominator)
        graph_values[i] = (
            100 * reversals / len(model_ids), 100 * _meets_gap(pair, 1),
            100 * _meets_gap(pair, -1), float(100 * graph_gap),
        )
    return (
        _mean("within_sequence_reversal_rate", graph_values[:, 0], "percent"),
        _mean("graph_share_shared_higher_k4", graph_values[:, 1], "percent"),
        _mean("graph_share_refreshed_higher_k4", graph_values[:, 2], "percent"),
        _mean("shared_minus_refreshed_k4", graph_values[:, 3], _PP, paired=True),
    )


def _within_group(values, group):
    counts = group.sum(axis=1)
    totals = np.where(group, values, 0.0).sum(axis=1)
    represented = counts > 0
    means = np.divide(totals, counts, out=np.zeros_like(totals), where=represented)
    return means, represented.astype(np.float64)


def _group_size(group):
    return {
        "graph_count": int(np.count_nonzero(group.any(axis=1))),
        "sequence_count": int(np.count_nonzero(group)),
    }


def h3_components(scores, sequences, cell_graph_ids, model_ids) -> tuple[_Component, ...]:
    base, terminal = HYPOTHESIS_BUDGETS["H3"]
    selection = _model_selection(cell_graph_ids, model_ids)
    selected = sequences[selection]
    groups = np.empty(selected.shape, dtype=object)
    singleton_counts = np.zeros(selected.shape, dtype=np.intp)
    for index, sequence in np.ndenumerate(selected):
        if not sequence.prefix_supported[terminal - 1] or sequence.h3_group == "unknown":
            raise ValueError("H3 requires a complete terminal prefix and a frozen group.")
        groups[index] = sequence.h3_group
        for candidate in sequence.candidates[:terminal]:
            if candidate.exact_valid:
                break
            if candidate.schema_ok and candidate.conflicts.bit_count() == 1:
                singleton_counts[index] += 1

    newly = groups == "newly_covered"
    persistent = groups == "persistent"
    eligible = newly | persistent
    details = {
        "newly_covered": _group_size(newly),
        "persistently_uncovered": _group_size(persistent),
        "exact_failure_at_k1": _group_size(eligible),
    }
    components = []
    for group_name, group in (
        ("all_sequences", np.ones(selected.shape, dtype=np.bool_)),
        ("newly_covered", newly),
        ("persistently_uncovered", persistent),
    ):
        size = _group_size(group)
        histogram = np.bincount(singleton_counts[group], minlength=terminal + 1)
        for count in range(terminal + 1):
            numer, denom = _within_group((singleton_counts == count).astype(np.float64), group)
            components.append(_Component(
                f"pre_valid_single_conflict_count/{group_name}/{count}", "fraction",
                ((group_name, numer, denom),),
                details={**size, "sequence_bin_count": int(histogram[count])},
            ))
        numer, denom = _within_group(singleton_counts.astype(np.float64), group)
        components.append(_Component(
            f"mean_pre_valid_single_conflicts/{group_name}", "candidates",
            ((group_name, numer, denom),), details=size,
        ))

    def gain(policy, column):
        values = scores[policy][selection]
        return values[:, :, terminal - 1, column] - values[:, :, base - 1, column]

    oracle, eligible_graph = _within_group(gain(_EXACT, _ORACLE), eligible)
    components.append(_Component(
        "oracle_coverage_gain", _PP, (("exact_failure_at_k1", 100 * oracle, eligible_graph),),
        details=details,
    ))
    for coverage, (shared, refreshed) in COVERAGE_POLICIES.items():
        invalid_gain = 100 * gain(refreshed, _INVALID)
        newly_term = ("newly_covered", *_within_group(invalid_gain, newly))
        persistent_term = ("persistently_uncovered", *_within_group(invalid_gain, persistent))
        for name, terms in (
            ("newly_covered_amplification", (newly_term,)),
            ("persistently_uncovered_amplification", (persistent_term,)),
            ("amplification_gap", (newly_term, persistent_term)),
        ):
            components.append(_Component(f"{coverage}/{name}", _PP, terms, details=details))
        for schedule, policy in (("shared", shared), ("refreshed", refreshed)):
            valid, _ = _within_group(gain(policy, _VALID), eligible)
            prefix = f"{coverage}/{schedule}"
            components.extend((
                _Component(
                    f"{prefix}/valid_release_gain", _PP,
                    (("exact_failure_at_k1", 100 * valid, eligible_graph),), details=details,
                ),
                _Component(
                    f"{prefix}/oracle_to_valid_release_conversion", "fraction",
                    (("valid_gain_over_oracle_gain", valid, oracle),), details=details,
                ),
            ))
    return tuple(components)


def h4_components(diagnostic_records, cell_graph_ids, model_ids) -> tuple[_Component, ...]:
    fields = ("exact_shared_invalid_release", "pairwise_approximation", "correction", "qualifies")
    values = _diagnostic_matrix(diagnostic_records, _model_selection(cell_graph_ids, model_ids), fields)
    return (
        _mean(fields[0], values[fields[0]].mean(axis=1)),
        _mean(fields[1], values[fields[1]].mean(axis=1)),
        _mean("joint_pass_correction", 100 * values["correction"].mean(axis=1), _PP, paired=True),
        _mean("qualifying_sequence_rate", 100 * values["qualifies"].mean(axis=1), "percent"),
    )


def _prepare_tables(scores, diagnostics, sequences):
    G = len(sequences)
    base_shape = (G, len(MODEL_IDS), len(ORDERS))
    grid = np.asarray(sequences, dtype=object)
    if G == 0:
        grid = grid.reshape(base_shape)
    if grid.shape != base_shape or set(scores) != set(RELEASE_POLICY_IDS):
        raise ValueError("Score policies or sequence axes disagree with the registry.")
    keys = tuple(grid[g, 0, 0].graph_key for g in range(G))
    if len(set(keys)) != G:
        raise ValueError("Repeated graph keys invalidate paired resampling.")
    shape = base_shape + (len(BUDGETS),)
    present = np.empty(shape, dtype=np.bool_)
    support = np.empty_like(present)
    order_names = tuple(ORDERS)
    for (g, a, o), sequence in np.ndenumerate(grid):
        if (
            sequence.graph_key != keys[g] or keys[g][0] not in STRATA
            or sequence.model != MODEL_IDS[a] or sequence.order != order_names[o]
        ):
            raise ValueError("An ordered sequence is stored on the wrong axis.")
        present[g, a, o] = [candidate.present for candidate in sequence.candidates]
        support[g, a, o] = sequence.prefix_supported
    if not np.array_equal(support, np.logical_and.accumulate(present, axis=-1)):
        raise ValueError("Frozen prefix support disagrees with candidate presence.")

    values = np.empty(
        base_shape + (len(RELEASE_POLICY_IDS), len(BUDGETS), len(SCORE_FIELDS)), dtype=np.float64,
    )
    objects = {}
    for policy, p in _POLICY.items():
        array = np.asarray(scores[policy], dtype=object)
        if G == 0:
            array = array.reshape(base_shape)
        if array.shape != base_shape:
            raise ValueError(f"Policy {policy!r} requires [graph, model, order] score records.")
        objects[policy] = array
        for index, score in np.ndenumerate(array):
            if not isinstance(score, PolicyScore) or not np.array_equal(score.support, support[index]):
                raise ValueError(f"Policy {policy!r} has a missing score or changed support.")
            values[index + (p,)] = score.prefix_values
        if not np.isfinite(values[..., p, :, :][support]).all():
            raise FloatingPointError(f"Nonfinite supported scores for {policy!r}.")

    diagnostic_tables = {}
    for diagnostic, hypothesis in ((_REPEAT, "H1"), (_TRIPLE, "H4")):
        budget = HYPOTHESIS_BUDGETS[hypothesis][-1]
        for coverage in COVERAGE_POLICIES:
            table = np.empty(base_shape, dtype=object)
            for index, sequence in np.ndenumerate(grid):
                key = (diagnostic, coverage, sequence.graph_key, sequence.model, sequence.order)
                record = diagnostics[key]
                if bool(record["supported"]) != support[index + (budget - 1,)]:
                    raise ValueError(f"Diagnostic {diagnostic!r} changes frozen support.")
                if (
                    diagnostic == _TRIPLE and coverage == "all_but_one"
                    and record["supported"] and record["correction"] != 0
                ):
                    raise ArithmeticError("All-but-one H4 structural-zero check failed.")
                table[index] = record
            diagnostic_tables[diagnostic, coverage] = table
    return grid, keys, present, values, objects, diagnostic_tables


def _select_cell(indices, models, present, requirements):
    selection = _model_selection(indices, models)
    affected = np.zeros((len(indices), len(models)), dtype=np.bool_)
    required_slots, missing_slots = {}, {}
    for order, budgets in requirements:
        length = max(budgets)
        missing = ~present[:, :, _ORDER[order], :length][selection]
        affected |= missing.any(axis=-1)
        repeats = tuple(REPEAT_NAMES[slot] for slot in ORDERS[order][:length])
        required_slots[order] = repeats
        missing_slots[order] = dict(zip(repeats, missing.sum(axis=(0, 1)).tolist(), strict=True))
    reason = None
    if not len(indices):
        reason = "empty_graph_cell"
    elif affected.any():
        reason = "missing_required_prefix"
    metadata = {
        "required_budgets": dict(requirements), "required_slots": required_slots,
        "missing_slots_by_order": missing_slots,
        "target_graph_count": len(indices), "target_sequence_count": len(indices) * len(models),
        "affected_graph_count": int(np.count_nonzero(affected.any(axis=1))),
        "affected_sequence_count": int(np.count_nonzero(affected)),
    }
    return _Selection(indices, models, metadata, reason)


def build_estimands(scores, diagnostics, sequences, check_deadline: DeadlineCheck):
    """Build a float64 [graph, component] matrix for the reporting cells."""
    check_deadline()
    grid, keys, present, values, objects, diagnostic_tables = _prepare_tables(scores, diagnostics, sequences)
    G = len(keys)
    stratum_indices = {s: tuple(i for i, key in enumerate(keys) if key[0] == s) for s in STRATA}
    columns, descriptors = [], []
    column_index = {}
    failures = Counter()

    def column(indices, contributions, name):
        contributions = np.asarray(contributions, dtype=np.float64)
        if contributions.shape != indices.shape:
            raise ValueError(f"Wrong graph-vector shape for {name}.")
        if not np.isfinite(contributions).all():
            raise FloatingPointError(f"Nonfinite graph contributions for {name}.")
        vector = np.zeros(G, dtype=np.float64)
        vector[indices] = contributions
        matches = column_index.setdefault(hash(vector.tobytes()), [])
        for i in matches:
            if np.array_equal(vector, columns[i]):
                return i
        index = len(columns)
        matches.append(index)
        columns.append(vector)
        return index

    def add(name, component, cell, conditions, location, *, claim=None):
        reason = cell.unsupported_reason
        metadata = {**cell.metadata, **location, "condition_dependencies": conditions}
        terms = []
        if reason is None:
            metadata.update(component.details)
            for label, numerator, denominator in component.terms:
                if denominator is None:
                    denominator = np.ones(len(cell.graph_indices), dtype=np.float64)
                if np.any(denominator < 0):
                    raise ArithmeticError(f"A ratio denominator is negative for {name}.")
                terms.append((
                    label, column(cell.graph_indices, numerator, name),
                    column(cell.graph_indices, denominator, name),
                ))
        else:
            failures[reason] += 1
        descriptors.append(Estimator(
            name, component.unit, tuple(terms), cell.graph_indices, metadata, reason,
            component.paired, None if claim is None else claim[0],
            None if claim is None else float(THRESHOLDS[claim[1]]),
        ))

    claim_keys = {
        ("H1", "all_but_one", "refreshed_amplification"): ("H1_amplification", "H1_amplification_pp"),
        ("H1", "all_but_one", "attribution_margin"): ("H1_attribution", "H1_attribution_margin_pp"),
        ("H2", "all_but_one", "within_sequence_reversal_rate"): ("H2", "H2_reversal_rate_percent"),
        ("H4", "floor_half", "joint_pass_correction"): ("H4", "H4_joint_pass_correction_pp"),
    }
    terminal = BUDGETS[-1]
    for stratum in (*STRATA, _ALL):
        indices = np.arange(G, dtype=np.intp) if stratum == _ALL else np.asarray(stratum_indices[stratum], dtype=np.intp)
        for model in (*MODEL_IDS, _POOLED):
            models = MODEL_IDS if model == _POOLED else (model,)
            graph_models = _model_selection(indices, models)
            base_location = {"stratum": stratum, "model": model}
            for order, o in _ORDER.items():
                check_deadline()
                suffix = f"{stratum}/{model}/{order}"
                location = {**base_location, "order": order}
                headline = stratum == _ALL and model == _POOLED and order == ARCHIVE_ORDER
                cells = {k: _select_cell(indices, models, present, ((order, (k,)),)) for k in BUDGETS}
                order_values = {policy: values[:, :, o, p] for policy, p in _POLICY.items()}
                pooled_values = {policy: array[graph_models].mean(axis=1) for policy, array in order_values.items()}

                for policy, rows in pooled_values.items():
                    for k, cell in cells.items():
                        row = rows[:, k - 1]
                        released = row[:, _VALID] + row[:, _INVALID]
                        prefix = f"policy/{policy}/K{k}"
                        metadata = {**location, "policy": policy, "budget": k}
                        for i, metric in enumerate(SCORE_FIELDS):
                            unit = "edge_checks" if metric == "expected_edge_checks" else "probability"
                            add(f"{prefix}/{metric}/{suffix}", _mean(metric, row[:, i], unit), cell, (policy,), metadata)
                        add(f"{prefix}/total_release/{suffix}", _mean("total_release", released), cell, (policy,), metadata)
                        conditional = _Component(
                            "conditional_invalid_release", "probability",
                            (("invalid_over_total_release", row[:, _INVALID], released),),
                        )
                        add(f"{prefix}/conditional_invalid_release/{suffix}", conditional, cell, (policy,), metadata)

                for coverage, (shared, refreshed) in COVERAGE_POLICIES.items():
                    name = "refreshed_minus_shared_invalid_release_k5"
                    diff = pooled_values[refreshed][:, -1, _INVALID] - pooled_values[shared][:, -1, _INVALID]
                    add(f"secondary/{coverage}/{name}/{suffix}", _mean(name, 100 * diff, _PP, paired=True),
                        cells[terminal], (refreshed, shared), {**location, "coverage": coverage})
                for metric in ("invalid_release", "valid_release", "abstention"):
                    i = _FIELD[metric]
                    diff = pooled_values[_PRIMARY_POLICY][:, -1, i] - pooled_values[_EXACT][:, -1, i]
                    name = f"shared_all_but_one_minus_exact_{metric}_k5"
                    add(f"secondary/{name}/{suffix}", _mean(name, 100 * diff, _PP, paired=True),
                        cells[terminal], (_PRIMARY_POLICY, _EXACT), location)

                if stratum == _ALL and model == PRIMARY_METRIC["model"] and order == PRIMARY_METRIC["order"]:
                    low, high = PRIMARY_BUDGETS
                    rows = pooled_values[_PRIMARY_POLICY]
                    delta = 100 * (rows[:, high - 1, _INVALID] - rows[:, low - 1, _INVALID])
                    cell = _select_cell(indices, models, present, ((order, PRIMARY_BUDGETS),))
                    add(
                        PRIMARY_METRIC_NAME, _mean(PRIMARY_METRIC_NAME, delta, _PP, paired=True),
                        cell, (_PRIMARY_POLICY,),
                        {**location, "policy": _PRIMARY_POLICY, "direction": PRIMARY_METRIC["direction"]},
                    )

                hypothesis_cells = {
                    h: _select_cell(indices, models, present, ((order, budgets),))
                    for h, budgets in HYPOTHESIS_BUDGETS.items()
                }
                usable = {
                    h: indices if cell.unsupported_reason is None else indices[:0]
                    for h, cell in hypothesis_cells.items()
                }
                for coverage, (shared, refreshed) in COVERAGE_POLICIES.items():
                    h1 = h1_components(diagnostic_tables[_REPEAT, coverage][:, :, o], usable["H1"], models)
                    h2 = h2_components(objects[shared][:, :, o], objects[refreshed][:, :, o], usable["H2"], models)
                    h4 = h4_components(diagnostic_tables[_TRIPLE, coverage][:, :, o], usable["H4"], models)
                    for hypothesis, components, dependencies in (
                        ("H1", h1, (refreshed, shared, _REPEAT)),
                        ("H2", h2, (shared, refreshed)),
                        ("H4", h4, (shared, _TRIPLE)),
                    ):
                        for component in components:
                            claim = claim_keys.get((hypothesis, coverage, component.name)) if headline else None
                            add(f"{hypothesis}/{coverage}/{component.name}/{suffix}", component,
                                hypothesis_cells[hypothesis], dependencies, {**location, "coverage": coverage},
                                claim=claim)
                for component in h3_components(order_values, grid[:, :, o], usable["H3"], models):
                    coverage, _, endpoint = component.name.partition("/")
                    dependencies = (_EXACT,)
                    metadata = dict(location)
                    if coverage in COVERAGE_POLICIES:
                        shared, refreshed = COVERAGE_POLICIES[coverage]
                        dependencies += (shared if endpoint.startswith("shared/") else refreshed,)
                        metadata["coverage"] = coverage
                    claim = (
                        ("H3", "H3_amplification_gap_pp")
                        if headline and component.name == "all_but_one/amplification_gap" else None
                    )
                    add(f"H3/{component.name}/{suffix}", component, hypothesis_cells["H3"],
                        dependencies, metadata, claim=claim)

            check_deadline()
            for k in BUDGETS:
                cell = _select_cell(indices, models, present, (
                    (ARCHIVE_ORDER, (k,)), (REVERSE_ARCHIVE_ORDER, (k,)),
                ))
                for policy, p in _POLICY.items():
                    archive = values[:, :, _ORDER[ARCHIVE_ORDER], p, k - 1][graph_models]
                    reverse = values[:, :, _ORDER[REVERSE_ARCHIVE_ORDER], p, k - 1][graph_models]
                    diff = (reverse - archive).mean(axis=1)
                    metadata = {
                        **base_location, "order": "reverse_minus_archive", "policy": policy, "budget": k,
                    }
                    for i, metric in enumerate(SCORE_FIELDS):
                        edge_checks = metric == "expected_edge_checks"
                        component = _mean(metric, diff[:, i] if edge_checks else 100 * diff[:, i],
                                          "edge_checks" if edge_checks else _PP, paired=True)
                        add(f"order_sensitivity/{policy}/K{k}/{metric}/{stratum}/{model}",
                            component, cell, (policy,), metadata)

    ids = {descriptor.id for descriptor in descriptors}
    if len(ids) != len(descriptors):
        raise ValueError("Duplicate aggregate estimator ID.")
    required_ids = {endpoint for endpoints in CONDITION_REQUIRED_ESTIMANDS.values() for endpoint in endpoints}
    if not required_ids <= ids:
        raise ValueError(f"Missing required estimands: {sorted(required_ids - ids)!r}.")
    matrix = np.column_stack(columns) if columns else np.empty((G, 0), dtype=np.float64)
    counts = {
        "graph_count": G, "stratum_indices": stratum_indices,
        "stratum_graph_counts": {key: len(rows) for key, rows in stratum_indices.items()},
        "estimand_count": len(descriptors), "unsupported_estimands": dict(failures),
        "aggregation_component_count": matrix.shape[1],
    }
    check_deadline()
    return matrix, tuple(descriptors), counts


def bootstrap_weight_batches(stratum_indices, seed, replicate_count, batch_size, check_deadline):
    """Yield integer graph multiplicities with shape [replicate, graph]."""
    if replicate_count < 1 or batch_size < 1:
        raise ValueError("Bootstrap replication and batch counts must be positive.")
    if set(stratum_indices) - set(STRATA):
        raise ValueError("Unexpected bootstrap stratum.")
    indices = [np.asarray(stratum_indices.get(stratum, ()), dtype=np.intp) for stratum in STRATA]
    flat = np.concatenate(indices)
    if not np.array_equal(np.sort(flat), np.arange(len(flat))):
        raise ValueError("Stratum rows must partition the graph axis.")
    streams = np.random.SeedSequence(seed).spawn(len(STRATA))
    generators = [np.random.Generator(np.random.PCG64(stream)) for stream in streams]
    for start in range(0, replicate_count, batch_size):
        check_deadline()
        batch = min(batch_size, replicate_count - start)
        weights = np.zeros((batch, len(flat)), dtype=np.intp)
        for rows, generator in zip(indices, generators, strict=True):
            n = len(rows)
            if not n:
                continue
            draws = generator.integers(0, n, size=(batch, n), dtype=np.int64)
            offset = np.arange(batch, dtype=np.int64)[:, None] * n
            counts = np.bincount((draws + offset).ravel(), minlength=batch * n).reshape(batch, n)
            if np.any(counts.sum(axis=1) != n):
                raise ArithmeticError("A bootstrap draw changed a stratum size.")
            weights[:, rows] = counts
        yield weights


def _reduce(totals, descriptor):
    result = np.zeros(totals.shape[0], dtype=np.float64)
    defined = np.ones(totals.shape[0], dtype=np.bool_)
    for i, (_, num_column, den_column) in enumerate(descriptor.columns):
        numerator, denominator = totals[:, num_column], totals[:, den_column]
        if (
            not np.isfinite(numerator).all() or not np.isfinite(denominator).all()
            or np.any(denominator < 0)
        ):
            raise FloatingPointError(f"Invalid components for {descriptor.id}.")
        positive = denominator > 0
        defined &= positive
        with np.errstate(over="ignore", invalid="ignore"):
            ratio = np.divide(numerator, denominator, where=positive, out=np.zeros_like(result))
            result += ratio if i == 0 else -ratio
        if not np.isfinite(ratio[positive]).all():
            raise FloatingPointError(f"Nonfinite ratio component for {descriptor.id}.")
    if not np.isfinite(result[defined]).all():
        raise FloatingPointError(f"Nonfinite estimate for {descriptor.id}.")
    return result, defined


def _numeric_summary(values):
    size = len(values)
    mean = float(values.mean()) if size else None
    std = float(values.std(ddof=1)) if size > 1 else None
    if any(value is not None and not isfinite(value) for value in (mean, std)):
        raise FloatingPointError("A numerical summary is nonfinite.")
    return {"count": size, "mean": mean, "std": std}


def _condition_seed_results(estimates, replicate_count):
    conditions = {}
    for condition, endpoints in CONDITION_REQUIRED_ESTIMANDS.items():
        endpoint_statuses = {}
        for endpoint in endpoints:
            estimate = estimates[endpoint]
            if estimate["status"] == "unsupported":
                status = "unsupported"
            elif estimate["point_status"] != "ok" or estimate["defined_draws"] != replicate_count:
                status = "undefined"
            else:
                required_values = (estimate["point_value"], estimate["mean"], *estimate["percentiles"].values())
                if any(value is None or not isfinite(value) for value in required_values):
                    raise FloatingPointError(f"Nonfinite required summary for {endpoint}.")
                status = "finite"
            endpoint_statuses[endpoint] = status
        counts = Counter(endpoint_statuses.values())
        if counts["unsupported"]:
            status = "unsupported"
        elif counts["undefined"]:
            status = "undefined"
        else:
            status = "success"
        conditions[condition] = {
            "status": status, "required_endpoint_statuses": endpoint_statuses,
            "finite_required_estimates": counts["finite"],
            "undefined_required_estimates": counts["undefined"],
            "unsupported_required_estimates": counts["unsupported"],
        }
    return conditions


def analyze_seed(matrix, descriptors, stratum_indices, seed, check_deadline) -> dict:
    """Apply identical replicate weights to every estimator at this seed."""
    if seed not in SEEDS:
        raise ValueError(f"Seed {seed} is outside the frozen bootstrap schedule.")
    n = PRIMARY_SEED_REPLICATES if seed == PRIMARY_SEED else AUXILIARY_SEED_REPLICATES
    totals = np.empty((n, matrix.shape[1]), dtype=np.float64, order="F")
    cursor = 0
    for weights in bootstrap_weight_batches(stratum_indices, seed, n, BOOTSTRAP_BATCH_SIZE, check_deadline):
        end = cursor + len(weights)
        totals[cursor:end] = weights.astype(np.float64) @ matrix
        cursor = end
    if cursor != n:
        raise RuntimeError("Incomplete bootstrap replicate schedule.")

    point_totals = matrix.sum(axis=0, keepdims=True)
    estimates = {}
    for i, descriptor in enumerate(descriptors):
        if i % 128 == 0:
            check_deadline()
        reason = descriptor.unsupported_reason
        if reason is not None:
            estimates[descriptor.id] = {
                "status": "unsupported", "reason": reason, "point_status": "unsupported", "point_value": None,
                "defined_draws": 0, "undefined_draws": 0, "unsupported_draws": n,
                "mean": None, "std": None, "percentiles": dict.fromkeys(_PERCENTILE_KEYS),
                "percentile_scope": None, "descriptive_percentiles_on_defined_draws": None,
            }
            continue

        values, defined = _reduce(totals, descriptor)
        point, point_defined = _reduce(point_totals, descriptor)
        draws = values[defined]
        summary = _numeric_summary(draws)
        quantiles = None
        if len(draws):
            by_percentile = np.percentile(draws, BOOTSTRAP_PERCENTILES, method="linear")
            if not np.isfinite(by_percentile).all():
                raise FloatingPointError(f"Nonfinite bootstrap percentiles for {descriptor.id}.")
            quantiles = dict(zip(_PERCENTILE_KEYS, by_percentile.tolist(), strict=True))
        if len(draws) == n:
            status, reason, scope = "ok", None, "all_draws"
        elif len(draws):
            status, reason, scope = "partially_undefined", "zero_denominator_in_some_draws", "defined_draws_only"
        else:
            status, reason, scope = "undefined", "zero_denominator_in_every_draw", None
        estimates[descriptor.id] = {
            "status": status, "reason": reason,
            "point_status": "ok" if point_defined[0] else "undefined",
            "point_value": float(point[0]) if point_defined[0] else None,
            "defined_draws": len(draws), "undefined_draws": n - len(draws), "unsupported_draws": 0,
            "mean": summary["mean"], "std": summary["std"],
            "percentiles": quantiles if scope == "all_draws" else dict.fromkeys(_PERCENTILE_KEYS),
            "percentile_scope": scope,
            "descriptive_percentiles_on_defined_draws": quantiles if scope == "defined_draws_only" else None,
        }

    conditions = _condition_seed_results(estimates, n)
    check_deadline()
    return {"seed": seed, "replicate_count": n, "estimands": estimates, "conditions": conditions}


def _graph_summary(matrix, descriptor):
    summaries, dz = {}, None
    for label, num_column, den_column in descriptor.columns:
        num = matrix[descriptor.graph_indices, num_column]
        den = matrix[descriptor.graph_indices, den_column]
        summary = _numeric_summary(num)
        summaries[label] = {
            "numerator": summary, "denominator": _numeric_summary(den),
            "numerator_among_positive_denominator": _numeric_summary(num[den > 0]),
        }
        if descriptor.paired and len(descriptor.columns) == 1 and np.all(den == 1.0):
            std = summary["std"]
            if std is not None and std > 0.0:
                dz = summary["mean"] / std
    return summaries, dz


def _across_seed_summaries(reports):
    def summarize(values):
        return _numeric_summary(np.asarray([value for value in values if value is not None], dtype=np.float64))

    result = {
        "mean": summarize(report["mean"] for report in reports),
        "std": summarize(report["std"] for report in reports),
        "percentiles": {key: summarize(report["percentiles"][key] for report in reports) for key in _PERCENTILE_KEYS},
        "percentile_scope_counts": dict(Counter(report["percentile_scope"] or report["status"] for report in reports)),
    }
    conditional = [
        report for report in reports
        if report.get("descriptive_percentiles_on_defined_draws") is not None
    ]
    if conditional:
        result["descriptive_percentiles_on_defined_draws"] = {
            key: summarize(report["descriptive_percentiles_on_defined_draws"][key] for report in conditional)
            for key in _PERCENTILE_KEYS
        }
    return result


def decide_claim(point_status, lower_95, upper_95, threshold) -> str:
    if point_status != "ok" or lower_95 is None or upper_95 is None:
        return "unresolved"
    if not isfinite(lower_95) or not isfinite(upper_95) or lower_95 > upper_95:
        return "unresolved"
    if upper_95 < threshold:
        return "rejected"
    if lower_95 >= threshold:
        return "supported"
    return "unresolved"


def _joint_h1(amplification, attribution):
    if amplification == attribution == "supported":
        return "supported"
    if "rejected" in (amplification, attribution):
        return "rejected"
    return "unresolved"


def summarize_conditions(seed_reports, seed_attempts=None):
    attempts = {} if seed_attempts is None else seed_attempts
    failed = {"timed_out", "numerical_failure", "failed", "interrupted"}
    conditions = {}
    for condition in CONDITION_REGISTRY:
        statuses = {}
        for seed in SEEDS:
            attempt = attempts.get(seed, {}).get("status")
            report = seed_reports.get(seed)
            if attempt in failed:
                statuses[seed] = attempt
            elif report is not None:
                statuses[seed] = report["conditions"][condition]["status"]
            else:
                statuses[seed] = "incomplete"
        count = Counter(statuses.values())
        conditions[condition] = {
            "success_rate": count["success"] / len(SEEDS), "scheduled_seeds": len(SEEDS),
            "successful_seeds": count["success"], "status_counts": dict(count),
            "seed_statuses": statuses, "required_estimands": CONDITION_REQUIRED_ESTIMANDS[condition],
        }
    return conditions


def summarize_results(
    matrix, descriptors, seed_reports: Mapping[int, dict], counts, *, seed_attempts=None, subset=False,
) -> dict:
    if set(seed_reports) - set(SEEDS):
        raise ValueError("Seed reports include a seed outside the frozen schedule.")
    point_totals = matrix.sum(axis=0, keepdims=True)
    primary = seed_reports.get(PRIMARY_SEED, {}).get("estimands", {})
    estimates, decisions = {}, {}
    for descriptor in descriptors:
        value, graph_summary, dz = None, {}, None
        reason = descriptor.unsupported_reason
        status = "unsupported"
        if reason is None:
            values, defined = _reduce(point_totals, descriptor)
            status = "ok" if defined[0] else "undefined"
            reason = None if defined[0] else "zero_denominator"
            value = float(values[0]) if defined[0] else None
            graph_summary, dz = _graph_summary(matrix, descriptor)

        bootstrap = primary.get(descriptor.id)
        interval_status = status
        interval = one_sided = None
        if status == "ok":
            if bootstrap is None:
                interval_status = "primary_seed_incomplete"
            elif bootstrap["defined_draws"] == 0:
                interval_status = "no_defined_bootstrap_draws"
            elif (
                bootstrap["defined_draws"] != PRIMARY_SEED_REPLICATES
                or bootstrap["undefined_draws"] != 0
                or bootstrap["percentile_scope"] != "all_draws"
            ):
                interval_status = "undefined_bootstrap_draws"
            else:
                quantiles = bootstrap["percentiles"]
                if any(v is None or not isfinite(v) for v in quantiles.values()):
                    raise FloatingPointError(f"Invalid primary bounds for {descriptor.id}.")
                interval = [quantiles["2.5"], quantiles["97.5"]]
                one_sided = {"lower": quantiles["5"], "upper": quantiles["95"]}
        reports = [
            seed_reports[seed]["estimands"][descriptor.id]
            for seed in SEEDS
            if descriptor.id in seed_reports.get(seed, {}).get("estimands", {})
        ]
        draw_report = bootstrap or {}
        estimates[descriptor.id] = {
            **descriptor.metadata, "value": value, "unit": descriptor.unit,
            "status": status, "reason": reason,
            "interval_95": interval, "interval_status": interval_status, "one_sided_95": one_sided,
            "primary_defined_draws": draw_report.get("defined_draws"),
            "primary_undefined_draws": draw_report.get("undefined_draws"),
            "primary_percentile_scope": draw_report.get("percentile_scope"),
            "primary_descriptive_percentiles_on_defined_draws": draw_report.get("descriptive_percentiles_on_defined_draws"),
            "graph_components": graph_summary, "cohens_d_z": dz,
            "across_seed_bootstrap_summaries": _across_seed_summaries(reports),
        }
        if descriptor.claim is not None:
            lower = None if one_sided is None or subset else one_sided["lower"]
            upper = None if one_sided is None or subset else one_sided["upper"]
            decisions[descriptor.claim] = {
                "decision": decide_claim(status, lower, upper, descriptor.threshold),
                "estimand_id": descriptor.id, "threshold": descriptor.threshold, "unit": descriptor.unit,
                "one_sided_95_lower": lower, "one_sided_95_upper": upper,
                "bounds_status": "subset_descriptive_only" if subset else interval_status,
            }

    h1_components_names = ("H1_amplification", "H1_attribution")
    h1_joint = _joint_h1(*(decisions[name]["decision"] for name in h1_components_names))
    decisions["H1"] = {"decision": h1_joint, "components": list(h1_components_names)}
    return {
        "analysis_scope": "subset" if subset else "frozen_cohort",
        "primary_delta": estimates[PRIMARY_METRIC_NAME], "estimands": estimates,
        "hypotheses": decisions, "conditions": summarize_conditions(seed_reports, seed_attempts),
        "counts": counts, "primary_seed": PRIMARY_SEED,
        "completed_seed_ids": [seed for seed in SEEDS if seed in seed_reports],
    }


class VerificationError(RuntimeError):
    """A verification failure with the completed test report attached."""

    def __init__(self, name: str, report: dict):
        super().__init__(f"Replay verification failed in {name}.")
        self.report = report


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _expect_value_error(operation, text):
    try:
        operation()
    except ValueError as error:
        _require(text in str(error), f"Unexpected validation error: {error}")
        return
    raise AssertionError(f"Expected a validation error containing {text!r}.")


def _fixture_cohort():
    cases = (
        ("7v3c", "edgeless", 0, ("malformed", 0, 0, 0, 0)),
        ("7v3c", "one_edge", 1, (1, 0, "malformed", 1, 0)),
        ("8v4c", "subsumed", 4, (1, 2, 3, 0, 1)),
        ("8v4c", "distinct", 4, (1, 2, 4, 0, 4)),
        ("8v4c", "repeated", 4, (1, 1, 3, 0, 2)),
        ("8v4c", "missing", 2, (1, None, 2, "malformed", 0)),
    )
    graphs, pools = [], []
    for stratum, graph_id, M, slots in cases:
        N, colors = (7, 3) if stratum == "7v3c" else (8, 4)
        edges = tuple((2 * i, 2 * i + 1) for i in range(M))
        graph = GraphRecord((stratum, graph_id), N, colors, edges, True, True)
        row = []
        for bits in slots:
            if type(bits) is int:
                assignment = ["0"] * N
                for i, (_, v) in enumerate(edges):
                    assignment[v] = "0" if bits & (1 << i) else "1"
                candidate = label_candidate(True, "|".join(assignment), graph)
                _require(candidate.conflicts == bits, "Fixture coloring has wrong conflicts.")
            else:
                candidate = label_candidate(bits is not None, bits, graph)
            row.append(candidate)
        graphs.append(graph)
        pools.append(tuple(tuple(row) for _ in MODEL_IDS))
    return Cohort(tuple(graphs), tuple(pools))


def _enumerate(sequence, m, refreshed):
    length = sum(sequence.prefix_supported)
    candidates = sequence.candidates[:length]
    masks = [sum(1 << e for e in subset) for subset in combinations(range(sequence.M), m)]
    draws = product(masks, repeat=length) if refreshed else ((mask,) * length for mask in masks)
    reached, accepted, checks = [0] * length, [0] * length, [0] * length
    total = 0
    for draw in draws:
        total += 1
        for i, (candidate, mask) in enumerate(zip(candidates, draw, strict=True)):
            reached[i] += 1
            if candidate.schema_ok:
                checks[i] += m
                if candidate.conflicts & mask == 0:
                    accepted[i] += 1
                    break
    rows = np.empty((length, len(SCORE_FIELDS)), dtype=np.float64)
    valid = invalid = cost = 0
    covered = False
    invalid_exact = []
    for i, candidate in enumerate(candidates):
        covered |= candidate.exact_valid is True
        if candidate.exact_valid:
            valid += accepted[i]
        else:
            invalid += accepted[i]
        cost += checks[i]
        rows[i] = (float(covered), valid / total, invalid / total, (total - valid - invalid) / total, cost / total)
        invalid_exact.append(Fraction(invalid, total))
    return (
        tuple(Fraction(value, total) for value in reached),
        tuple(Fraction(value, total) for value in accepted),
        tuple(invalid_exact), rows,
    )


def _verify_archive_fixture(check_deadline):
    valid = "0|0|1|1|0|0|0"
    conflicting = "0|0|0|1|0|0|0"
    witness_order = ["v3", "v1", "v2", "v4", "v5", "v6", "v7"]
    responses = {
        "gpt4o": {
            "repeat0": {"raw_response": valid, "parsed_response": conflicting},
            "repeat1": {"parsed_response": None},
            "repeat2": {"parsed_response": valid},
        },
    }
    record = {
        "id": "fixture", "task": "formal_math", "stratum": "7v3c",
        "vertices": sorted(witness_order), "witness_vertex_order": witness_order,
        "colorable": True, "edges": [["v3", "v2"], ["v1", "v4"]], "responses": responses,
    }
    nonformal = {**record, "id": "other", "task": "natural_language"}
    without_task = {key: value for key, value in record.items() if key != "task"}
    unscoped = {"gpt4o": {repeat: valid for repeat in REPEAT_NAMES}}
    mixed = {
        **without_task, "responses": {"formal_math": responses},
        "parsed_responses": unscoped,
    }

    with TemporaryDirectory(prefix="replay-verification-") as directory:
        archive = Path(directory) / "archive.json"
        archive.write_text(json.dumps({"graphs": [mixed, nonformal]}), encoding="utf-8")
        cohort, audit, provenance = load_archive(archive, check_deadline)
        _require(audit["observed_graph_count"] == 2 and audit["retained_graph_count"] == 1, "Wrong task cohort.")
        _require(provenance["archive_revision_status"] == "expected_only", "Unverified revision asserted.")
        row = cohort.candidates[0][0]
        _require(cohort.graphs[0].edges == ((0, 2), (1, 3)), "Explicit witness token order was changed.")
        _require(row[0].conflicts == 1 and row[2].exact_valid, "An unscoped sibling supplied the witness.")
        _require(row[1].present and not row[1].schema_ok and not row[4].present, "Wrong slot status.")
        counts = audit["by_stratum_model"]["7v3c"]["gpt4o"]["retained"]
        _require((counts["missing"], counts["malformed"]) == (2, 1), "Wrong slot inventory.")
        _require(not audit["inventory_matches_expected"], "A truncated fixture passed inventory.")
        _expect_value_error(lambda: require_frozen_inventory(audit), "expected_total_count")
        total_only = {**audit, "observed_graph_count": EXPECTED_GRAPH_COUNT}
        _expect_value_error(lambda: require_frozen_inventory(total_only), "required_strata_observed")

        missing_order = {key: value for key, value in record.items() if key != "witness_vertex_order"}
        raw = {**record, "responses": {"gpt4o": {"repeat0": valid}}}
        raw_only = {**record, "responses": {"gpt4o": {"repeat0": {"raw_response": valid}}}}
        _expect_value_error(lambda: tuple(iter_archive_records([without_task])), "explicit task")
        _expect_value_error(lambda: tuple(iter_archive_records([missing_order])), "witness token order")
        _expect_value_error(lambda: tuple(iter_archive_records([raw])), "explicit parsed field")
        _expect_value_error(lambda: tuple(iter_archive_records([raw_only])), "explicit parsed field")
        unbound_formal = {**mixed, "responses": {"formal_math": {}}}
        _expect_value_error(lambda: tuple(iter_archive_records([unbound_formal])), "Unscoped candidate")

        numeric = {
            "id": "numeric", "stratum": "7v3c", "task": "formal_math", "colorable": True,
            "nodes": [2, 0, 1, 3, 4, 5, 6], "index_base": 0, "edges": [[0, 1]],
            "parsed_responses": {"gpt4o": ["0|0|1|0|0|0|0"]},
        }
        _expect_value_error(lambda: tuple(iter_archive_records([numeric])), "witness token order")
        numeric["witness_vertex_index_base"] = 0
        archive.write_text(json.dumps([numeric]), encoding="utf-8")
        numeric_cohort, _, _ = load_archive(archive, check_deadline)
        _require(numeric_cohort.candidates[0][0][0].conflicts == 1, "Generic nodes order changed validity.")
        contradictory = {**numeric, "witness_vertex_order": numeric["nodes"]}
        _expect_value_error(lambda: tuple(iter_archive_records([contradictory])), "orders disagree")

        plain = {
            "stratum": "7v3c", "id": "bound", "colorable": True,
            "edges": [[1, 3], [2, 4]], "responses": {"gpt4o": [valid, None]},
        }
        staged = json.dumps([plain]).encode("utf-8")
        archive.write_bytes(staged)
        binding = Path(directory) / "binding.json"
        binding.write_text(json.dumps({
            "input_sha256": hashlib.sha256(staged).hexdigest(), "task": "formal_math",
            "vertex_index_base": 1, "parsed_container": "responses",
        }), encoding="utf-8")
        bound, _, provenance = load_archive(archive, check_deadline, binding_path=binding)
        _require(bound.candidates[0][0][0].exact_valid, "Explicit parsed-container binding failed.")
        _require(provenance["archive_binding"]["vertex_index_base"] == 1, "Missing binding provenance.")
        archive.write_bytes(staged + b"\n")
        _expect_value_error(lambda: load_archive(archive, check_deadline, binding_path=binding), "input_sha256")


def _verify_seed_reporting(check_deadline):
    indices = {STRATA[0]: (0, 1), STRATA[1]: ()}
    rows = np.arange(2, dtype=np.intp)
    matrix = np.asarray([[8., 1., 0., 0., 1., 0.], [0., 0., 1., 1., 1., 0.]])
    endpoints = dict.fromkeys(
        endpoint for required in CONDITION_REQUIRED_ESTIMANDS.values() for endpoint in required
    )
    missing = f"policy/{_PRIMARY_POLICY}/K5/invalid_release/all/gpt4o/{ARCHIVE_ORDER}"
    descriptors = [
        Estimator(endpoint, _PP, (), rows, {}, "missing_required_prefix")
        if endpoint == missing
        else Estimator(endpoint, _PP, (("mean", 5, 4),), rows, {}, None)
        for endpoint in endpoints
    ]
    descriptors.extend((
        Estimator("fixture_k1", _PP, (("mean", 5, 4),), rows, {}, None),
        Estimator("fixture_h1_magnitude", _PP, (("mean", 5, 4),), rows, {}, None,
                  claim="H1_amplification", threshold=1.0),
        Estimator("fixture_h1_margin", _PP, (("mean", 5, 4),), rows, {}, None,
                  claim="H1_attribution", threshold=0.0),
        Estimator("fixture_h3", _PP, (("new", 0, 1), ("persistent", 2, 3)), rows, {}, None,
                  claim="H3", threshold=2.0),
    ))
    seed = analyze_seed(matrix, descriptors, indices, PRIMARY_SEED, check_deadline)
    _require(seed["estimands"]["fixture_k1"]["status"] == "ok", "Finite K=1 fixture failed.")
    condition = seed["conditions"][_PRIMARY_POLICY]
    _require(condition["finite_required_estimates"] > 0, "Fixture needs finite mandatory endpoints.")
    _require(condition["status"] == "unsupported", "A finite endpoint masked an unsupported endpoint.")
    _require(seed["conditions"][_EXACT]["status"] == "success", "Supported control did not succeed.")
    subgroup = seed["estimands"]["fixture_h3"]
    _require(0 < subgroup["undefined_draws"] < PRIMARY_SEED_REPLICATES, "Sparse-group draws were lost.")
    _require(subgroup["descriptive_percentiles_on_defined_draws"]["5"] == 7.0, "Wrong conditional summary.")
    _require(subgroup["percentiles"]["5"] is None, "Conditional percentile became an inferential bound.")
    aggregate = summarize_results(
        matrix, descriptors, {PRIMARY_SEED: seed}, {},
        seed_attempts={SEEDS[1]: {"status": "numerical_failure"}},
    )
    h3 = aggregate["estimands"]["fixture_h3"]
    _require(aggregate["hypotheses"]["H3"]["decision"] == "unresolved", "Sparse H3 claim was decided.")
    _require(h3["value"] == 7 and h3["interval_95"] is None and h3["one_sided_95"] is None, "Wrong H3 summary.")
    condition = aggregate["conditions"][_PRIMARY_POLICY]
    _require(condition["success_rate"] == 0.0, "Unsupported seed counted toward success.")
    _require(condition["status_counts"]["numerical_failure"] == 1, "Numerical failure was not recorded.")
    subset = summarize_results(matrix, descriptors, {PRIMARY_SEED: seed}, {}, subset=True)
    _require(subset["analysis_scope"] == "subset", "Subset summary lost its scope.")
    _require(all(report["decision"] == "unresolved" for report in subset["hypotheses"].values()),
             "Subset issued a frozen-cohort decision.")


def run_verification(check_deadline: DeadlineCheck) -> dict:
    """Verify archive bindings, replay counts, mechanisms, and inference."""
    report = {"passed": False, "tests": []}
    fixtures = {}

    def data_cases():
        triangle = ((0, 1), (1, 2), (0, 2))
        for N, colors, edges, expected in (
            (0, 0, (), True), (3, 0, (), False), (4, 2, ((0, 1),), True),
            (4, 2, triangle, False), (4, 3, triangle, True), (1, 4, ((0, 0),), False),
        ):
            exhaustive = any(
                all(assignment[u] != assignment[v] for u, v in edges)
                for assignment in product(range(colors), repeat=N)
            )
            _require(is_k_colorable(N, colors, edges) == exhaustive == expected, "Feasibility mismatch.")
        indexed = {
            "id": "indexed", "stratum": "7v3c", "witness_vertex_index_base": 1,
            "colorable": True, "edges": [[1, 7]],
        }
        (source,) = tuple(iter_archive_records({"formal_math": [indexed]}))
        _require(source.vertices == tuple(range(1, 8)), "Explicit count-only indexing is wrong.")
        _require(canonicalize_graph(3, [(2, 0)])[1] == ((0, 2),), "Integer vertex specification failed.")
        _require(canonicalize_graph(3, [{"source": 2, "target": 0}])[1] == ((0, 2),), "Mapping edge failed.")
        for invalid_edge in ({"source": 0}, [0], [0, True]):
            _expect_value_error(lambda: canonicalize_graph(3, [invalid_edge]), "")
        empty = GraphRecord(("fixture", "empty"), 0, 0, (), True, True)
        _require(label_candidate(True, " ", empty).exact_valid, "Empty witness failed.")
        _require(not label_candidate(True, "0", empty).schema_ok, "Nonempty zero-node witness passed.")

        for graph_row in prepare_sequences(_fixture_cohort(), check_deadline):
            fixtures[graph_row[0][0].graph_key[1]] = graph_row[0]
        archive, reverse = fixtures["missing"]
        _require(archive.prefix_supported == (True, False, False, False, False), "Archive missing support.")
        _require(reverse.prefix_supported == (True, True, True, False, False), "Reverse missing support.")
        _require(archive.h3_group == "unknown" and reverse.h3_group == "ineligible", "Wrong frozen H3 groups.")
        malformed = fixtures["edgeless"][0].candidates[0]
        _require(malformed.present and malformed.schema_ok is False, "Wrong malformed witness status.")
        _verify_archive_fixture(check_deadline)

    def replay_cases():
        strategies = (
            (ExactAllEdgeFirstPass(), lambda M: M, False),
            (SchemaOnlyFirstPass(), lambda M: 0, False),
            (SharedAllButOneEdgeFirstPass(), lambda M: max(0, M - 1), False),
            (RefreshedAllButOneEdgeFirstPass(), lambda M: max(0, M - 1), True),
            (SharedFloorHalfEdgeFirstPass(), lambda M: M // 2, False),
            (RefreshedFloorHalfEdgeFirstPass(), lambda M: M // 2, True),
        )
        for orders in fixtures.values():
            check_deadline()
            for sequence in orders:
                length = sum(sequence.prefix_supported)
                for strategy, mask_size, refreshed in strategies:
                    m = mask_size(sequence.M)
                    score = strategy.score_prefixes(sequence)
                    reach, first, invalid, expected = _enumerate(sequence, m, refreshed)
                    _require(tuple(score.support) == sequence.prefix_supported, "Scoring changed support.")
                    for actual, reference in (
                        (score.reach_exact, reach), (score.first_acceptance_exact, first),
                        (score.invalid_exact, invalid),
                    ):
                        _require(tuple(Fraction(*pair) for pair in actual) == reference, "Exact count mismatch.")
                    np.testing.assert_array_equal(score.prefix_values[:length], expected)
                    _require(np.isnan(score.prefix_values[length:]).all(), "Unsupported rows contain values.")
                    np.testing.assert_allclose(expected[:, 1:4].sum(axis=1), 1, rtol=0, atol=1e-15)
                    _require(np.all(np.diff(expected[:, _INVALID]) >= 0), "Invalid release fell.")
                    _require(np.all(expected[:, _VALID] <= expected[:, _ORACLE]), "Release exceeds coverage.")
                    _require(np.all(expected[:, -1] <= m * np.arange(1, length + 1)), "Check-count bound failed.")
                    if isinstance(strategy, ExactAllEdgeFirstPass):
                        _require(not expected[:, _INVALID].any(), "All-edge invalid release is nonzero.")
                        np.testing.assert_array_equal(expected[:, _VALID], expected[:, _ORACLE])

                M = sequence.M
                if not M:
                    continue
                shared = SharedAllButOneEdgeFirstPass().score_prefixes(sequence)
                refreshed = RefreshedAllButOneEdgeFirstPass().score_prefixes(sequence)
                singleton_edges, count, covered = set(), 0, False
                for i, candidate in enumerate(sequence.candidates[:length]):
                    covered |= candidate.exact_valid is True
                    if not covered and candidate.schema_ok and candidate.conflicts.bit_count() == 1:
                        singleton_edges.add(candidate.conflicts)
                        count += 1
                    _require(Fraction(*shared.invalid_exact[i]) == Fraction(len(singleton_edges), M), "Shared identity failed.")
                    _require(Fraction(*refreshed.invalid_exact[i]) == 1 - Fraction(M - 1, M) ** count, "Refreshed identity failed.")

    def mechanism_cases():
        subsumed, distinct, repeated = (fixtures[name][0] for name in ("subsumed", "distinct", "repeated"))
        shared = SharedFloorHalfEdgeFirstPass().score_prefixes(subsumed)
        refreshed = RefreshedFloorHalfEdgeFirstPass().score_prefixes(subsumed)
        reach = refreshed.reach_exact
        h1 = RepeatConflictFirstPassMassExclusion().score_diagnostic(subsumed, refreshed, shared, 2)
        _require(h1["qualification_flags"] == (False, False, True, False), "Wrong H1 qualification.")
        _require(h1["contribution"] == Fraction(*refreshed.first_acceptance_exact[2]), "Wrong H1 removed mass.")
        _require(h1["refreshed_amplification"] - h1["diagnostic_amplification"] == h1["contribution"], "Wrong H1 contrast.")
        _require(refreshed.reach_exact == reach, "Diagnostic changed reach.")

        h4 = ThreeWaySharedPassTermExclusion()
        positive = h4.score_diagnostic(subsumed, shared, 2)
        zero = h4.score_diagnostic(repeated, SharedFloorHalfEdgeFirstPass().score_prefixes(repeated), 2)
        structural = h4.score_diagnostic(distinct, SharedAllButOneEdgeFirstPass().score_prefixes(distinct), 3)
        _require(positive["qualifies"] and positive["correction"] == Fraction(1, 6), "Wrong qualifying triple.")
        _require(structural["qualifies"] and structural["correction"] == 0, "Wrong structural zero.")
        _require(not zero["qualifies"] and zero["correction"] == 0, "Wrong nonqualifying correction.")
        records = np.empty((2, len(MODEL_IDS)), dtype=object)
        records.fill(zero)
        records[0, 0] = positive
        components = {term.name: term for term in h4_components(records, (0, 1), MODEL_IDS)}
        np.testing.assert_allclose(components["joint_pass_correction"].terms[0][1].mean(), 100 / 36)
        np.testing.assert_allclose(components["qualifying_sequence_rate"].terms[0][1].mean(), 100 / 6)

    def inference_cases():
        tie = _difference((3, 25), (1, 10))
        _require(_meets_gap(tie, 1) and _meets_gap((-tie[0], tie[1]), -1), "Exact H2 threshold tie failed.")
        _require(not _meets_gap((19, 1000), 1), "H2 accepted a value below the threshold.")
        indices = {STRATA[0]: (0, 1, 2), STRATA[1]: (3, 4)}
        weights = np.concatenate(list(bootstrap_weight_batches(indices, PRIMARY_SEED, 13, 4, check_deadline)))
        same = np.concatenate(list(bootstrap_weight_batches(indices, PRIMARY_SEED, 13, 13, check_deadline)))
        np.testing.assert_array_equal(weights, same)
        np.testing.assert_array_equal(weights[:, :3].sum(axis=1), np.full(13, 3))
        np.testing.assert_array_equal(weights[:, 3:].sum(axis=1), np.full(13, 2))

        rows = np.arange(2, dtype=np.intp)
        descriptor = Estimator("fixture_gap", _PP, (("new", 0, 1), ("persistent", 2, 3)), rows, {}, None)
        totals = np.asarray([[3., 1., 8., 2.], [0., 0., 4., 1.], [2., 1., 6., 2.]])
        estimates, defined = _reduce(totals, descriptor)
        np.testing.assert_array_equal(defined, [True, False, True])
        np.testing.assert_array_equal(estimates[defined], [-1., -1.])

        present = np.ones((1, len(MODEL_IDS), len(ORDERS), len(BUDGETS)), dtype=np.bool_)
        req = ((ARCHIVE_ORDER, (2,)),)
        rows = np.arange(1, dtype=np.intp)
        _require(_select_cell(rows, MODEL_IDS, present, req).unsupported_reason is None, "Complete cell lost support.")
        _require(_select_cell(rows[:0], MODEL_IDS, present, req).unsupported_reason == "empty_graph_cell", "Wrong empty-cell status.")
        present[0, 0, 0, 1] = False
        _require(_select_cell(rows, MODEL_IDS, present, req).unsupported_reason == "missing_required_prefix", "Missing prefix accepted.")
        for low, high, expected in ((0.1, 0.2, "rejected"), (0.25, 0.4, "supported"), (0.2, 0.25, "unresolved")):
            _require(decide_claim("ok", low, high, 0.25) == expected, "Wrong directional decision.")
        _require(decide_claim("undefined", 0.3, 0.4, 0.25) == "unresolved", "Undefined claim was decided.")
        for a, b, expected in (
            ("supported", "supported", "supported"),
            ("supported", "rejected", "rejected"),
            ("supported", "unresolved", "unresolved"),
        ):
            _require(_joint_h1(a, b) == expected, "Wrong joint H1 decision.")
        _verify_seed_reporting(check_deadline)

    for name, test in (
        ("archive_task_token_order_and_inventory", data_cases),
        ("exhaustive_replay_and_all_but_one_identity", replay_cases),
        ("mechanism_exclusions_and_full_graph_denominator", mechanism_cases),
        ("cell_support_seed_success_bootstrap_and_bounds", inference_cases),
    ):
        check_deadline()
        started = perf_counter()
        try:
            test()
        except TimeoutError:
            raise
        except (AssertionError, ArithmeticError, OSError, ValueError, RuntimeError) as error:
            report["tests"].append({
                "name": name, "passed": False, "seconds": perf_counter() - started, "error": str(error),
            })
            raise VerificationError(name, report) from error
        report["tests"].append({"name": name, "passed": True, "seconds": perf_counter() - started})
    report["passed"] = True
    return report