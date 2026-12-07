"""Run the graph-coloring replay and write its analysis report.

The default mode requires the frozen inventory. Use --subset --input PATH
for fixture or descriptive subset runs. Those runs default to
subset-results.json and publish no frozen-cohort headline or decisions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from fractions import Fraction
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import config
from data import InventoryError

HYPERPARAMETERS = {
    "budgets": config.BUDGETS,
    "orders": config.ORDERS,
    "hypothesis_budgets": config.HYPOTHESIS_BUDGETS,
    "thresholds": config.THRESHOLDS,
    "bootstrap_seeds": config.SEEDS,
    "primary_seed": config.PRIMARY_SEED,
    "primary_seed_replicates": config.PRIMARY_SEED_REPLICATES,
    "auxiliary_seed_replicates": config.AUXILIARY_SEED_REPLICATES,
    "bootstrap_batch_size": config.BOOTSTRAP_BATCH_SIZE,
    "bootstrap_percentiles": config.BOOTSTRAP_PERCENTILES,
    "checked_edge_counts": {
        "exact_all_edges": "M", "schema_only": "0",
        "all_but_one": "max(M - 1, 0)", "floor_half": "M // 2",
    },
    "wall_time_limit_seconds": config.WALL_TIME_LIMIT_SECONDS,
    "work_stop_fraction": config.WORK_STOP_FRACTION,
    "scoring_batch_graphs": 32,
    "pilot_graphs": 32,
    "numerical_threads": 1,
}
_CITATIONS = {
    "verification_status": "Supplied bibliographic leads pending independent verification.",
    "references": [
        {"arxiv": "2502.07087", "role": "Heyman and Zylberberg archive and source parsing"},
        {"arxiv": "2402.08115", "role": "Stechly et al. and sound graph-coloring verification"},
        {"arxiv": "2411.17501", "role": "False-positive risk under first-passing resampling"},
        {"arxiv": "2610.23255", "section": "3", "role": "Iyengar and dependence under imperfect verification"},
    ],
}
_REPEAT, _TRIPLE = config.DIAGNOSTIC_IDS
_STAGES = (
    "initialization", "verification", "archive_ingestion", "sequence_preparation",
    "pilot", "release_scoring", "diagnostic_scoring", "estimand_construction",
    "bootstrap", "aggregation", "summary_reporting", "output_preparation",
)


def check_deadline(deadline: float, stage: str, serialization_reserve: float) -> None:
    remaining = deadline - monotonic()
    if remaining <= serialization_reserve:
        raise TimeoutError(
            f"{stage} reached the work cutoff with {max(remaining, 0):.2f}s remaining "
            f"and a {serialization_reserve:.2f}s output reserve."
        )


@contextmanager
def _stage(state, name):
    state["active_stage"] = name
    started = monotonic()
    try:
        yield
    finally:
        state["stage_timings_seconds"][name] = monotonic() - started


@contextmanager
def _working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _json_default(value):
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    from numpy import generic

    if isinstance(value, generic):
        return value.item()
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")


def _encoder():
    return json.JSONEncoder(default=_json_default, allow_nan=False, separators=(",", ":"))


def _score_records(sequences, policy_scores):
    for policy, scored_graphs in policy_scores.items():
        for g, scored_models in enumerate(scored_graphs):
            for model_sequences, scores in zip(sequences[g], scored_models, strict=True):
                for sequence, score in zip(model_sequences, scores, strict=True):
                    location = {
                        "graph_key": sequence.graph_key, "model": sequence.model,
                        "order": sequence.order, "policy": policy,
                    }
                    for i, budget in enumerate(config.BUDGETS):
                        supported = bool(score.support[i])
                        values = score.prefix_values[i].tolist() if supported else [None] * len(config.SCORE_FIELDS)
                        yield {
                            **location, "K": budget, "supported": supported,
                            "reason": None if supported else "missing_required_prefix",
                            **dict(zip(config.SCORE_FIELDS, values, strict=True)),
                        }


def _mechanism_records(diagnostics):
    budgets = {_REPEAT: config.HYPOTHESIS_BUDGETS["H1"], _TRIPLE: config.HYPOTHESIS_BUDGETS["H4"]}
    for (diagnostic, coverage, graph_key, model, order), record in diagnostics.items():
        yield {
            "diagnostic": diagnostic, "coverage": coverage, "graph_key": graph_key,
            "model": model, "order": order, "required_budgets": budgets[diagnostic], **record,
        }


def _group_records(sequences):
    for graph in sequences:
        for model_sequences in graph:
            for sequence in model_sequences:
                yield {
                    "graph_key": sequence.graph_key, "model": sequence.model,
                    "order": sequence.order, "h3_group": sequence.h3_group,
                }


def write_results(path: str | Path, state: dict) -> None:
    """Stream strict JSON and publish it atomically."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    encode = _encoder().encode
    started = monotonic()
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", buffering=1024 * 1024,
            dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            subset = state["analysis_scope"] == "subset"
            aggregates = state["aggregates"]
            metadata = {
                key: state[key] for key in (
                    "status", "analysis_scope", "frozen_cohort_inference_eligible", "failure",
                    "metrics", "protocol", "provenance", "inventory", "verification", "time_estimate",
                    "condition_runs", "seed_attempts", "harness",
                )
            }
            value = None if aggregates is None else aggregates["primary_delta"]["value"]
            metadata.update(
                hyperparameters=HYPERPARAMETERS, citations=_CITATIONS,
                aggregates=None if subset else aggregates,
                primary_delta=None if subset else value,
            )
            if subset:
                metadata.update(subset_aggregates=aggregates, subset_primary_delta=value)
            stream.write("{\n")
            for key, entry in metadata.items():
                stream.write(encode(key) + ":" + encode(entry) + ",\n")

            seed_key = "subset_seed_reports" if subset else "seed_reports"
            stream.write(encode(seed_key) + ":{")
            for i, (seed, report) in enumerate(state["seed_reports"].items()):
                if i:
                    stream.write(",\n")
                stream.write(encode(str(seed)) + ":" + encode(report))
            stream.write("},\n")

            sequences = state["sequences"]
            for key, records in (
                ("per_graph_scores", _score_records(sequences, state["policy_scores"])),
                ("mechanism_diagnostics", _mechanism_records(state["diagnostics"])),
                ("h3_groups", _group_records(sequences)),
            ):
                stream.write(encode(key) + ":[\n")
                for i, record in enumerate(records):
                    if i:
                        stream.write(",\n")
                    stream.write(encode(record))
                stream.write("\n],\n")

            timings = {**state["stage_timings_seconds"], "output_preparation": monotonic() - started}
            completion = {
                "stages_not_started": [stage for stage in _STAGES if stage not in timings],
                "conditions_not_completed": [
                    name for name, progress in state["condition_runs"].items() if progress["status"] != "complete"
                ],
                "seeds_not_completed": [
                    seed for seed, attempt in state["seed_attempts"].items() if attempt["status"] != "complete"
                ],
                "aggregate_estimates_available": aggregates is not None,
            }
            stream.write('"completion":' + encode(completion) + ",\n")
            stream.write('"stage_timings_seconds":' + encode(timings) + ",\n")
            stream.write('"elapsed_before_output_commit_seconds":')
            stream.write(encode(monotonic() - state["started"]) + "\n}\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _append_policy_scores(strategy, sequences, results, stop, guard):
    import numpy as np

    for g in range(len(results), stop):
        if g % HYPERPARAMETERS["scoring_batch_graphs"] == 0:
            guard()
        model_results = []
        for model_sequences in sequences[g]:
            order_results = []
            for sequence in model_sequences:
                score = strategy.score_prefixes(sequence)
                if not np.isfinite(score.prefix_values[score.support]).all():
                    raise FloatingPointError(
                        f"Nonfinite supported score for {sequence.graph_key!r}, {sequence.model}, {sequence.order}."
                    )
                order_results.append(score)
            model_results.append(tuple(order_results))
        results.append(tuple(model_results))


def _score_diagnostic_condition(name, strategy, state, coverage_policies, guard):
    scores = state["policy_scores"]
    progress = state["condition_runs"][name]
    for g, graph in enumerate(state["sequences"]):
        if g % HYPERPARAMETERS["scoring_batch_graphs"] == 0:
            guard()
        for a, model_sequences in enumerate(graph):
            for o, sequence in enumerate(model_sequences):
                for coverage, (shared, refreshed) in coverage_policies.items():
                    shared_score = scores[shared][g][a][o]
                    m = shared_score.checked_edges
                    if name == _REPEAT:
                        record = strategy.score_diagnostic(sequence, scores[refreshed][g][a][o], shared_score, m)
                    elif name == _TRIPLE:
                        record = strategy.score_diagnostic(sequence, shared_score, m)
                    else:
                        raise ValueError(f"Unknown diagnostic {name!r}.")
                    key = (name, coverage, sequence.graph_key, sequence.model, sequence.order)
                    state["diagnostics"][key] = record
                    progress["scored_records"] += 1
        progress["scored_graphs"] = g + 1


def _report_metric(harness, metrics, name, value):
    if value is None:
        return
    value = float(value)
    if not isfinite(value) or (harness is not None and not harness.check_value(value, name)):
        raise FloatingPointError(f"Metric validation failed for {name}.")
    if harness is not None:
        harness.report_metric(name, value)
    metrics[name] = value


def _display(value, status="unsupported"):
    return f"{value:.12g}" if value is not None else status


def _report_seed(harness, state, report):
    subset = state["analysis_scope"] == "subset"
    prefix = "subset." if subset else ""
    label = "scope=subset " if subset else ""
    seed = report["seed"]
    for condition, (name, estimand) in config.CONDITION_HEADLINES.items():
        result = report["estimands"][estimand]
        value = result["mean"]
        _report_metric(harness, state["metrics"], f"{prefix}{condition}.seed_{seed}.{name}", value)
        status = report["conditions"][condition]["status"]
        print(f"{label}condition={condition} seed={seed} {name}: {_display(value, result['status'])}", flush=True)
        print(f"{label}condition={condition} seed={seed} status: {status}", flush=True)
    primary = report["estimands"][config.PRIMARY_METRIC_NAME]
    _report_metric(harness, state["metrics"], f"{prefix}{config.PRIMARY_METRIC_NAME}.seed_{seed}", primary["mean"])


def _report_summary(harness, state):
    subset = state["analysis_scope"] == "subset"
    if not subset and not state["frozen_cohort_inference_eligible"]:
        print(f"{config.PRIMARY_METRIC_NAME}: unsupported", flush=True)
        return

    from evaluation import summarize_conditions

    aggregates = state["aggregates"] or {}
    conditions = aggregates.get("conditions")
    if conditions is None:
        conditions = summarize_conditions(state["seed_reports"], state["seed_attempts"])
    prefix = "subset." if subset else ""
    label = "scope=subset " if subset else ""
    metrics = state["metrics"]
    primary = aggregates.get("primary_delta", {})
    value = primary.get("value")
    _report_metric(harness, metrics, f"{prefix}{config.PRIMARY_METRIC_NAME}", value)
    stdout_name = "subset_primary_delta" if subset else config.PRIMARY_METRIC_NAME
    print(f"{stdout_name}: {_display(value, primary.get('status', 'unsupported'))}", flush=True)
    print("SUMMARY_CELL " + _encoder().encode({
        "analysis_scope": state["analysis_scope"], "stratum": "all",
        "model": config.PRIMARY_METRIC["model"], "order": config.PRIMARY_METRIC["order"],
        "K": config.BUDGETS[-1],
    }), flush=True)
    for condition, (name, estimand) in config.CONDITION_HEADLINES.items():
        result = aggregates.get("estimands", {}).get(estimand, {})
        across = result.get("across_seed_bootstrap_summaries", {}).get("mean", {})
        point, mean, std = result.get("value"), across.get("mean"), across.get("std")
        success_rate = conditions[condition]["success_rate"]
        for metric, number in ((name, point), (f"{name}_mean", mean), (f"{name}_std", std), ("success_rate", success_rate)):
            _report_metric(harness, metrics, f"{prefix}{condition}.{metric}", number)
        print(f"{label}condition={condition} {name}: {_display(point, result.get('status', 'unsupported'))}", flush=True)
        print(f"{label}condition={condition} {name}_mean: {_display(mean)} {name}_std: {_display(std, 'undefined')}", flush=True)
        print(f"{label}condition={condition} success_rate: {success_rate:.12g}", flush=True)


def _run_pilot(state, registry, guard):
    first = config.RELEASE_POLICY_IDS[0]
    strategy = registry[first]()
    sequences = state["sequences"]
    scores = state["policy_scores"].setdefault(first, [])
    sample = min(len(sequences), HYPERPARAMETERS["pilot_graphs"])
    started = monotonic()
    _append_policy_scores(strategy, sequences, scores, sample, guard)
    scoring_seconds = monotonic() - started

    started = monotonic()
    encode = _encoder().encode
    for record in _score_records(sequences, {first: scores}):
        encode(record)
    encoding_seconds = monotonic() - started
    multiplier = len(sequences) / sample if sample else 0.0
    scoring_estimate = scoring_seconds * multiplier * len(registry)
    encoding_estimate = encoding_seconds * multiplier * len(config.RELEASE_POLICY_IDS)
    analysis_allowance = config.RUNTIME_PLANNING_SECONDS["condition_seed_work"]
    setup_seconds = monotonic() - state["started"] - scoring_seconds - encoding_seconds
    estimate = setup_seconds + scoring_estimate + encoding_estimate + analysis_allowance
    state["time_estimate"] = {
        "pilot_condition": first, "pilot_graphs": sample, "pilot_scoring_seconds": scoring_seconds,
        "pilot_prefix_encoding_seconds": encoding_seconds, "estimated_scoring_seconds": scoring_estimate,
        "estimated_prefix_encoding_seconds": encoding_estimate,
        "planned_analysis_allowance_seconds": analysis_allowance, "estimated_total_seconds": estimate,
    }
    print(f"TIME_ESTIMATE: {estimate:.2f}s", flush=True)
    return strategy, scoring_seconds, encoding_estimate


def _new_state(started, input_path, binding_path, subset):
    scope = "subset" if subset else "frozen_cohort"
    return {
        "started": started, "status": "running", "active_stage": "initialization",
        "active_condition": None, "active_seed": None, "failure": None,
        "analysis_scope": scope, "frozen_cohort_inference_eligible": False,
        "protocol": {
            "study": "Graph-coloring replay under shared and refreshed edge omissions",
            "analysis_scope": scope, "archive_revision": config.ARCHIVE_REVISION,
            "input_path_requested": str(input_path),
            "archive_binding_requested": None if binding_path is None else str(binding_path),
            "primary_metric": {
                "name": config.PRIMARY_METRIC_NAME, "budgets": config.PRIMARY_BUDGETS,
                **config.PRIMARY_METRIC,
            },
            "strata": config.STRATA, "stratum_dimensions": config.STRATUM_DIMENSIONS,
            "model_ids": config.MODEL_IDS, "repeat_names": config.REPEAT_NAMES,
            "condition_registry": config.CONDITION_REGISTRY, "score_fields": config.SCORE_FIELDS,
            "condition_required_estimands": config.CONDITION_REQUIRED_ESTIMANDS,
            "runtime_planning_seconds": config.RUNTIME_PLANNING_SECONDS,
            "resampling_unit": "whole_graph", "resampling_scheme": "paired_stratified_bootstrap",
            "bootstrap_bounds_require_all_primary_draws": True,
            "execution_device": "cpu", "loss": None, "optimizer": None,
        },
        "provenance": None, "inventory": None, "verification": None, "time_estimate": None,
        "condition_runs": {
            name: {"status": "pending", "scored_graphs": 0, "scored_records": 0}
            for name in config.CONDITION_REGISTRY
        },
        "seed_attempts": {seed: {"status": "pending"} for seed in config.SEEDS},
        "stage_timings_seconds": {}, "sequences": (), "policy_scores": {}, "diagnostics": {},
        "seed_reports": {}, "aggregates": None, "metrics": {}, "harness": {"status": "pending"},
    }


def _record_failure(state, error):
    statuses = (
        (InventoryError, "invalid_inventory", 2), (TimeoutError, "timed_out", 124),
        (KeyboardInterrupt, "interrupted", 130), (ArithmeticError, "numerical_failure", 1),
        (Exception, "failed", 1),
    )
    status, code = next((name, code) for kind, name, code in statuses if isinstance(error, kind))
    condition, seed = state["active_condition"], state["active_seed"]
    stage = state["active_stage"]
    failure = {
        "status": status, "stage": stage, "condition": condition, "seed": seed,
        "type": type(error).__name__, "message": str(error) or status,
    }
    state["status"] = "invalid_inventory" if isinstance(error, InventoryError) else "partial"
    if state["failure"] is None:
        state["failure"] = failure
    else:
        state["failure"].setdefault("additional_failures", []).append(failure)

    progress = None if condition is None else state["condition_runs"][condition]
    if progress is not None and progress["status"] == "running":
        scores = state["policy_scores"].get(condition)
        if scores is not None:
            _update_policy_progress(progress, scores)
        progress["status"] = status
    if seed is not None and state["seed_attempts"][seed]["status"] == "running":
        state["seed_attempts"][seed]["status"] = status
    if status == "numerical_failure":
        print("FAIL: numerical invariant violation", flush=True)
    print(f"FAIL: {stage}: {failure['message']}", file=sys.stderr, flush=True)
    return code


def _update_policy_progress(progress, scores):
    progress["scored_graphs"] = len(scores)
    progress["scored_records"] = len(scores) * len(config.MODEL_IDS) * len(config.ORDERS) * len(config.BUDGETS)


def main(argv=None) -> int:
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(config.INPUT_PATH))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--subset", action="store_true", help="Run descriptive analysis on an intentional subset or fixture.")
    parser.add_argument("--archive-binding", type=Path, help="SHA-256-bound JSON source field declarations.")
    options = parser.parse_args(argv)
    input_path = options.input.expanduser().resolve()
    default_output = config.SUBSET_OUTPUT_PATH if options.subset else config.OUTPUT_PATH
    output_path = (options.output or Path(default_output)).expanduser().absolute()
    binding_path = None if options.archive_binding is None else options.archive_binding.expanduser().resolve()
    for protected_path in (input_path, binding_path):
        if protected_path is None:
            continue
        if protected_path == output_path.resolve() or (
            protected_path.exists() and output_path.exists() and protected_path.samefile(output_path)
        ):
            print("FAIL: Output must differ from the input and archive binding.", file=sys.stderr, flush=True)
            return 2

    for variable in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = str(HYPERPARAMETERS["numerical_threads"])

    budget = config.WALL_TIME_LIMIT_SECONDS
    deadline = started + budget
    serialization_reserve = budget * (1 - config.WORK_STOP_FRACTION)
    state = _new_state(started, input_path, binding_path, options.subset)
    print(f"ANALYSIS_SCOPE: {state['analysis_scope']}", flush=True)
    print("METRIC_DEF " + _encoder().encode(state["protocol"]["primary_metric"]), flush=True)
    print("REGISTERED_CONDITIONS " + _encoder().encode(list(config.CONDITION_REGISTRY)), flush=True)

    harness = scratch = matrix = descriptors = counts = summarize = None
    exit_code = 0

    def guard():
        check_deadline(deadline, state["active_stage"], serialization_reserve)
        if harness is not None and harness.should_stop():
            raise TimeoutError(f"Experiment harness reached its work cutoff during {state['active_stage']}.")

    def aggregate():
        return summarize(
            matrix, descriptors, state["seed_reports"], counts,
            seed_attempts=state["seed_attempts"], subset=options.subset,
        )

    try:
        with _stage(state, "initialization"):
            import evaluation
            import model
            from data import load_archive, prepare_sequences, require_frozen_inventory

            summarize = evaluation.summarize_results
            config.validate_protocol()
            registry = {name: getattr(model, cls) for name, cls in config.CONDITION_REGISTRY.items()}
            coverage_policies = evaluation.COVERAGE_POLICIES
            state["protocol"]["coverage_policies"] = coverage_policies
            guard()

        with _stage(state, "verification"):
            guard()
            try:
                state["verification"] = evaluation.run_verification(guard)
            except evaluation.VerificationError as error:
                state["verification"] = error.report
                raise
            print("VERIFICATION: passed", flush=True)

        with _stage(state, "archive_ingestion"):
            guard()
            cohort, state["inventory"], state["provenance"] = load_archive(input_path, guard, binding_path=binding_path)
            inventory, provenance = state["inventory"], state["provenance"]
            print(
                f"ARCHIVE observed={inventory['observed_graph_count']} retained={inventory['retained_graph_count']} "
                f"sha256={provenance['input_sha256']}", flush=True,
            )
            if options.subset:
                state["harness"]["status"] = "subset_standalone"
            else:
                require_frozen_inventory(inventory)
                state["frozen_cohort_inference_eligible"] = True

        if not options.subset:
            with _stage(state, "harness_initialization"):
                try:
                    from experiment_harness import ExperimentHarness
                except ModuleNotFoundError as error:
                    if error.name != "experiment_harness":
                        raise
                    state["harness"]["status"] = "standalone"
                else:
                    scratch = TemporaryDirectory(prefix="graph-coloring-harness-")
                    with _working_directory(Path(scratch.name)):
                        harness = ExperimentHarness(time_budget=max(0.0, deadline - monotonic()))
                    state["harness"]["status"] = "initialized"
                guard()

        with _stage(state, "sequence_preparation"):
            guard()
            sequences = prepare_sequences(cohort, guard)
            state["sequences"] = sequences
            graph_count = len(sequences)
            for name, progress in state["condition_runs"].items():
                per_sequence = len(config.BUDGETS) if name in config.RELEASE_POLICY_IDS else len(coverage_policies)
                progress["target_graphs"] = graph_count
                progress["target_records"] = graph_count * len(config.MODEL_IDS) * len(config.ORDERS) * per_sequence

        first_policy = config.RELEASE_POLICY_IDS[0]
        with _stage(state, "pilot"):
            state["active_condition"] = first_policy
            state["condition_runs"][first_policy]["status"] = "running"
            guard()
            pilot_strategy, pilot_seconds, estimated_encoding = _run_pilot(state, registry, guard)
            serialization_reserve = max(serialization_reserve, estimated_encoding)
            guard()

        with _stage(state, "release_scoring"):
            for condition in config.RELEASE_POLICY_IDS:
                state["active_condition"] = condition
                progress = state["condition_runs"][condition]
                progress["status"] = "running"
                guard()
                started_scoring = monotonic()
                strategy = pilot_strategy if condition == first_policy else registry[condition]()
                scores = state["policy_scores"].setdefault(condition, [])
                try:
                    _append_policy_scores(strategy, sequences, scores, graph_count, guard)
                finally:
                    _update_policy_progress(progress, scores)
                    progress["seconds"] = monotonic() - started_scoring
                    if condition == first_policy:
                        progress["seconds"] += pilot_seconds
                progress["status"] = "complete"

        with _stage(state, "diagnostic_scoring"):
            for condition in config.DIAGNOSTIC_IDS:
                state["active_condition"] = condition
                progress = state["condition_runs"][condition]
                progress["status"] = "running"
                guard()
                started_scoring = monotonic()
                try:
                    _score_diagnostic_condition(condition, registry[condition](), state, coverage_policies, guard)
                finally:
                    progress["seconds"] = monotonic() - started_scoring
                progress["status"] = "complete"
        state["active_condition"] = None
        for condition, progress in state["condition_runs"].items():
            label = "scope=subset " if options.subset else ""
            print(f"{label}condition={condition} scored_graphs: {progress['scored_graphs']}", flush=True)

        with _stage(state, "estimand_construction"):
            guard()
            matrix, descriptors, counts = evaluation.build_estimands(
                state["policy_scores"], state["diagnostics"], sequences, guard,
            )
            print(f"ESTIMANDS: {len(descriptors)}", flush=True)

        with _stage(state, "bootstrap"):
            for seed in config.SEEDS:
                state["active_seed"] = seed
                attempt = state["seed_attempts"][seed]
                attempt["status"] = "running"
                seed_started = monotonic()
                try:
                    guard()
                    report = evaluation.analyze_seed(matrix, descriptors, counts["stratum_indices"], seed, guard)
                    _report_seed(harness, state, report)
                    state["seed_reports"][seed] = report
                    attempt["status"] = "complete"
                finally:
                    attempt["seconds"] = monotonic() - seed_started
        state["active_seed"] = None

        with _stage(state, "aggregation"):
            guard()
            state["aggregates"] = aggregate()
        state["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        exit_code = _record_failure(state, error)

    output_estimate = (state["time_estimate"] or {}).get("estimated_prefix_encoding_seconds", 0.0)
    can_aggregate = matrix is not None and summarize is not None and state["aggregates"] is None
    if exit_code and can_aggregate and deadline - monotonic() > max(output_estimate, serialization_reserve / 2):
        state["active_seed"] = None
        try:
            with _stage(state, "partial_aggregation"):
                state["aggregates"] = aggregate()
        except (Exception, KeyboardInterrupt) as error:
            _record_failure(state, error)

    try:
        with _stage(state, "summary_reporting"):
            _report_summary(harness, state)
    except (Exception, KeyboardInterrupt) as error:
        code = _record_failure(state, error)
        exit_code = exit_code or code

    try:
        if harness is not None and scratch is not None:
            with _stage(state, "harness_finalization"):
                with _working_directory(Path(scratch.name)):
                    harness.finalize()
                state["harness"]["status"] = "finalized"
    except (Exception, KeyboardInterrupt) as error:
        state["harness"] = {"status": "failed", "message": str(error)}
        code = _record_failure(state, error)
        exit_code = exit_code or code
    finally:
        if scratch is not None:
            try:
                scratch.cleanup()
            except OSError as error:
                state["harness"]["cleanup_error"] = str(error)

    try:
        write_results(output_path, state)
    except (OSError, ValueError, TypeError) as error:
        print(f"FAIL: could not write {output_path}: {error}", file=sys.stderr, flush=True)
        return exit_code or 1
    print(f"RESULTS: {output_path}", flush=True)
    print(f"ELAPSED: {monotonic() - started:.2f}s", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())