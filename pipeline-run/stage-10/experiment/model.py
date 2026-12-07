"""Exact first-pass replay strategies and mechanism diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from config import BUDGETS, HYPOTHESIS_BUDGETS, SCORE_FIELDS, THRESHOLDS

if TYPE_CHECKING:
    from data import CandidateRecord, OrderedSequence

ProbabilityPair = tuple[int, int]
_VALID = SCORE_FIELDS.index("valid_release")
_INVALID = SCORE_FIELDS.index("invalid_release")
_ABSTENTION = SCORE_FIELDS.index("abstention")
_CHECKS = SCORE_FIELDS.index("expected_edge_checks")
_H1_FRACTION = Fraction(THRESHOLDS["H1_attribution_fraction"])


@dataclass(frozen=True, slots=True)
class PolicyScore:
    """Read-only [K, E] values and exact pairs for supported leading positions."""

    prefix_values: NDArray[np.float64]
    support: NDArray[np.bool_]
    invalid_exact: tuple[ProbabilityPair, ...]
    first_acceptance_exact: tuple[ProbabilityPair, ...]
    reach_exact: tuple[ProbabilityPair, ...]
    checked_edges: int


@lru_cache(maxsize=None, typed=True)
def mask_counts(M: int, m: int) -> tuple[int, tuple[int, ...]]:
    """Return the total mask count and the disjoint count at each union size."""
    if type(M) is not int or type(m) is not int or not 0 <= m <= M:
        raise ValueError("Mask sizes must be integers satisfying 0 <= m <= M.")
    disjoint = tuple(comb(M - u, m) if M - u >= m else 0 for u in range(M + 1))
    return comb(M, m), disjoint


def _supported_candidates(sequence: OrderedSequence) -> tuple[CandidateRecord, ...]:
    candidates, support = sequence.candidates, sequence.prefix_supported
    if len(candidates) != len(BUDGETS) or len(support) != len(BUDGETS):
        raise ValueError("Candidate and support axes must match the configured budgets.")
    length, supported = 0, True
    for candidate, prefix_supported in zip(candidates, support, strict=True):
        supported = supported and candidate.present
        if prefix_supported != supported:
            raise ValueError("Prefix support must equal cumulative slot presence.")
        length += int(supported)
    return candidates[:length]


def _conflict_bits(M: int, candidate: CandidateRecord) -> int:
    bits = candidate.conflicts
    if type(bits) is not int or bits < 0 or bits.bit_length() > M:
        raise ValueError("A schema-valid candidate requires an in-range edge bitset.")
    if candidate.exact_valid is not (bits == 0):
        raise ValueError("The exact witness label disagrees with the cached conflicts.")
    return bits


def assemble_prefix_scores(
    sequence: OrderedSequence,
    m: int,
    reach_pairs: Sequence[ProbabilityPair],
    acceptance_pairs: Sequence[ProbabilityPair],
) -> PolicyScore:
    """Accumulate unreduced integer counts and convert supported rows to float64."""
    if type(m) is not int or not 0 <= m <= sequence.M:
        raise ValueError("Checked-edge count must be within the graph's edge count.")
    candidates = _supported_candidates(sequence)
    if len(candidates) != len(reach_pairs) or len(candidates) != len(acceptance_pairs):
        raise ValueError("One reach and acceptance pair is required per supported slot.")
    if len(sequence.oracle_coverage) != len(BUDGETS):
        raise ValueError("Oracle coverage must align with the budget axis.")
    if any(value is not None for value in sequence.oracle_coverage[len(candidates):]):
        raise ValueError("Unsupported prefixes must have unknown oracle coverage.")

    values = np.full((len(BUDGETS), len(SCORE_FIELDS)), np.nan, dtype=np.float64)
    support = np.asarray(sequence.prefix_supported, dtype=np.bool_)
    invalid_exact = []
    denominator = 1
    valid = invalid = checks = 0
    covered = False
    for i, (candidate, (reached, reach_den), (accepted, current_den)) in enumerate(
        zip(candidates, reach_pairs, acceptance_pairs, strict=True)
    ):
        if (
            reach_den <= 0 or current_den <= 0
            or not 0 <= reached <= reach_den or not 0 <= accepted <= current_den
            or current_den % denominator or current_den % reach_den
        ):
            raise ArithmeticError(f"Invalid exact probability pairs at K={i + 1}.")
        scale = current_den // denominator
        valid, invalid, checks = valid * scale, invalid * scale, checks * scale
        reach_count = reached * (current_den // reach_den)
        if reach_count != current_den - valid - invalid or accepted > reach_count:
            raise ArithmeticError(f"First-pass mass disagrees with prefix reach at K={i + 1}.")

        if candidate.schema_ok:
            bits = _conflict_bits(sequence.M, candidate)
            checks += m * reach_count
            if bits == 0:
                valid += accepted
                covered = True
            else:
                invalid += accepted
        elif accepted:
            raise ArithmeticError(f"A schema failure has positive acceptance at K={i + 1}.")

        abstention = current_den - valid - invalid
        if (
            sequence.oracle_coverage[i] != covered
            or not 0 <= valid <= current_den * int(covered)
            or not 0 <= abstention == reach_count - accepted
            or not 0 <= checks <= m * (i + 1) * current_den
        ):
            raise ArithmeticError(
                f"Prefix invariant failed for {sequence.graph_key!r}, "
                f"{sequence.model}, {sequence.order}, K={i + 1}."
            )
        values[i] = (
            float(covered), valid / current_den, invalid / current_den,
            abstention / current_den, checks / current_den,
        )
        invalid_exact.append((invalid, current_den))
        denominator = current_den

    values.setflags(write=False)
    support.setflags(write=False)
    return PolicyScore(
        values, support, tuple(invalid_exact), tuple(acceptance_pairs), tuple(reach_pairs), m
    )


def shared_joint_count(
    sequence: OrderedSequence, slots_bitmask: int, count_by_union_size: Sequence[int]
) -> int:
    """Count shared masks that pass every selected candidate."""
    if type(slots_bitmask) is not int or not 0 <= slots_bitmask < (1 << len(sequence.candidates)):
        raise ValueError("Slot bitmask is outside the candidate sequence.")
    selected = slots_bitmask
    while selected:
        lowest = selected & -selected
        candidate = sequence.candidates[lowest.bit_length() - 1]
        if not candidate.present or not candidate.schema_ok:
            raise ValueError("A joint-pass subset requires present, schema-valid candidates.")
        selected ^= lowest
    size = sequence.subset_union_sizes[slots_bitmask]
    if not 0 <= size < len(count_by_union_size):
        raise ValueError("Cached union size is outside the mask count table.")
    return count_by_union_size[size]


def _all_but_one_marginal(M, candidate) -> ProbabilityPair:
    if not candidate.present or not candidate.schema_ok:
        return 0, 1
    bits = _conflict_bits(M, candidate)
    if not bits:
        return 1, 1
    return (1, M) if bits.bit_count() == 1 else (0, 1)


class SharedAllButOneEdgeFirstPass:
    """Assign each omission edge to its earliest passing candidate."""

    def marginal_pass_probability(self, sequence, candidate) -> ProbabilityPair:
        return _all_but_one_marginal(sequence.M, candidate)

    def score_prefixes(self, sequence) -> PolicyScore:
        M = sequence.M
        m = max(M - 1, 0)
        total = max(M, 1)
        claimed_edges = 0
        accepted_count = 0
        reach, acceptance = [], []
        for candidate in _supported_candidates(sequence):
            reached = total - accepted_count
            accepted = 0
            if reached and candidate.schema_ok:
                bits = _conflict_bits(M, candidate)
                if bits == 0:
                    accepted = reached
                elif bits.bit_count() == 1 and not (bits & claimed_edges):
                    accepted = 1
                    claimed_edges |= bits
            accepted_count += accepted
            if not 0 <= accepted_count <= total:
                raise ArithmeticError("Shared omission ownership exceeded the mask count.")
            reach.append((reached, total))
            acceptance.append((accepted, total))
        return assemble_prefix_scores(sequence, m, reach, acceptance)


class RefreshedAllButOneEdgeFirstPass:
    """Extend the independent omission space on reached singleton attempts."""

    def marginal_pass_probability(self, sequence, candidate) -> ProbabilityPair:
        return _all_but_one_marginal(sequence.M, candidate)

    def score_prefixes(self, sequence) -> PolicyScore:
        m = max(sequence.M - 1, 0)
        survival_num = 1
        survival_den = 1
        reach, acceptance = [], []
        for candidate in _supported_candidates(sequence):
            before_num, before_den = survival_num, survival_den
            reach.append((before_num, before_den))
            accepted = 0
            if before_num:
                pass_num, pass_den = self.marginal_pass_probability(sequence, candidate)
                if pass_num:
                    survival_den *= pass_den
                    accepted = before_num * pass_num
                    survival_num = before_num * (pass_den - pass_num)
            acceptance.append((accepted, survival_den))
            if (accepted + survival_num) * before_den != before_num * survival_den:
                raise ArithmeticError("Refreshed singleton acceptance and survival disagree.")
            if not 0 <= survival_num <= survival_den:
                raise ArithmeticError("Refreshed singleton survival is outside its mask space.")
        return assemble_prefix_scores(sequence, m, reach, acceptance)


class SharedFloorHalfEdgeFirstPass:
    """Recover first-acceptance counts by a signed subset transform."""

    def marginal_pass_probability(self, sequence, candidate) -> ProbabilityPair:
        if not candidate.present or not candidate.schema_ok:
            return 0, 1
        total, disjoint = mask_counts(sequence.M, sequence.M // 2)
        return disjoint[_conflict_bits(sequence.M, candidate).bit_count()], total

    def score_prefixes(self, sequence) -> PolicyScore:
        candidates = _supported_candidates(sequence)
        m = sequence.M // 2
        total, disjoint = mask_counts(sequence.M, m)
        eligible = 0
        for i, candidate in enumerate(candidates):
            if candidate.schema_ok and disjoint[_conflict_bits(sequence.M, candidate).bit_count()]:
                eligible |= 1 << i

        first_pass = [0] * len(candidates)
        subset = eligible
        while subset:
            latest = subset.bit_length() - 1
            joint = disjoint[sequence.subset_union_sizes[subset]]
            first_pass[latest] += joint if subset.bit_count() % 2 else -joint
            subset = (subset - 1) & eligible

        reached = total
        reach, acceptance = [], []
        for candidate, accepted in zip(candidates, first_pass, strict=True):
            if not 0 <= accepted <= reached or (accepted and not candidate.schema_ok):
                raise ArithmeticError("Shared inclusion-exclusion produced invalid first-pass mass.")
            reach.append((reached, total))
            acceptance.append((accepted, total))
            reached -= accepted
        return assemble_prefix_scores(sequence, m, reach, acceptance)


class RefreshedFloorHalfEdgeFirstPass:
    """Factorize independent fixed-cardinality mask outcomes across positions."""

    def marginal_pass_probability(self, sequence, candidate) -> ProbabilityPair:
        total, disjoint = mask_counts(sequence.M, sequence.M // 2)
        if not candidate.present or not candidate.schema_ok:
            return 0, total
        return disjoint[_conflict_bits(sequence.M, candidate).bit_count()], total

    def score_prefixes(self, sequence) -> PolicyScore:
        candidates = _supported_candidates(sequence)
        M = sequence.M
        m = M // 2
        total, disjoint = mask_counts(M, m)
        passing = [
            disjoint[_conflict_bits(M, candidate).bit_count()] if candidate.schema_ok else 0
            for candidate in candidates
        ]
        failure_products, powers = [1], [1]
        for pass_count in passing:
            if not 0 <= pass_count <= total:
                raise ArithmeticError("A refreshed pass count is outside the mask space.")
            failure_products.append(failure_products[-1] * (total - pass_count))
            powers.append(powers[-1] * total)

        reach, acceptance = [], []
        previous_valid = False
        for i, pass_count in enumerate(passing):
            reached = failure_products[i]
            accepted = reached * pass_count
            if accepted + failure_products[i + 1] != reached * total:
                raise ArithmeticError("Refreshed floor-half counts do not partition reach.")
            if previous_valid and reached:
                raise ArithmeticError("An earlier exact-valid pass must absorb later reach.")
            previous_valid = previous_valid or candidates[i].exact_valid is True
            reach.append((reached, powers[i]))
            acceptance.append((accepted, powers[i + 1]))
        return assemble_prefix_scores(sequence, m, reach, acceptance)


class ExactAllEdgeFirstPass:
    """Certify with the full conflict set and charge all reached edge checks."""

    def candidate_passes(self, candidate) -> bool:
        if not candidate.present or not candidate.schema_ok:
            return False
        bits = candidate.conflicts
        if type(bits) is not int or bits < 0:
            raise ValueError("Certification requires a complete conflict bitset.")
        certified = bits == 0
        if certified is not candidate.exact_valid:
            raise ValueError("Certification disagrees with the exact witness label.")
        return certified

    def expected_edge_checks(self, M, candidate, reached) -> int:
        return M if reached and candidate.present and candidate.schema_ok else 0

    def score_prefixes(self, sequence) -> PolicyScore:
        first_certified = None
        cumulative_cost = 0
        costs, reach, acceptance = [], [], []
        for i, candidate in enumerate(_supported_candidates(sequence)):
            reached = first_certified is None
            cumulative_cost += self.expected_edge_checks(sequence.M, candidate, reached)
            costs.append(cumulative_cost)
            reach.append((int(reached), 1))
            accepted = reached and self.candidate_passes(candidate)
            if accepted:
                first_certified = i
            acceptance.append((int(accepted), 1))
        score = assemble_prefix_scores(sequence, sequence.M, reach, acceptance)
        for i, cost in enumerate(costs):
            if (
                score.invalid_exact[i][0] != 0
                or score.prefix_values[i, _VALID] != sequence.oracle_coverage[i]
                or score.prefix_values[i, _CHECKS] != cost
            ):
                raise ArithmeticError(f"All-edge control invariant failed at K={i + 1}.")
        return score


class SchemaOnlyFirstPass:
    """Select the earliest passing schema position with zero edge checks."""

    def candidate_passes(self, candidate) -> bool:
        return candidate.present and candidate.schema_ok is True

    def expected_edge_checks(self, sequence, K) -> int:
        if type(K) is not int or K not in BUDGETS:
            raise ValueError("Expected checks require a configured prefix length.")
        if not sequence.prefix_supported[K - 1]:
            raise ValueError("Expected checks are undefined for an unsupported prefix.")
        return 0

    def score_prefixes(self, sequence) -> PolicyScore:
        candidates = _supported_candidates(sequence)
        passing_slots = 0
        for i, candidate in enumerate(candidates):
            if self.candidate_passes(candidate):
                passing_slots |= 1 << i
        first = (
            (passing_slots & -passing_slots).bit_length() - 1
            if passing_slots else len(candidates)
        )
        valid = first < len(candidates) and candidates[first].exact_valid is True
        reach = [(int(i <= first), 1) for i in range(len(candidates))]
        acceptance = [(int(i == first), 1) for i in range(len(candidates))]
        score = assemble_prefix_scores(sequence, 0, reach, acceptance)
        for i in range(len(candidates)):
            released = i >= first
            row = score.prefix_values[i]
            if (
                row[_VALID] != int(released and valid)
                or row[_INVALID] != int(released and not valid)
                or row[_ABSTENTION] != int(not released)
                or row[_CHECKS] != self.expected_edge_checks(sequence, i + 1)
            ):
                raise ArithmeticError(f"Schema-only control invariant failed at K={i + 1}.")
        return score


def _check_diagnostic_score(sequence, score, m, budget) -> None:
    if score.checked_edges != m:
        raise ValueError("Diagnostic coverage disagrees with the policy score.")
    if tuple(score.support) != tuple(sequence.prefix_supported) or not score.support[budget - 1]:
        raise ValueError("Diagnostic policy support disagrees with the candidate order.")
    if len(score.invalid_exact) < budget or len(score.first_acceptance_exact) < budget:
        raise ValueError("Diagnostic policy score lacks its required exact sidecars.")


class RepeatConflictFirstPassMassExclusion:
    """Subtract repeated or subsumed refreshed mass with fixed reach."""

    def score_diagnostic(self, sequence, refreshed_score, shared_score, m) -> dict:
        base, terminal = HYPOTHESIS_BUDGETS["H1"]
        if not sequence.prefix_supported[terminal - 1]:
            return {
                "supported": False, "reason": "missing_required_prefix",
                "refreshed_amplification": None, "shared_amplification": None,
                "diagnostic_amplification": None, "contribution": None,
                "attribution_margin": None, "qualification_flags": None,
                "refreshed_minus_shared": None,
            }
        _check_diagnostic_score(sequence, refreshed_score, m, terminal)
        _check_diagnostic_score(sequence, shared_score, m, terminal)
        refreshed = (
            Fraction(*refreshed_score.invalid_exact[terminal - 1])
            - Fraction(*refreshed_score.invalid_exact[base - 1])
        )
        shared = (
            Fraction(*shared_score.invalid_exact[terminal - 1])
            - Fraction(*shared_score.invalid_exact[base - 1])
        )
        _, disjoint = mask_counts(sequence.M, m)
        earlier = []
        flags = [False] * terminal
        contribution = Fraction(0)
        for i, candidate in enumerate(sequence.candidates[:terminal]):
            if not candidate.schema_ok or candidate.exact_valid:
                continue
            bits = _conflict_bits(sequence.M, candidate)
            if not disjoint[bits.bit_count()]:
                continue
            if i >= base and any((bits & prior) == prior for prior in earlier):
                flags[i] = True
                if shared_score.first_acceptance_exact[i][0] != 0:
                    raise ArithmeticError("A subsumed conflict has positive shared first-pass mass.")
                contribution += Fraction(*refreshed_score.first_acceptance_exact[i])
            earlier.append(bits)
        if not 0 <= contribution <= refreshed or shared < 0:
            raise ArithmeticError("Repeated-conflict mass is inconsistent with amplification.")
        return {
            "supported": True, "reason": None,
            "refreshed_amplification": refreshed, "shared_amplification": shared,
            "diagnostic_amplification": refreshed - contribution, "contribution": contribution,
            "attribution_margin": contribution - _H1_FRACTION * refreshed,
            "qualification_flags": tuple(flags), "refreshed_minus_shared": refreshed - shared,
        }


def _three_way_terms(sequence, disjoint, total) -> tuple[Fraction, Fraction]:
    """Compute the signed pairwise approximation and the triple term."""
    singleton_count = sum(shared_joint_count(sequence, slot, disjoint) for slot in (1, 2, 4))
    pair_count = sum(shared_joint_count(sequence, slots, disjoint) for slots in (3, 5, 6))
    triple_count = shared_joint_count(sequence, 7, disjoint)
    return Fraction(singleton_count - pair_count, total), Fraction(triple_count, total)


class ThreeWaySharedPassTermExclusion:
    """Remove the qualifying triple joint-pass term from shared K=3 release."""

    def score_diagnostic(self, sequence, shared_score, m) -> dict:
        (budget,) = HYPOTHESIS_BUDGETS["H4"]
        if not sequence.prefix_supported[budget - 1]:
            return {
                "supported": False, "reason": "missing_required_prefix",
                "exact_shared_invalid_release": None, "pairwise_approximation": None,
                "correction": None, "qualifies": None,
            }
        _check_diagnostic_score(sequence, shared_score, m, budget)
        exact = Fraction(*shared_score.invalid_exact[budget - 1])
        total, disjoint = mask_counts(sequence.M, m)
        conflicts = set()
        for candidate in sequence.candidates[:budget]:
            if not candidate.schema_ok or candidate.exact_valid:
                break
            bits = _conflict_bits(sequence.M, candidate)
            if bits in conflicts or not disjoint[bits.bit_count()]:
                break
            conflicts.add(bits)
        qualifies = len(conflicts) == budget
        approximation, correction = (
            _three_way_terms(sequence, disjoint, total) if qualifies else (exact, Fraction(0))
        )
        if exact - approximation != correction:
            raise ArithmeticError("The three-way correction disagrees with exact shared replay.")
        if m == max(sequence.M - 1, 0) and correction:
            raise ArithmeticError("Distinct all-but-one pass events must have zero triple overlap.")
        return {
            "supported": True, "reason": None,
            "exact_shared_invalid_release": exact, "pairwise_approximation": approximation,
            "correction": correction, "qualifies": qualifies,
        }