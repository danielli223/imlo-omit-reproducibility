import unittest
from analysis import first_pass, cluster_masks, exact_outcomes, greedy_proposal


class FeasibilityChecks(unittest.TestCase):
    def test_shared_and_refreshed_repeat_conflicts(self):
        masks = (1, 2)
        shared, refreshed = exact_outcomes((1, 1), masks)
        self.assertEqual(shared, (0, 0.5, 0.5))
        self.assertEqual(refreshed, (0, 0.75, 0.25))

    def test_missing_schema_and_valid_candidate(self):
        self.assertEqual(exact_outcomes((None, 0), (1,)), ((1, 0, 0), (1, 0, 0)))

    def test_star_omissions_are_indexed_by_vertex(self):
        self.assertEqual(cluster_masks(4, ((0, 1), (1, 2), (2, 3))), (1, 3, 6, 4))

    def test_full_screen_agrees_with_full(self):
        edges = ((0, 1), (1, 2), (0, 2))
        candidates = iter(((0, 1, 1), (0, 1, 2)))
        full = first_pass(edges, candidates, 'full')
        staged = first_pass(edges, iter(((0, 1, 1), (0, 1, 2))), 'staged')
        self.assertEqual(full, staged)
        self.assertEqual(full, ((0, 1, 2), 2, 5))
        self.assertEqual(first_pass(edges, iter(((0, 1, 1), (0, 1, 2))), 'partial'), ((0, 1, 1), 1, 1))

    def test_generator_has_fixed_seed_and_legal_colors(self):
        import random
        adjacency = ((1, 2), (0, 2), (0, 1))
        first = greedy_proposal(adjacency, 3, random.Random(5))
        self.assertEqual(first, greedy_proposal(adjacency, 3, random.Random(5)))
        self.assertEqual(len(set(first)), 3)


if __name__ == '__main__':
    unittest.main()
