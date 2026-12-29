# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt)
# Source for "Build a Reasoning Model (From Scratch)": https://mng.bz/lZ5B
# Code repository: https://github.com/rasbt/reasoning-from-scratch

import math

import pytest

from reasoning_from_scratch.pass_at_k import (
    mean_pass_at_k,
    pass_at_k,
)


class TestPassAtK:
    def test_k_equals_one_reduces_to_accuracy(self):
        # With k=1 the estimator reduces to c/n
        assert pass_at_k(4, 2, 1) == 0.5
        assert pass_at_k(10, 3, 1) == pytest.approx(0.3)

    def test_k_equals_n(self):
        # Drawing all n samples: correct iff at least one sample is correct
        assert pass_at_k(4, 1, 4) == 1.0
        assert pass_at_k(4, 0, 4) == 0.0

    def test_no_correct_samples(self):
        # c=0 yields 0.0 for any valid k
        assert pass_at_k(4, 0, 3) == 0.0
        assert pass_at_k(7, 0, 1) == 0.0

    def test_c_plus_k_exceeds_n(self):
        # Cannot draw k samples without hitting a correct one
        assert pass_at_k(4, 3, 2) == 1.0
        assert pass_at_k(5, 5, 3) == 1.0

    def test_known_value(self):
        # 1 - C(2, 2)/C(4, 2) = 1 - 1/6 = 5/6
        assert pass_at_k(4, 2, 2) == pytest.approx(5 / 6)

    @pytest.mark.parametrize(
        "n, c, k",
        [
            (10, 3, 1),
            (10, 3, 5),
            (20, 7, 4),
            (5, 5, 3),
            (6, 1, 6),
            (100, 37, 10),
        ],
    )
    def test_matches_combinatorial_definition(self, n, c, k):
        expected = 1.0 - math.comb(n - c, k) / math.comb(n, k)
        assert pass_at_k(n, c, k) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "n, c, k",
        [
            (4, 2, 0),   # k < 1
            (4, 2, 5),   # k > n
            (0, 0, 1),   # n < 1
            (4, -1, 2),  # c < 0
            (4, 5, 2),   # c > n
        ],
    )
    def test_invalid_inputs_raise(self, n, c, k):
        with pytest.raises(ValueError):
            pass_at_k(n, c, k)


class TestMeanPassAtK:
    def test_known_value(self):
        # Task 1: n=4, c=2, k=2 -> 5/6; task 2: c=0 -> 0.0
        per_task = [
            [True, False, True, False],
            [False, False, False, False],
        ]
        assert mean_pass_at_k(per_task, k=2) == pytest.approx(5 / 12)

    def test_accepts_zero_one_rewards(self):
        # Same shape as the stats["rewards"] lists returned by
        # ch06.compute_grpo_loss (float 0/1 rewards per example)
        per_task = [
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
        # Task 1: 1 - C(2, 2)/C(3, 2) = 1 - 1/3 = 2/3; task 2: 1.0
        assert mean_pass_at_k(per_task, k=2) == pytest.approx(5 / 6)

    def test_single_task_matches_pass_at_k(self):
        assert mean_pass_at_k([[1, 0, 1, 1]], k=3) == pytest.approx(
            pass_at_k(4, 3, 3)
        )

    def test_empty_task_sequence_raises(self):
        with pytest.raises(ValueError):
            mean_pass_at_k([], k=2)

    def test_empty_correctness_sequence_raises(self):
        with pytest.raises(ValueError):
            mean_pass_at_k([[True, False], []], k=1)

    def test_k_larger_than_task_samples_raises(self):
        with pytest.raises(ValueError):
            mean_pass_at_k([[True, False]], k=3)
