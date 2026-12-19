# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt)
# Source for "Build a Reasoning Model (From Scratch)": https://mng.bz/lZ5B
# Code repository: https://github.com/rasbt/reasoning-from-scratch

"""
Unbiased pass@k estimation for multi-sample evaluation.

The pass@k metric measures the probability that at least one of k
samples drawn from a model solves a task. Simply checking whether
any of the first k samples is correct is a biased estimator of
pass@k when fewer than n samples were drawn in total. Chen et al.
(2021), "Evaluating Large Language Models Trained on Code", derive
the unbiased estimator

    pass@k = 1 - C(n - c, k) / C(n, k)

where n is the total number of samples drawn per task and c is the
number of correct samples among them.

This module evaluates that estimator in a numerically stable product
form and provides a helper to average it over many tasks. It pairs
naturally with the multi-sample workflows in this repository, e.g.:

- Grade the ``short_answers`` returned by
  ``reasoning_from_scratch.ch04.self_consistency_vote`` with
  ``reasoning_from_scratch.ch03.grade_answer`` to obtain one
  correctness list per problem.
- Feed the per-example reward lists collected in ``stats["rewards"]``
  by ``reasoning_from_scratch.ch06.compute_grpo_loss``.

Only the Python standard library is used.
"""


def pass_at_k(n, c, k):
    """Compute the unbiased pass@k estimate for a single task.

    Parameters
    ----------
    n : int
        Total number of samples drawn for the task (must be >= 1).
    c : int
        Number of correct samples among the n samples (0 <= c <= n).
    k : int
        Number of samples drawn at inference time (1 <= k <= n).

    Returns
    -------
    float
        The unbiased estimate of the probability that at least one
        of k samples solves the task, i.e.
        1 - C(n - c, k) / C(n, k), evaluated as
        1 - prod_{i=0}^{k-1} (n - c - i) / (n - i).

    Raises
    ------
    ValueError
        If any of the inputs is out of its valid range.
    """
    if n < 1:
        raise ValueError(f"n must be a positive integer, got {n}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k > n:
        raise ValueError(
            f"k ({k}) cannot exceed the number of samples n ({n})"
        )
    if c < 0:
        raise ValueError(f"c ({c}) cannot be negative")
    if c > n:
        raise ValueError(
            f"c ({c}) cannot exceed the number of samples n ({n})"
        )

    # If the k samples cannot all be drawn from the incorrect ones,
    # at least one correct sample is guaranteed to be picked.
    if n - c < k:
        return 1.0

    # Stable product form of 1 - C(n - c, k) / C(n, k)
    product = 1.0
    for i in range(k):
        product *= (n - c - i) / (n - i)
    return 1.0 - product


def mean_pass_at_k(per_task_correct, k):
    """Average the unbiased pass@k estimate over multiple tasks.

    Parameters
    ----------
    per_task_correct : iterable of sequences
        One sequence of correctness values per task. Each entry may
        be a boolean or a 0/1 reward, e.g. the lists returned in
        ``stats["rewards"]`` by ``compute_grpo_loss``, or
        ``[grade_answer(s, ground_truth) for s in short_answers]``
        built from a ``self_consistency_vote`` result.
    k : int
        Number of samples drawn at inference time (1 <= k <= n for
        every task, where n is that task's number of samples).

    Returns
    -------
    float
        The arithmetic mean of the per-task pass@k estimates.

    Raises
    ------
    ValueError
        If no tasks are provided, if a task has an empty correctness
        sequence, or if any per-task input to ``pass_at_k`` is invalid.
    """
    per_task_correct = list(per_task_correct)
    if not per_task_correct:
        raise ValueError(
            "per_task_correct must contain at least one task"
        )

    values = []
    for i, samples in enumerate(per_task_correct):
        samples = list(samples)
        if not samples:
            raise ValueError(
                f"Task at index {i} has an empty correctness sequence"
            )
        num_correct = sum(1 for s in samples if s)
        values.append(pass_at_k(len(samples), num_correct, k))

    return sum(values) / len(values)
