"""Scores held-out lineage probabilities for a defined pair of categories."""

from __future__ import annotations

import numpy as np


def conditional_pair_scores(probabilities, categories, blocks, focal):
    """Conditions unit-level predictions on either of the two named categories.

    Probabilities must already average over each unit's alternative localities.
    Block averages give each represented paternal block equal weight. AUC counts
    tied positive-negative pairs as one half. These scores do not account for
    selecting the archaeological measurement before cross-validation.
    """
    categories = np.asarray(categories)
    blocks = np.asarray(blocks)
    if categories.ndim != 1 or blocks.shape != categories.shape:
        raise ValueError("One category and block are required per unit")
    if len(focal) != 2 or focal[0] == focal[1]:
        raise ValueError("Two distinct focal categories are required")
    if "baseline" not in probabilities:
        raise ValueError("Baseline predictions are required")
    selected = np.isin(categories, focal)
    positive = categories[selected] == focal[0]
    if not positive.any() or positive.all():
        raise ValueError("Both focal categories must be represented")
    _, group = np.unique(blocks[selected], return_inverse=True)
    denominator = np.bincount(group)
    losses, summaries = {}, {}
    for name, values in probabilities.items():
        values = np.asarray(values, dtype=float)
        if (values.ndim != 2 or values.shape[0] != len(categories)
                or min(focal) < 0 or max(focal) >= values.shape[1]
                or not np.isfinite(values).all() or np.any(values < 0)
                or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-12)):
            raise ValueError("Invalid unit-level category probabilities")
        pair = values[selected][:, focal]
        total = pair.sum(axis=1)
        if np.any(total <= 0):
            raise ValueError("The focal pair has zero predicted probability")
        probability = pair[:, 0] / total
        observed = np.where(positive, probability, 1 - probability)
        if np.any(observed <= 0):
            raise ValueError("The observed focal category has zero predicted probability")
        loss = -np.log(observed)
        brier = (probability - positive) ** 2
        greater = probability[positive, None] > probability[~positive]
        tied = probability[positive, None] == probability[~positive]
        losses[name] = loss
        summaries[name] = {
            "mean_unit_log_loss": float(loss.mean()),
            "mean_unit_brier_score": float(brier.mean()),
            "auc": float(greater.mean() + 0.5 * tied.mean()),
        }
    for name, loss in losses.items():
        difference = loss - losses["baseline"]
        block_mean = np.bincount(group, weights=difference) / denominator
        summaries[name].update(
            equal_block_log_loss_change_from_baseline=float(block_mean.mean()),
            blocks_with_lower_loss=int((block_mean < 0).sum()),
        )
    return {
        "positive_category": int(focal[0]),
        "negative_category": int(focal[1]),
        "units": int(selected.sum()),
        "proxy_blocks": int(len(denominator)),
        "models": summaries,
    }
