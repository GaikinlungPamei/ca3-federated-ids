"""Faithfulness (PyG fidelity, characterization_score), sparsity, and stability across rounds/aggregators.

Status: stub (signatures only); not used in the studies.
"""

def faithfulness(explainer, explanation):
    raise NotImplementedError


def mask_stability(masks_a, masks_b):
    """Spearman rank correlation of edge masks."""
    raise NotImplementedError
