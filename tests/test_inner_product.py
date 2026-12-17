import numpy as np
from warp.analyzer.utils import get_inner_product


def test_get_inner_product_consistency():
    """Ensure shared get_inner_product matches original einsum formulation."""
    vector1 = {"field": np.random.rand(4, 3, 2)}
    vector2 = {"field": np.random.rand(4, 3, 2)}
    metric = {"tensor": np.random.rand(4, 4, 3, 2)}

    expected = np.einsum(
        "i...,ij...,j...->...",
        vector1["field"],
        metric["tensor"],
        vector2["field"],
    )

    result = get_inner_product(vector1, vector2, metric)
    assert np.allclose(result, expected)

