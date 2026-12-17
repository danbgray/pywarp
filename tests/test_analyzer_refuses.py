"""Until 0.3.0 the analyzer says it is not reliable, instead of returning zeros."""

import pytest

from warp.analyzer import NotReliableError, utils
from warp.analyzer.do_frame_transfer import do_frame_transfer
from warp.analyzer.eval_metric import eval_metric
from warp.analyzer.get_energy_conditions import get_energy_conditions
from warp.analyzer.get_scalars import get_scalars
from warp.core import energy_tensor, minkowski_metric
from warp.pipeline import run_parameter_sweep, run_time_evolution

METRIC = minkowski_metric((1, 6, 6, 6))
ENERGY = energy_tensor(METRIC)


@pytest.mark.parametrize("call", [
    lambda: eval_metric(METRIC),
    lambda: get_energy_conditions(ENERGY, METRIC, "Null"),
    lambda: get_scalars(METRIC),
    lambda: do_frame_transfer(METRIC, ENERGY, "Eulerian"),
    lambda: run_parameter_sweep([METRIC]),
    lambda: run_time_evolution(lambda t: METRIC, [0.0]),
    lambda: utils.do_frame_transfer(METRIC, ENERGY, "Eulerian"),
    lambda: utils.change_tensor_index(ENERGY, "covariant", METRIC),
    lambda: utils.get_eulerian_transformation_matrix(METRIC["tensor"], "cartesian"),
    lambda: utils.generate_uniform_field("nulllike", 10),
    lambda: utils.get_trace(ENERGY, METRIC),
])
def test_analyzer_refuses(call):
    with pytest.raises(NotReliableError) as caught:
        call()
    message = str(caught.value)
    assert "because" in message
    assert "0.3.0" in message
    assert "energy_tensor" in message
