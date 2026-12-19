"""The fused Pallas near field of the traced soft pair counts (``near_kernel="pallas"``).

Off the GPU the kernels run in Pallas interpret mode, so these compare the
fused near field with the XLA one through :func:`traced_soft_pair_counts` --
counts and position gradients -- for the window and geometric rules, hard and
smooth (where the near-pair weights carry a gradient of their own), in a
periodic and an open box, with log and linear bins, with and without
sub-block culling, and with float32 window arithmetic.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from yggdrax.applications.corrfunc.binning import make_linear_edges, make_log_edges
from yggdrax.applications.corrfunc.pallas_pairs import make_window
from yggdrax.applications.corrfunc.traced import (
    plan_traced_pair_counts,
    traced_soft_pair_counts,
)

pytest.importorskip("jax.experimental.pallas")

_N = 1000
_S = 100.0


def _case(acceptance, smooth, *, box=1.0, log=True, sub_block=8, leaf=32):
    x = jax.random.uniform(jax.random.PRNGKey(3), (_N, 3), dtype=jnp.float64)
    edges = (make_log_edges if log else make_linear_edges)(0.02, 0.15, 10)
    cfg = plan_traced_pair_counts(
        x,
        edges=edges,
        sharpness=_S,
        log=log,
        box_size=box,
        leaf_size=leaf,
        sub_block=sub_block,
        acceptance=acceptance,
        smooth_band=smooth,
        window_eps=1e-6,
        theta=0.5,
    )
    return x, edges, cfg


def _run(x, edges, cfg, *, box=1.0, log=True):
    weights = jnp.linspace(1.0, 2.0, int(edges.shape[0]) - 1)

    def counts(p):
        return traced_soft_pair_counts(
            p, edges, cfg, sharpness=_S, box_size=box, log=log
        ).counts

    def loss(p):
        return jnp.dot(weights, counts(p))

    return np.asarray(counts(x)), np.asarray(jax.grad(loss)(x))


@pytest.mark.parametrize(
    "acceptance,smooth,box,log,sub_block",
    [
        ("window", 1.0, 1.0, True, 8),
        ("geometric", 2.0, 1.0, True, 8),  # smooth: near weights differentiated
        ("geometric", 2.0, None, True, 8),  # open box
        ("window", 1.0, 1.0, False, 8),  # linear bins: every edge evaluated
        ("window", 2.0, 1.0, True, 0),  # no sub-blocks: whole-leaf tiles
    ],
)
def test_fused_matches_xla_float64(acceptance, smooth, box, log, sub_block):
    x, edges, cfg = _case(acceptance, smooth, box=box, log=log, sub_block=sub_block)
    ref_c, ref_g = _run(x, edges, cfg, box=box, log=log)
    fused = dataclasses.replace(cfg, near_kernel="pallas")
    got_c, got_g = _run(x, edges, fused, box=box, log=log)
    np.testing.assert_allclose(got_c, ref_c, rtol=1e-13, atol=0)
    assert np.linalg.norm(got_g - ref_g) <= 1e-12 * np.linalg.norm(ref_g)


def test_fused_float32_windows():
    x, edges, cfg = _case("geometric", 2.0)
    ref_c, ref_g = _run(x, edges, cfg)
    fused = dataclasses.replace(cfg, near_kernel="pallas", near_window_dtype="float32")
    got_c, got_g = _run(x, edges, fused)
    np.testing.assert_allclose(got_c, ref_c, rtol=1e-4, atol=0)
    assert np.linalg.norm(got_g - ref_g) <= 1e-4 * np.linalg.norm(ref_g)


def test_window_is_local_only_when_it_pays():
    log_edges = make_log_edges(0.004, 0.04, 10)
    # s du = 100 ln(10) / 10 = 23: two edges each side in float64, one in float32
    assert make_window(log_edges, 100.0, log=True).m == 2
    assert make_window(log_edges, 100.0, log=True, window_dtype="float32").m == 1
    # broad windows (s du = 0.36 per bin) cover every edge: no local window
    assert make_window(make_linear_edges(0.0, 0.04, 10), 100.0, log=False).m == 0
    with pytest.raises(ValueError, match="window_dtype"):
        make_window(log_edges, 100.0, log=True, window_dtype="float16")
