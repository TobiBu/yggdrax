"""Fused Pallas near field for the traced soft pair counts (opt-in prototype).

The XLA near field of :func:`~yggdrax.applications.corrfunc.traced.traced_soft_pair_counts`
does its work in three materialised steps: it expands every near leaf pair into
its ``k^2`` sub-block pairs and culls them (``_culled_subblock_pairs``: a
``(near_cap, k, k)`` candidate tensor, a cumsum and a scatter), gathers the
surviving ``(chunk, B, B, 3)`` blocks, and evaluates all ``nbins + 1`` logistic
gates of every slot into a ``(chunk, B, B, nbins)`` tensor before reducing it.
Reverse mode re-runs that (the scan body is checkpointed) and transposes the
gathers into scatters.

This module does the same sum in registers:

* **One kernel per pass.** A program streams a range of near leaf pairs; for
  each it runs the same sub-block bounding-box test as ``_culled_subblock_pairs``
  as a scalar branch and evaluates only the surviving ``B x B`` tiles. Nothing
  per pair or per slot reaches HBM; the output is one ``nbins + 1`` vector per
  program.
* **Edge sums, not bin sums.** The soft count of bin ``b`` is
  ``G_b - G_(b+1)`` with ``G_j = sum over slots of sigmoid(s (u - u_j))``. A
  gate that is saturated (``|s (u - u_j)| > T``, with ``sigmoid(-T)`` below the
  working precision's resolution) contributes exactly ``1`` or ``0``, so only
  the gates near ``u`` need evaluating and the rest are integer adds.
* **One exponential per slot.** For edges uniform in ``u`` (``make_log_edges``,
  ``make_linear_edges``), ``exp(-s (u - u_j)) = exp(-s (u - u_j0)) q^(j - j0)``
  with ``q = exp(s du)``: the ``2m`` gates of a slot's window cost one ``exp``
  and ``2m`` reciprocals, not ``nbins + 1`` logistic functions.
* **Optional float32 window arithmetic.** The displacement and ``r^2`` stay in
  the input precision; ``u``, the gates and their derivatives can be float32
  (``window_dtype="float32"``), accumulated in the input precision.
* **A reverse kernel without atomics.** The gradient pass gives each program
  one target sub-block and walks that leaf's near pairs in *both* directions
  (a CSR table built by one sort), so every particle's gradient is summed in
  registers by the one program that owns it.

The result equals the XLA path up to round-off in float64 (the gates dropped as
saturated are below ``1e-16``); with float32 windows the per-slot gates carry
float32 rounding. ``edges`` and ``sharpness`` must be concrete (they set static
loop bounds) and are not differentiated.
"""

from __future__ import annotations

import math
import os
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from yggdrax.pallas._compat import KernelRef, pallas_backend_kwargs

if TYPE_CHECKING:
    from jax.experimental import pallas as pl
else:
    try:  # pragma: no cover - import is environment-dependent
        from jax.experimental import pallas as pl
    except Exception:  # pragma: no cover - Pallas is optional
        pl = None

__all__ = ["Window", "make_window", "fused_near_counts"]

#: ``|s (u - u_j)|`` beyond which a gate is taken as exactly 0 or 1:
#: ``sigmoid(-37) = 8.5e-17`` (below float64's half-ulp of 1),
#: ``sigmoid(-17) = 4.1e-8`` (below float32's).
_SATURATE = {"float64": 37.0, "float32": 17.0}

#: Same epsilon as ``estimator._pairwise_dist``: ``r = sqrt(r^2 + 1e-30)``.
_R2_EPS = 1e-30


class Window(NamedTuple):
    """Static description of the soft windows, closed over by the kernels."""

    edges_u: tuple[float, ...]  # edges in the window coordinate u (log r or r)
    log: bool
    sharpness: float
    uniform: bool  # edges equally spaced in u
    du: float  # spacing in u (uniform only)
    m: int  # local half-width in edges; 0 evaluates every edge
    wdtype: str  # "float64" | "float32": dtype of u, the gates and dL/du

    @property
    def nedges(self) -> int:
        return len(self.edges_u)


def make_window(
    edges: Any,
    sharpness: Any,
    *,
    log: bool,
    window_dtype: str = "float64",
    local: bool = True,
) -> Window:
    """Static window description from concrete ``edges`` and ``sharpness``.

    Args:
        edges: Bin edges in separation, shape ``(nbins + 1,)``. Concrete.
        sharpness: Logistic sharpness ``s``. Concrete.
        log: Whether the windows act on ``log r``.
        window_dtype: ``"float64"`` or ``"float32"``.
        local: Evaluate only the gates within ``T / s`` of a slot's ``u`` (needs
            uniform edges; falls back to every edge otherwise).

    Returns:
        The window description.

    Raises:
        ValueError: If ``edges`` or ``sharpness`` are traced, or the dtype is
            unknown.
    """
    if window_dtype not in _SATURATE:
        raise ValueError(f"window_dtype must be float64 or float32, got {window_dtype}")
    try:
        e = np.asarray(edges, dtype=np.float64)
        s = float(sharpness)
    except Exception as exc:  # a tracer: TracerArrayConversionError and kin
        raise ValueError(
            "the fused near field needs concrete edges and sharpness"
        ) from exc
    eu = np.log(np.clip(e, 1e-30, None)) if log else e
    d = np.diff(eu)
    uniform = bool(d.size and np.allclose(d, d[0], rtol=1e-9, atol=0.0))
    m = 0
    if local and uniform:
        m = int(math.ceil(_SATURATE[window_dtype] / (s * float(d[0]))))
        if 2 * m >= eu.size:  # the window would cover every edge anyway
            m = 0
    return Window(
        edges_u=tuple(float(v) for v in eu),
        log=bool(log),
        sharpness=s,
        uniform=uniform,
        du=float(d[0]) if uniform else 0.0,
        m=m,
        wdtype=window_dtype,
    )


# --------------------------------------------------------------------------
# per-tile arithmetic, shared by the kernels and the pure-JAX twin
# --------------------------------------------------------------------------


def _divmod(i, k: int):
    """``(i // k, i % k)`` for a non-negative traced index and static ``k``.

    Triton lowering of ``jnp.remainder``/``floor_divide`` on int64 fails on
    jax 0.11.2 (its divide-by-zero guard lowers to an i1 operand); truncating
    division is exact here because ``i >= 0``.
    """
    q = lax.div(i, jnp.asarray(k, i.dtype))
    return q, i - q * k


def _displacement(xa, xb, box):
    """Minimum-image displacement components ``xa[:, None] - xb[None, :]``."""
    out = []
    for dim in range(3):
        d = xa[dim][:, None] - xb[dim][None, :]
        if box is not None:
            length = box[dim]
            d = d - length * jnp.floor(d / length + 0.5)
        out.append(d)
    return out


def _window_u(r2, win: Window):
    """``u`` of each slot in the window dtype."""
    wd = jnp.dtype(win.wdtype)
    r2w = (r2 + _R2_EPS).astype(wd)
    if win.log:
        return 0.5 * jnp.log(r2w)
    return jnp.sqrt(r2w)


def _gates(u, win: Window):
    """What a slot adds to each edge sum ``G_j``, split for exact accumulation.

    Every evaluated gate ``g = sigmoid(x)``, ``x = s (u - u_j)``, is stored as
    its smaller side: ``small = sigmoid(-|x|)``, and ``g = small`` (``x <= 0``)
    or ``g = 1 - small`` (``x > 0``). The 1s go to an exact counter and only the
    small parts are summed as floats, so ``G_b - G_(b+1)`` loses nothing to the
    size of ``G``. One ``exp`` gives ``small`` either way, and the derivative is
    ``small (1 - small)``.

    Returns ``(contrib, dsig, idx, inside)``:

    * ``contrib[j] = (frac, one)``: the float part of edge ``j``'s gate
      (``+small`` or ``-small``; 0 where saturated) and a boolean tile of the
      1s (gates above 1/2, and the saturated ones below the local window);
    * ``dsig``: ``sigmoid'(x)`` of each evaluated gate; ``idx`` their edge
      indices (``None`` in the all-edges mode, where ``dsig[j]`` is edge ``j``);
    * ``inside``: False where every gate is saturated at 1 -- such a slot adds
      the same 1 to every ``G_j``, which no bin sees, so callers drop it.
    """
    wd = u.dtype
    s = win.sharpness
    ne = win.nedges
    zero = jnp.asarray(0.0, wd)
    one_w = jnp.asarray(1.0, wd)
    tsat = _SATURATE[win.wdtype]

    def split(e):  # e = exp(-x)
        pos = e < one_w  # x > 0
        small = jnp.where(pos, e, one_w) / (one_w + e)
        return pos, small, jnp.where(pos, -small, small), small * (one_w - small)

    if win.m == 0:
        contrib, dsig = [], []
        for j in range(ne):
            pos, _, frac, ds = split(jnp.exp(-s * (u - win.edges_u[j])))
            contrib.append((frac, pos))
            dsig.append(ds)
        inside = u < win.edges_u[-1] + tsat / s
        return contrib, dsig, None, inside
    m = win.m
    u0, du = win.edges_u[0], win.du
    kf = jnp.clip(jnp.floor((u - u0) / du), -m - 1.0, ne + m - 1.0)
    k = kf.astype(jnp.int32)
    j0 = kf - (m - 1.0)  # first window edge index, as a float
    e0 = jnp.exp(-s * (u - (u0 + j0 * du)))
    q = math.exp(s * du)
    parts, dsig, idx = [], [], []
    for i in range(2 * m):
        e = e0 * jnp.asarray(q**i, wd) if i else e0
        pos, _, frac, ds = split(e)
        parts.append((pos, frac))
        dsig.append(ds)
        idx.append(k - (m - 1) + i)
    contrib = []
    for j in range(ne):
        frac = zero
        one = k - m >= j  # below the window: saturated at 1
        for i in range(2 * m):
            hit = idx[i] == j
            frac = frac + jnp.where(hit, parts[i][1], zero)
            one = one | (hit & parts[i][0])
        contrib.append((frac, one))
    return contrib, dsig, idx, k - m < ne - 1


def _dl_du(dsig, idx, cg, win: Window):
    """``dL/du`` per slot from the edge cotangents ``cg`` (scalars, per edge)."""
    s = win.sharpness
    wd = dsig[0].dtype
    cg = [c.astype(wd) for c in cg]
    out = jnp.zeros_like(dsig[0])
    if idx is None:
        for j in range(win.nedges):
            out = out + cg[j] * dsig[j]
        return s * out
    for i in range(len(dsig)):
        cgi = jnp.zeros_like(dsig[i])
        for j in range(win.nedges):
            cgi = jnp.where(idx[i] == j, cg[j], cgi)
        out = out + cgi * dsig[i]
    return s * out


def _du_dd(d, r2, u, win: Window, acc_dtype):
    """``du / d(displacement)`` per component."""
    if win.log:
        inv = 1.0 / (r2 + _R2_EPS)
    else:
        inv = 1.0 / u.astype(acc_dtype)
    return [dk * inv for dk in d]


# --------------------------------------------------------------------------
# sub-block boxes (the culling test of _culled_subblock_pairs)
# --------------------------------------------------------------------------


def _subblock_boxes(blocks, leaf_mask, sub):
    """Centre and half-width ``(L, k, 4)`` of every sub-block; empty ones far."""
    lc, leaf, dim = blocks.shape
    k = leaf // sub
    pos = lax.stop_gradient(blocks).reshape(lc, k, sub, dim)
    occ = (leaf_mask.reshape(lc, k, sub) > 0)[..., None]
    big = jnp.asarray(jnp.finfo(pos.dtype).max, pos.dtype)
    lo = jnp.min(jnp.where(occ, pos, big), axis=2)
    hi = jnp.max(jnp.where(occ, pos, -big), axis=2)
    filled = jnp.any(occ[..., 0], axis=-1)
    center = jnp.where(filled[..., None], 0.5 * (lo + hi), 0.0)
    # an empty sub-block gets a hugely negative half-width: its gap is never
    # inside the reach (|d| - (ha + hb) > 1e30)
    half = jnp.where(filled[..., None], 0.5 * (hi - lo), -1e30)
    pad = jnp.zeros((lc, k, 1), pos.dtype)
    return jnp.concatenate([center, pad], -1), jnp.concatenate([half, pad], -1)


def _close(ctr_ref, half_ref, a, ua, b, vb, box, reach2):
    """Scalar: whether sub-blocks ``(a, ua)`` and ``(b, vb)`` can hold a pair in reach."""
    gap2 = None
    for dim in range(3):
        d = ctr_ref[b, vb, dim] - ctr_ref[a, ua, dim]
        if box is not None:
            d = d - box[dim] * jnp.floor(d / box[dim] + 0.5)
        g = jnp.maximum(jnp.abs(d) - (half_ref[a, ua, dim] + half_ref[b, vb, dim]), 0.0)
        gap2 = g * g if gap2 is None else gap2 + g * g
    return gap2 < reach2


# --------------------------------------------------------------------------
# kernels
# --------------------------------------------------------------------------


class _Static(NamedTuple):
    """Everything the kernels specialise on (hashable)."""

    win: Window
    box: tuple[float, ...] | None
    leaf: int
    sub: int
    reach2: float
    per_prog: int
    num_warps: int
    interpret: bool


def _load_sub(tbl_ref, mask_ref, row, part, sub):
    lanes = pl.dslice(part * sub, sub)
    x = [tbl_ref[row, lanes, dim] for dim in range(3)]
    return x, mask_ref[row, lanes]


def _fwd_tile(acc, xa, ma, xb, mb, weight, extra, st: _Static):
    """Add one ``B x B`` tile's gates to the edge accumulators.

    ``acc`` is ``(frac, ones)``: per edge, the fractional gates times the pair
    weight (input precision), and the weight of the slots whose gate is
    saturated at 1 -- kept apart so the fractional sums are not rounded at the
    scale of the integer counts. With a 0/1 weight the second is an exact
    integer count.
    """
    win = st.win
    frac, ones = acc
    acc_dtype = frac[0].dtype
    d = _displacement(xa, xb, st.box)
    r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    u = _window_u(r2, win)
    contrib, _, _, inside = _gates(u, win)
    live = (ma[:, None] > 0) & (mb[None, :] > 0) & inside
    if extra is not None:
        live = live & extra
    new_frac, new_ones = [], []
    for f, o, (c, one) in zip(frac, ones, contrib):
        new_frac.append(f + jnp.where(live, c.astype(acc_dtype), 0.0) * weight)
        new_ones.append(o + jnp.where(live & one, weight, 0.0).astype(acc_dtype))
    return tuple(new_frac), tuple(new_ones)


def _pairs_fwd_kernel(
    tbl_ref: KernelRef,
    mask_ref: KernelRef,
    ctr_ref: KernelRef,
    half_ref: KernelRef,
    a_ref: KernelRef,
    b_ref: KernelRef,
    w_ref: KernelRef,
    out_ref: KernelRef,
    *,
    st: _Static,
    num_pairs: int,
    nep: int,
):
    """Edge sums over a range of near leaf pairs (cross-leaf slots)."""
    g = pl.program_id(0)
    start = g * st.per_prog
    stop = jnp.minimum(start + st.per_prog, num_pairs)
    sub, k = st.sub, st.leaf // st.sub
    acc_dtype = tbl_ref.dtype
    zero = jnp.zeros((sub, sub), acc_dtype)
    acc0 = (
        tuple(zero for _ in range(st.win.nedges)),
        tuple(zero for _ in range(st.win.nedges)),
    )

    def pair(p, acc):
        weight = w_ref[p]

        def live(acc):
            ra, rb = a_ref[p], b_ref[p]

            def subpair(uv, acc):
                ua, vb = _divmod(uv, k)

                def tile(acc):
                    xa, ma = _load_sub(tbl_ref, mask_ref, ra, ua, sub)
                    xb, mb = _load_sub(tbl_ref, mask_ref, rb, vb, sub)
                    return _fwd_tile(acc, xa, ma, xb, mb, weight, None, st)

                return lax.cond(
                    _close(ctr_ref, half_ref, ra, ua, rb, vb, st.box, st.reach2),
                    tile,
                    lambda acc: acc,
                    acc,
                )

            return lax.fori_loop(0, k * k, subpair, acc)

        return lax.cond(weight != 0, live, lambda acc: acc, acc)

    acc = lax.fori_loop(start, stop, pair, acc0)
    lane = jnp.arange(nep)
    vf = jnp.zeros((nep,), acc_dtype)
    vo = jnp.zeros((nep,), acc_dtype)
    for j in range(st.win.nedges):
        vf = jnp.where(lane == j, jnp.sum(acc[0][j]), vf)
        vo = jnp.where(lane == j, jnp.sum(acc[1][j]), vo)
    out_ref[0, 0, :] = vf
    out_ref[0, 1, :] = vo


def _self_fwd_kernel(
    tbl_ref: KernelRef,
    mask_ref: KernelRef,
    ctr_ref: KernelRef,
    half_ref: KernelRef,
    out_ref: KernelRef,
    *,
    st: _Static,
    num_leaves: int,
    nep: int,
):
    """Edge sums over within-leaf pairs ``i < j`` of a range of leaves."""
    g = pl.program_id(0)
    start = g * st.per_prog
    stop = jnp.minimum(start + st.per_prog, num_leaves)
    sub, k = st.sub, st.leaf // st.sub
    acc_dtype = tbl_ref.dtype
    zero = jnp.zeros((sub, sub), acc_dtype)
    acc0 = (
        tuple(zero for _ in range(st.win.nedges)),
        tuple(zero for _ in range(st.win.nedges)),
    )
    ii = lax.broadcasted_iota(jnp.int32, (sub, sub), 0)
    jj = lax.broadcasted_iota(jnp.int32, (sub, sub), 1)
    upper = ii < jj

    def leaf(lf, acc):
        def subpair(uv, acc):
            ua, vb = _divmod(uv, k)

            def tile(acc):
                xa, ma = _load_sub(tbl_ref, mask_ref, lf, ua, sub)
                xb, mb = _load_sub(tbl_ref, mask_ref, lf, vb, sub)
                extra = upper | (ua != vb)
                return _fwd_tile(acc, xa, ma, xb, mb, 1.0, extra, st)

            go = (ua <= vb) & _close(
                ctr_ref, half_ref, lf, ua, lf, vb, st.box, st.reach2
            )
            return lax.cond(go, tile, lambda acc: acc, acc)

        return lax.cond(
            mask_ref[lf, 0] > 0,
            lambda acc: lax.fori_loop(0, k * k, subpair, acc),
            lambda acc: acc,
            acc,
        )

    acc = lax.fori_loop(start, stop, leaf, acc0)
    lane = jnp.arange(nep)
    vf = jnp.zeros((nep,), acc_dtype)
    vo = jnp.zeros((nep,), acc_dtype)
    for j in range(st.win.nedges):
        vf = jnp.where(lane == j, jnp.sum(acc[0][j]), vf)
        vo = jnp.where(lane == j, jnp.sum(acc[1][j]), vo)
    out_ref[0, 0, :] = vf
    out_ref[0, 1, :] = vo


def _bwd_kernel(
    tbl_ref: KernelRef,
    mask_ref: KernelRef,
    ctr_ref: KernelRef,
    half_ref: KernelRef,
    off_ref: KernelRef,
    src_ref: KernelRef,
    w_ref: KernelRef,
    cg_ref: KernelRef,
    out_ref: KernelRef,
    *,
    st: _Static,
):
    """Gradient of ``sum_j cg_j G_j`` for one target sub-block (all its pairs)."""
    lf = pl.program_id(0)
    ua = pl.program_id(1)
    sub, k = st.sub, st.leaf // st.sub
    win = st.win
    acc_dtype = tbl_ref.dtype
    xa, ma = _load_sub(tbl_ref, mask_ref, lf, ua, sub)
    cg = [cg_ref[j] for j in range(win.nedges)]
    zero = jnp.zeros((sub,), acc_dtype)
    ii = lax.broadcasted_iota(jnp.int32, (sub, sub), 0)
    jj = lax.broadcasted_iota(jnp.int32, (sub, sub), 1)
    offdiag = ii != jj

    def tile(acc, rb, vb, weight, extra):
        xb, mb = _load_sub(tbl_ref, mask_ref, rb, vb, sub)
        d = _displacement(xa, xb, st.box)
        r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        u = _window_u(r2, win)
        _, dsig, idx, _ = _gates(u, win)
        dldu = _dl_du(dsig, idx, cg, win).astype(acc_dtype)
        live = (ma[:, None] > 0) & (mb[None, :] > 0)
        if extra is not None:
            live = live & extra
        grad = _du_dd(d, r2, u, win, acc_dtype)
        return tuple(
            a + jnp.sum(jnp.where(live, dldu * gk, 0.0), axis=1) * weight
            for a, gk in zip(acc, grad)
        )

    def source(rb, weight, is_self, acc):
        def part(vb, acc):
            extra = offdiag | (vb != ua) if is_self else None
            return lax.cond(
                _close(ctr_ref, half_ref, lf, ua, rb, vb, st.box, st.reach2),
                lambda acc: tile(acc, rb, vb, weight, extra),
                lambda acc: acc,
                acc,
            )

        return lax.fori_loop(0, k, part, acc)

    acc = (zero, zero, zero)
    acc = lax.fori_loop(
        off_ref[lf],
        off_ref[lf + 1],
        lambda p, acc: source(src_ref[p], w_ref[p], False, acc),
        acc,
    )
    acc = lax.cond(
        mask_ref[lf, ua * sub] > 0,
        lambda acc: source(lf, 1.0, True, acc),
        lambda acc: acc,
        acc,
    )
    for dim in range(3):
        out_ref[0, 0, :, dim] = jnp.where(ma > 0, acc[dim], 0.0)
    out_ref[0, 0, :, 3] = zero


def _pairdot_kernel(
    tbl_ref: KernelRef,
    mask_ref: KernelRef,
    ctr_ref: KernelRef,
    half_ref: KernelRef,
    a_ref: KernelRef,
    b_ref: KernelRef,
    cg_ref: KernelRef,
    out_ref: KernelRef,
    *,
    st: _Static,
    num_pairs: int,
):
    """Per near pair ``sum_slots sum_j cg_j gate_j`` (the near-weight cotangent)."""
    g = pl.program_id(0)
    sub, k = st.sub, st.leaf // st.sub
    win = st.win
    acc_dtype = tbl_ref.dtype
    cg = [cg_ref[j] for j in range(win.nedges)]
    lane = jnp.arange(st.per_prog)
    base = g * st.per_prog

    def pair(i, vec):
        p = jnp.minimum(base + i, num_pairs - 1)
        ra, rb = a_ref[p], b_ref[p]

        def subpair(uv, tot):
            ua, vb = _divmod(uv, k)

            def tile(tot):
                xa, ma = _load_sub(tbl_ref, mask_ref, ra, ua, sub)
                xb, mb = _load_sub(tbl_ref, mask_ref, rb, vb, sub)
                d = _displacement(xa, xb, st.box)
                r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                contrib, _, _, inside = _gates(_window_u(r2, win), win)
                live = (ma[:, None] > 0) & (mb[None, :] > 0) & inside
                val = jnp.zeros(r2.shape, acc_dtype)
                for j in range(win.nedges):
                    c, one = contrib[j]
                    g = c.astype(acc_dtype) + jnp.where(one, 1.0, 0.0).astype(acc_dtype)
                    val = val + cg[j] * g
                return tot + jnp.sum(jnp.where(live, val, 0.0))

            return lax.cond(
                _close(ctr_ref, half_ref, ra, ua, rb, vb, st.box, st.reach2),
                tile,
                lambda tot: tot,
                tot,
            )

        tot = lax.fori_loop(0, k * k, subpair, jnp.zeros((), acc_dtype))
        return jnp.where(lane == i, tot, vec)

    vec = lax.fori_loop(0, st.per_prog, pair, jnp.zeros((st.per_prog,), acc_dtype))
    out_ref[...] = vec


# --------------------------------------------------------------------------
# launchers
# --------------------------------------------------------------------------


def _same_window(a: Window, b: Window) -> bool:
    """Whether two window descriptions agree (edges to 1e-12 relative)."""
    return (
        a.log == b.log
        and a.wdtype == b.wdtype
        and a.nedges == b.nedges
        and math.isclose(a.sharpness, b.sharpness, rel_tol=1e-12)
        and all(
            math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
            for x, y in zip(a.edges_u, b.edges_u)
        )
    )


def _pow2_ceil(v: int) -> int:
    return 1 << max(0, int(v) - 1).bit_length()


def _full(shape):
    nd = len(shape)
    return pl.BlockSpec(tuple(shape), lambda *_: (0,) * nd)


def _tables(blocks, leaf_mask, sub):
    lc, leaf, _ = blocks.shape
    pad = jnp.zeros((lc, leaf, 1), blocks.dtype)
    tbl = jnp.concatenate([blocks, pad], -1)
    ctr, half = _subblock_boxes(blocks, leaf_mask, sub)
    return tbl, leaf_mask.astype(blocks.dtype), ctr, half


def _call(kernel, out_shape, in_arrays, out_spec, grid, st: _Static, name):
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=[_full(x.shape) for x in in_arrays],
        out_specs=out_spec,
        grid=grid,
        interpret=st.interpret,
        name=name,
        **pallas_backend_kwargs(
            "triton", interpret=st.interpret, num_warps=st.num_warps, num_stages=1
        ),
    )(*in_arrays)


def _combine(out):
    """Per-program ``(frac, ones)`` edge sums -> edge sums with exact integer parts.

    Returned as differences-ready totals: the caller forms ``G_b - G_(b+1)``,
    which is done on the two parts separately (``_bins``) so the large ones
    cancel exactly before the small fractions are added.
    """
    return jnp.stack([jnp.sum(out[:, 0], axis=0), jnp.sum(out[:, 1], axis=0)])


def _bins(g):
    """Bin counts ``G_b - G_(b+1)`` from the stacked ``(frac, ones)`` sums."""
    frac, ones = g[0], g[1]
    return (ones[:-1] - ones[1:]) + (frac[:-1] - frac[1:])


def _edge_sums(tbl, mask, ctr, half, near_a, near_b, weight, st: _Static):
    """``(frac, ones)`` edge sums over near and within-leaf pairs, ``(2, nedges)``."""
    nep = _pow2_ceil(st.win.nedges)
    q = int(near_a.shape[0])
    lc = int(tbl.shape[0])
    total = jnp.zeros((2, nep), tbl.dtype)
    if q:
        grid = (-(-q // st.per_prog),)
        out = _call(
            partial(_pairs_fwd_kernel, st=st, num_pairs=q, nep=nep),
            jax.ShapeDtypeStruct((grid[0], 2, nep), tbl.dtype),
            [tbl, mask, ctr, half, near_a, near_b, weight],
            pl.BlockSpec((1, 2, nep), lambda g: (g, 0, 0)),
            grid,
            st,
            "xi_near_pairs_fwd",
        )
        total = total + _combine(out)
    grid = (-(-lc // st.per_prog),)
    out = _call(
        partial(_self_fwd_kernel, st=st, num_leaves=lc, nep=nep),
        jax.ShapeDtypeStruct((grid[0], 2, nep), tbl.dtype),
        [tbl, mask, ctr, half],
        pl.BlockSpec((1, 2, nep), lambda g: (g, 0, 0)),
        grid,
        st,
        "xi_near_self_fwd",
    )
    return (total + _combine(out))[:, : st.win.nedges]


def _csr_directed(near_a, near_b, weight, num_leaves):
    """Directed near pairs grouped by target leaf: offsets, sources, weights."""
    live = weight != 0
    tgt = jnp.concatenate([near_a, near_b])
    src = jnp.concatenate([near_b, near_a])
    w = jnp.concatenate([weight, weight])
    key = jnp.where(jnp.concatenate([live, live]), tgt, num_leaves)
    order = jnp.argsort(key)
    key = key[order]
    offsets = jnp.searchsorted(
        key, jnp.arange(num_leaves + 1, dtype=key.dtype), side="left"
    ).astype(jnp.int32)
    return offsets, src[order].astype(jnp.int32), w[order]


def _grad_blocks(tbl, mask, ctr, half, near_a, near_b, weight, cg, st: _Static):
    lc = int(tbl.shape[0])
    k = st.leaf // st.sub
    offsets, src, w = _csr_directed(near_a, near_b, weight, lc)
    nep = _pow2_ceil(st.win.nedges)
    cgp = jnp.zeros((nep,), tbl.dtype).at[: st.win.nedges].set(cg)
    out = _call(
        partial(_bwd_kernel, st=st),
        jax.ShapeDtypeStruct((lc, k, st.sub, 4), tbl.dtype),
        [tbl, mask, ctr, half, offsets, src, w, cgp],
        pl.BlockSpec((1, 1, st.sub, 4), lambda lf, ua: (lf, ua, 0, 0)),
        (lc, k),
        st,
        "xi_near_bwd",
    )
    return out[..., :3].reshape(lc, st.leaf, 3)


def _pair_dots(tbl, mask, ctr, half, near_a, near_b, cg, st: _Static):
    q = int(near_a.shape[0])
    nep = _pow2_ceil(st.win.nedges)
    cgp = jnp.zeros((nep,), tbl.dtype).at[: st.win.nedges].set(cg)
    per = st.per_prog
    grid = (-(-q // per),)
    out = _call(
        partial(_pairdot_kernel, st=st, num_pairs=q),
        jax.ShapeDtypeStruct((grid[0] * per,), tbl.dtype),
        [tbl, mask, ctr, half, near_a, near_b, cgp],
        pl.BlockSpec((per,), lambda g: (g,)),
        grid,
        st,
        "xi_near_pairdot",
    )
    return out[:q]


@partial(jax.custom_vjp, nondiff_argnums=(5, 6))
def _fused(blocks, leaf_mask, near_a, near_b, weight, st: _Static, weight_grad: bool):
    tbl, mask, ctr, half = _tables(blocks, leaf_mask, st.sub)
    return _bins(_edge_sums(tbl, mask, ctr, half, near_a, near_b, weight, st))


def _fused_fwd(blocks, leaf_mask, near_a, near_b, weight, st, weight_grad):
    tbl, mask, ctr, half = _tables(blocks, leaf_mask, st.sub)
    g = _edge_sums(tbl, mask, ctr, half, near_a, near_b, weight, st)
    return _bins(g), (tbl, mask, ctr, half, near_a, near_b, weight)


def _fused_bwd(st, weight_grad, res, ct):
    tbl, mask, ctr, half, near_a, near_b, weight = res
    # counts_b = G_b - G_(b+1): the edge cotangent is ct_j - ct_(j-1)
    zero = jnp.zeros((1,), ct.dtype)
    cg = jnp.concatenate([ct, zero]) - jnp.concatenate([zero, ct])
    d_blocks = _grad_blocks(tbl, mask, ctr, half, near_a, near_b, weight, cg, st)
    d_weight = None
    if weight_grad:
        d_weight = _pair_dots(tbl, mask, ctr, half, near_a, near_b, cg, st)
    return d_blocks, None, None, None, d_weight


_fused.defvjp(_fused_fwd, _fused_bwd)


def fused_near_counts(
    blocks,
    leaf_mask,
    near_a,
    near_b,
    near_weight,
    edges,
    sharpness,
    *,
    log: bool,
    box: tuple[float, ...] | None,
    sub_block: int,
    window: Window | None = None,
    reach: float | None = None,
    window_dtype: str = "float64",
    local: bool = True,
    weight_grad: bool = False,
    pairs_per_program: int | None = None,
    num_warps: int | None = None,
    interpret: bool = False,
):
    """Soft counts of the near field: within-leaf plus near leaf pairs.

    Equals ``within + cross`` of the XLA near field of
    :func:`~yggdrax.applications.corrfunc.traced.traced_soft_pair_counts` with
    ``sub_block`` culling, to round-off in float64.

    Args:
        blocks: Leaf blocks ``(L, leaf, 3)``; differentiable.
        leaf_mask: Lane validity ``(L, leaf)``.
        near_a: Near pair target leaf rows ``(Q,)``, any value where dead.
        near_b: Near pair source leaf rows ``(Q,)``.
        near_weight: Per near pair weight ``(Q,)``; 0 marks a dead slot.
            Differentiable when ``weight_grad``.
        edges: Bin edges. Used when concrete; under ``jit`` they usually are
            not (``jnp.asarray`` inside the traced function), and ``window``
            then supplies them.
        sharpness: Window sharpness, likewise.
        window: Static window description from the planner
            (``TracedPairCountConfig.near_window``). Checked against concrete
            ``edges``/``sharpness``; required when they are traced.
        log: Log binning.
        box: Normalised periodic box, or None.
        sub_block: Sub-block width ``B`` (divides the leaf width, power of two).
        reach: Culling distance; ``None`` uses ``_window_reach``'s (every
            window below ``1e-15`` beyond it).
        window_dtype: ``"float64"`` or ``"float32"`` window arithmetic.
        local: Evaluate only the unsaturated gates.
        weight_grad: Return a cotangent for ``near_weight`` (smooth rule).
        pairs_per_program: Near pairs (or leaves) per forward program. ``None``:
            ``$YGGDRAX_XI_FUSED_PPP`` or 32 (a power of two).
        num_warps: Triton warps per program. ``None``:
            ``$YGGDRAX_XI_FUSED_WARPS`` or 1. (The environment overrides are
            prototype tuning knobs for the A100 sweep.)
        interpret: Pallas interpret mode (CPU).

    Returns:
        Soft counts per bin, ``(nbins,)``.
    """
    if pl is None:
        raise RuntimeError("jax.experimental.pallas is not available")
    leaf = int(blocks.shape[1])
    if leaf % sub_block or sub_block & (sub_block - 1):
        raise ValueError(
            f"sub_block {sub_block} must be a power of two dividing {leaf}"
        )
    try:
        win = make_window(
            edges, sharpness, log=log, window_dtype=window_dtype, local=local
        )
    except ValueError:
        if window is None:
            raise ValueError(
                "edges/sharpness are traced here: plan the config with "
                'near_kernel="pallas" so it carries the static window'
            ) from None
        win = window
    else:
        if window is not None and not _same_window(win, window):
            raise ValueError(
                "edges/sharpness differ from the ones the config was planned with"
            )
    if win.log != bool(log):
        raise ValueError("the planned window and log= disagree")
    if reach is None:
        e_last = math.exp(win.edges_u[-1]) if win.log else win.edges_u[-1]
        tail = float(np.log(1e15)) / win.sharpness
        reach = e_last * math.exp(tail) if win.log else e_last + tail
    if pairs_per_program is None:
        pairs_per_program = int(os.environ.get("YGGDRAX_XI_FUSED_PPP", 32))
    if num_warps is None:
        num_warps = int(os.environ.get("YGGDRAX_XI_FUSED_WARPS", 1))
    st = _Static(
        win=win,
        box=None if box is None else tuple(float(v) for v in box),
        leaf=leaf,
        sub=int(sub_block),
        reach2=float(reach) ** 2,
        per_prog=int(pairs_per_program),
        num_warps=int(num_warps),
        interpret=bool(interpret),
    )
    near_a = jnp.asarray(near_a, jnp.int32)
    near_b = jnp.asarray(near_b, jnp.int32)
    weight = jnp.asarray(near_weight, blocks.dtype)
    if not weight_grad:
        weight = lax.stop_gradient(weight)
    counts = _fused(blocks, leaf_mask, near_a, near_b, weight, st, bool(weight_grad))
    return jnp.asarray(counts)
