# Paper v2 single-GPU run list

One command on the group's shared A100 server produces every single-GPU number
that Yggdrax I v2 quotes:

- at **one jax version**, 0.11.2, the version CI pins;
- on **one hardware type**;
- from **one commit**;
- each JSON stamped with the **same provenance record**.

This is the referee's "single re-run instead of mixed jax versions and
hardware". The driver is `bench/paper_v2_runlist.py`. Multi-node scaling (C3,
HoreKa/JUWELS) is separate: see `bench/slurm/README.md`. The v1 list
`bench/paper_runlist.sh` is superseded.

## Commands, in order

Run them on the A100 server, from a checkout of the paper branch
(`paper/differentiable-applications`), at its repository root.

**0. The code.** The paper branch has every bench the list runs, B2 (#122) and
B4 (#127) included, so all rows run at one commit.

```bash
git fetch origin && git checkout paper/differentiable-applications && git pull
```

**1. The environment, once (~10 min).** This is the C3 environment, jax 0.11.2
with the CUDA 12 pip wheels, so only the NVIDIA driver comes from the system
(≥ 525; ≥ 575 avoids PTX-JIT fallbacks). It needs a Python 3.12.

```bash
bash bench/slurm/env/build_env.sh generic ~/envs/yggdrax-jax0112
```

If the server has no `python3.12`, use one from micromamba:

```bash
micromamba create -y -n py312 python=3.12 && PYTHON=$(micromamba run -n py312 which python) bash bench/slurm/env/build_env.sh generic ~/envs/yggdrax-jax0112
```

**2. The run list's extras and the baselines, once (~5 min).**

- autocvd and matplotlib are required.
- jaxkd, JZ-Tree, KeOps and TreeCorr are optional. Each installs on its own.
- The script ends by printing which baselines import.

```bash
bash bench/slurm/env/install_paper_v2_extras.sh ~/envs/yggdrax-jax0112
```

**3. Activate it** in every shell that runs the list.

```bash
source ~/envs/yggdrax-jax0112/bin/activate
```

**4. Look at the rows (instant).** This prints every row's command, walk and
estimated time.

```bash
python bench/paper_v2_runlist.py --list
```

**5. GPU smoke (~10 min, then ~3 min once KeOps has cached its kernels).** Every
row runs at tiny N on the GPU, with the same GPU picks, provenance and
exactness checks as the real run. Outputs go to
`~/yggdrax-paper-v2-runlist-smoke-gpu`. Go on only if it ends with `all
finished rows share jax 0.11.2, ...`.

```bash
python bench/paper_v2_runlist.py --smoke
```

**6. The run (~9 h on one A100; rough, see the table).** Run it inside tmux or
screen. Outputs go to `~/yggdrax-paper-v2-runlist`, or `$WORKSPACE/...` if
`WORKSPACE` is set.

```bash
python bench/paper_v2_runlist.py 2>&1 | tee -a ~/yggdrax-paper-v2-runlist.log
```

**7. Resume, and the optional rows.** Run the same command again to continue:
rows that finished are skipped, and failed or skipped rows run again. The C2
rows on 2 and 4 GPUs, the native-ragged check and the four C4 rows (2 GPUs
each) wait at most 10 min for free cards and are skipped otherwise. Rerun them
when the cards are idle:

```bash
python bench/paper_v2_runlist.py --rows '^c[24]_' --optional-gpu-wait 3600
```

**8. Check the summary.** A finished campaign prints and writes
`$OUT/summary.json`, with status, wall time, jax, device and commit per row.
Exit codes:

| code | meaning |
|---|---|
| 0 | all rows finished, one jax, one device, one commit |
| 1 | a row failed: its log is `$OUT/logs/<tag>.log` |
| 2 | the preflight refused to start |
| 4 | the rows disagree on jax, device or commit |

Copy `$OUT` back as one directory. "Where the paper reads it" below says which
file feeds which section.

## What a run does

- **Preflight.** Checks that jax is 0.11.2 (`--expect-jax`), that `yggdrax` is
  imported from this checkout, that the backend is the GPU and that the
  worktree is clean. `--smoke` and `--allow-dirty` only warn about a dirty
  tree.
- **Campaign record.** The first run writes `$OUT/campaign.json` (commit, jax,
  device, host), `pip-freeze.txt` and `nvidia-smi.json`. A later run from
  another commit or jax refuses to continue that `$OUT`. Use a new `--out`, or
  pass `--allow-new-commit`, which records each row's commit and turns the
  check into a warning.
- **GPU per row (org rule).** Right before each GPU row, the driver calls
  `autocvd(num_gpus=<row>, least_used=False)`, which waits until that many
  cards are idle. It then passes the bench `--gpu-select free` as well. The
  driver never imports JAX, so it holds no card between rows. If you export
  `CUDA_VISIBLE_DEVICES` yourself, autocvd is skipped and the rows use those
  cards.
- **Rows** follow the `bench/slurm/` convention:
  - outputs go to `$OUT/cases/<tag>/` and the log to `$OUT/logs/<tag>.log`;
  - on success, the driver writes `$OUT/rows/<tag>.json` (command, wall time,
    provenance);
  - on failure, it writes `$OUT/rows/<tag>.failed`, and the next run retries
    the row.

  `--rows REGEX` and `--skip-rows REGEX` select rows. `--stop-on-failure` stops
  at the first failure; by default the list carries on.
- **Provenance in every JSON.** Each JSON object a row writes gets a top-level
  `"runlist"` block with:
  - tag, arm and walk/backend;
  - jax and jaxlib versions, backend and device kind;
  - the cards' index, name, UUID, driver, memory and utilisation at the start;
  - `CUDA_VISIBLE_DEVICES`, `XLA_FLAGS` and the row's extra environment;
  - commit, branch and dirty flag;
  - the exact command, start time and wall time.

  The benches' own metadata blocks stay as they were.
- **Environment of every row.** `XLA_PYTHON_CLIENT_PREALLOCATE=false`, so
  `peak_bytes_in_use` is the working set and other users keep their memory.
  Multi-GPU rows also get
  `--xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl=false`, as in
  `bench/slurm/stats_scaling_common.sh`.

## The rows

The times are rough per-row estimates for one A100-40GB. They are guesses from
the CPU runs and the 2026-11-07 A1 run, not measurements, so treat the total
as "overnight". "Smoke" is the measured CPU smoke time on an M-series laptop.

| tag | arm | what | est. GPU | smoke (CPU) |
|---|---|---|---|---|
| `a1_scaling_fast` | A1 | build + traversal on the fast path (flat + Pallas walk), N = 2^11–2^26 (every power of two). A1 shows the fast path only: the legacy adaptive builds (radix/octree/kdtree + eager dual walk) and their row `a1_scaling` are gone | 45 min | 41 s |
| `a1_autodiff_overhead` | A1 | kNN value vs value+grad, N = 1e3–1e6 | 5 min | 3 s |
| `a5_gradient_accuracy` | A5 | gradient vs exact O(N²) autodiff, N = 4000, 16000, 24000; 64000 does not fit on 40 GB | 3 h | 57 s |
| `a5_switch_rates` | A5 | MAC switch jumps along GD/HMC paths, N = 16000 | 30 min | 103 s |
| `a5_switch_rates_n1000` | A5 | the same at N = 1000, where most steps change no leaf (isolates the acceptance switches) | 10 min | 103 s |
| `a5_hmc_energy` | A5 | leapfrog \|ΔH\| per rule, N = 8000 | 30 min | 50 s |
| `b1_knn_cdf_open` | B1 | kNN-CDF fwd + value+grad, N = 1e3–1e7, brute force to 1e5 | 20 min | 9 s |
| `b1_knn_cdf_periodic` | B1 | the same, periodic unit box | 30 min | 21 s |
| `b2_xi_box` | B2 | periodic ξ, traced (XLA, fused f64/f32) vs distributed vs TreeCorr vs Corrfunc | 30 min | 32 s |
| `b2_acceptance_rules` | B2 | window ε vs geometric θ at matched accuracy | 15 min | 286 s |
| `b3_forecast` | B3 | point-process Fisher forecast + recovery, N = 32768 (GPU command of `docs/point_process.md`) | 60 min | 117 s |
| `b4_positions_1e6` | B4 | move N = 1e6 particles until ξ and kNN-CDF match a Thomas target, 600 L-BFGS steps (step cap 0.25 l), + gradient check | 50 min (guess) | 111 s |
| `b4_positions_7e6` | B4 | the same at N = 7e6, 100 steps (cost per step); 1e7 does not fit float64 on 40 GB | 50 min (guess) | 44 s |
| `c2_grad_memory_g1` | C2 | distributed ξ/kNN forward vs value+grad memory and time, N = 2^20, 1 GPU | 10 min | 56 s |
| `c2_grad_memory_g2` | C2 | the same on 2 GPUs (optional) | 10 min | 76 s |
| `c2_grad_memory_g4` | C2 | the same on 4 GPUs (optional) | 10 min | 88 s |
| `c2_native_ragged_check` | C2 | `YGGDRAX_CHECK_UPSTREAM_RAGGED_FIX=1` test, ≥ 2 GPUs (optional, GPU only) | 3 min | skipped |
| `c4_walk_plan_xi` | C4 | streamed walk, ξ: XLA plan per device at 6.7e7 per device (2048³ on 128 GPUs), K = 64, 128, 256, compile only, 2 GPUs (optional) | 15 min | 21 s |
| `c4_walk_plan_knn` | C4 | kNN (`knn_search="fast"`: each pass on `masked_knn`, no walk, so one plan) at the same size, compile only, 2 GPUs (optional) | 15 min | 28 s |
| `c4_walk_run_xi` | C4 | ξ forward and value+grad at that size on 2 GPUs: time, runtime peak, K = 256 vs 128 (optional) | 30 min | 23 s |
| `c4_walk_run_knn` | C4 | kNN forward (fast search) at that size on 2 GPUs (optional) | 30 min | 20 s |
| `base_knn_open` | baseline | kNN forward: yggdrax vs jaxkd, jaxkd-cuda, JZ-Tree, cKDTree; N = 1e4–3e7, k = 8, 32 | 30 min | 3 s |
| `base_knn_periodic` | baseline | the same in a periodic box (yggdrax, JZ-Tree, cKDTree) | 30 min | 8 s |
| `base_kernel_sums_uniform` | baseline | soft pair counts: yggdrax traced vs KeOps vs dense JAX, N = 1e4–1e6 | 25 min | 26 s |
| `base_kernel_sums_clustered` | baseline | the same on a clustered catalogue | 25 min | 32 s |

The whole CPU smoke takes about 20 min on the laptop (compile-bound; most rows spend their time in XLA compilation, not in the sizes).

### Where the paper reads it

| tag | file under `$OUT/cases/<tag>/` | paper |
|---|---|---|
| `a1_scaling_fast` | `scaling_fast.json` | §2/§3 scaling, fig_scaling (`results/differentiability/`) |
| `a1_autodiff_overhead` | `autodiff_overhead.json` | §3 autodiff ratios |
| `a5_*` | `<name>.json` + `.png` | §3 gradient accuracy, switch rates, HMC (`bench/differentiability/results/`) |
| `b1_*` | `knn_cdf_{open,periodic}.json` | §5 kNN-CDF showcase |
| `b2_*` | `xi_box.json`, `acceptance_rules.json` | §5 ξ showcase |
| `b3_forecast` | `results.json` + 4 figures | §5 end-to-end forecast |
| `b4_*` | `positions_1e{6,7}.json` + `.npz` + `.png` | §5 matching positions to ξ and kNN-CDF (B4) |
| `c2_*` | `grad_memory_g{1,2,4}.json`, `junit.xml` | §4 gradient memory, the native-exchange check |
| `c4_*` | `walk_plan_{xi,knn}.json`, `walk_run_{xi,knn}.json` | §4 flagship sizing (C4): whether 2048³ fits on 128 A100s |
| `base_*` | `knn_forward_*.json`, `kernel_sums_*.json` | §4 baselines |

## A5 rows

`a5_gradient_accuracy` ran at N = 4000, 16000, 64000 until the 2026-11-25
campaign, where 64000 ran out of memory: the value+grad of the smooth-band
geometric setting (θ = 0.2, β = 2) asks for one 62 GiB block there. The
hard settings (β = 1) are small (under 1.5 GiB of XLA buffers even at 64000);
the β = 2 band is the cost. Measured on an A100-40GB at memory fraction 0.95
(limit 37.5 GiB), that block is

| N | θ = 0.2, β = 2 value+grad block | all 24 settings |
|---|---|---|
| 24000 | 18.1 GiB | fit, peak 18.1 GiB (100 min, compile-bound) |
| 28000 | 26.0 GiB | not run (same capacity as 32000) |
| 32000 | 26.1 GiB | out of memory on an otherwise empty card |
| 40000 | 34.7 GiB | out of memory |
| 64000 | 62.1 GiB | out of memory |

so the row now ends at 24000, the largest size whose every setting fits.
The row still needs `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` and, unlike the
other rows, `XLA_PYTHON_CLIENT_PREALLOCATE=true`. The sizes above were measured
with N = 24000 alone in the process; the row runs 4000 and 16000 first, and
JAX's allocator keeps the memory it took for them. Without preallocation that
pool grows region by region, and the 18.1 GiB block must be one contiguous
allocation: the full row at 0.95 held 22.5 GB in regions left by N = 16000 and
ran out of memory at θ = 0.2, β = 2, N = 24000 (2026-12-19, an otherwise idle
card; the allocator map showed the pool almost all free). A shorter check, θ =
0.2 alone at 16000 then 24000, had passed at 0.95 (2026-12-03): fewer settings
leave fewer regions. With one preallocated 37.5 GiB pool the freed blocks
coalesce, and N = 16000 then 24000 (θ = 0.2 and ε = 0.1, hard and smooth)
passes; the 16000 rows are bit-identical to the non-preallocated run. The card
is the row's alone, so the reservation costs nothing.

## C4 rows

These check, on real cards, the per-device memory plans that size the flagship
(#129). By XLA's CPU plan, at 6.7e7 particles per device (2048³ on 128
devices) and K = 128 sub-walks, the per-device temp is 16.7 GB for ξ forward,
30.9 GB for ξ value+grad, 29.6 GB for kNN forward and 50.4 GB for kNN
value+grad. The CPU plan uses the `buf` exchange, whose all-gathers the GPU's
native exchange does not have, so the GPU numbers should come in lower.

- **Plan rows** compile only, on 2 GPUs. They give the GPU's own plan, with the
  native exchange, for K = 64, 128 and 256. They say whether kNN value+grad
  fits on a 40 GB card after all. If it does not, the flagship needs about
  170 GPUs for kNN value+grad, or a smaller box.
- **Run rows** run ξ (forward and value+grad) and kNN (forward) on 2 GPUs. The
  capacities are sized for 128 devices. The points fill a periodic box of side
  `(2/128)^(1/3)`, so each card holds one flagship domain at the flagship
  density, and the walk sees the flagship's pairs (`walk_stream.py`,
  `run_box`). Each row records:
  - the time per call;
  - `runtime_peak_bytes`, the allocator's peak, to set against the plan. It is
    the process's running maximum, so the clean number is the first mode at
    K = 128;
  - K = 256 against K = 128: the cost of more sub-walks at this size (CPU, at
    small N: +30 to 100 %) and their agreement (`max_rel_dev`, float32
    summation order only).

  Both run rows set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`, since JAX's default
  75 % would refuse a 30 GB plan on a 40 GB card.

What the rows cannot show: the native exchange among 128 devices, and the
halo and summary traffic of a full mesh. Those come from the HoreKa `ceiling`
runs (`bench/slurm/README.md`).

## Competitor baselines

Both benches check exactness **before** timing, at every size. An arm that
disagrees with the exact reference is recorded with its error and **not
timed** at that size. Each arm stops at the size where it runs out of memory,
or where one call exceeds `--time-budget-s` (120 s by default); the other arms
go on. A missing package records `"available": false` with the reason, and
the row still succeeds.

**kNN forward** (`bench/baselines/knn_forward.py`). The time is one search from
positions, tree build included, at matched N, Q = N (independent uniform
queries, so no self-match conventions), k and dtype (float32).

- **yggdrax**: `yggdrax.fast_knn`, the search B1's kNN-CDF uses
  (`knn_cdf(..., backend="fast")`): the data in Morton
  count buckets that never cross the parent cell of their adaptive cell leaf,
  under a Morton-prefix radix structure; separate queries in their own blocks.
  One Pallas program per query block merges a window of Morton-neighbour data
  leaves, then walks the tree in pre-order, entering a node when any lane's
  k-th ball reaches its box. Per-lane top-k in registers (replace-the-worst,
  or a sorted list for k > 16). Periodic boxes by minimum
  image in the kernel. Exact by construction; its one static size (the bucket
  counts) is counted in the first, untimed call per size. The traced KD-tree
  walk (`query_neighbors(backend="tree")`, the CPU design) is no longer an arm.
- **jaxkd** 0.1.2: pure JAX. It breaks under `jax_enable_x64`: its `lax.cond`
  branches mix float32 and float64. The bench therefore traces it inside
  `jax.enable_x64(False)`, which is harmless for float32 inputs. jaxkd has no
  periodic boundaries.
- **jaxkd-cuda**: its CUDA extension. It is not pinned (CMake + nvcc build),
  and the arm skips without it.
- **JZ-Tree** 1.1.0 + `jztree-cu12`: `jztree.knn.knn(part, k, boxsize=,
  part_query=)`. CUDA only, so it skips on CPU.
- **cKDTree** on the host, all cores: context only.

The reference is a float64 cKDTree on the same rounded positions, for 2048 of
the queries. An arm must match the sorted distances to 1e-4 relative (float32)
and the neighbour sets on ≥ 99 % of the checked queries. Forward only: none of
the baselines differentiates.

**Kernel sums against KeOps** (`bench/baselines/kernel_sums.py`). SVGD left the
paper (D1), but KeOps still fits the v2 story. The soft pair counts behind ξ,
`C_k = Σ_{i<j} w_k(r_ij)`, *are* kernel sums. "Why not brute-force them exactly
on the GPU with KeOps?" is the obvious referee question for B2 (it was M8 for
SVGD).

The bench times forward and value+grad of `L = Σ c_k C_k`:

- **yggdrax**: `traced_soft_pair_counts`, window rule ε = 1e-6, with the tree
  rebuilt inside the differentiated function.
- **KeOps**: `pykeops.numpy`. The forward is one (N, K+1) reduction of the
  logistic gates. The gradient is the closed form `Σ_j (s/r²) Σ_m a_m g_m(1-g_m)
  (x_i - x_j)`: the numpy binding has no autodiff, and its torch binding would
  bring a second CUDA stack.
- **dense**: the pure-JAX blocked brute force of the A5 benches, with autodiff.

The radial bins span 0.25–4 mean spacings, so the tree's work per particle is
fixed while the brute forces grow as N². On CPU (N = 1000, 2000), KeOps agrees
with dense JAX autodiff to 1e-11 in the counts and 3e-15 in the gradient, and
the tree to 2e-10 and 7e-9.

## B2 rows

The B2 benches (`bench/corrfunc/xi_box.py`, `acceptance_rules.py`) came in with
#122. B2 owner: check the GPU sizes in the two rows (`_rows()` in the driver).
The CPU reference results are in `bench/corrfunc/results/xi_box_cpu.json` and
`acceptance_rules_*_cpu.json`.

`b2_xi_box` also times the fused Pallas near field
(`plan_traced_pair_counts(near_kernel="pallas")`, arms `traced_pallas` and
`traced_pallas_f32`), and `--stage-split` records the tree build, block
gather and sub-block cull of the XLA arm separately. The fused rows record
`dd_rel_diff_vs_traced`, their difference from the XLA arm.

## B4 rows

The B4 bench (`bench/positions/optimise.py`) came in with #127.
The box grows with N at fixed density (L = 3.2 at 1e6, 6.2 at 7e6). The 7e6
row runs 100 steps only: it measures the cost per step and memory, not
convergence. It was 1e7 until the 2026-11-24 shakedown: in float64 the fresh
statistics alone need 38 GiB there (the traced-ξ near and sub-block lists are
sized at 2^28 pairs), so it cannot fit an A100-40GB. A 20-step run peaked at
18.6 GiB at 5e6 and 25.7 GiB at 7e6 (memory fraction 0.95), leaving headroom
for the re-plans of a 100-step run.

Both rows use L-BFGS with every particle's step capped at 0.25 l (the bench
default since #127). On the CPU comparison at N = 3e4
(`bench/positions/results/optimiser_comparison/`) it reaches a loss of 1e-3
in half the loss-and-gradient evaluations Adam needs and ends below the
independent-realisation level, where Adam levels off. A step costs about 1.3
evaluations (the line search's), so expect about 1.3x the time per step of an
Adam step.

## Locally (CPU)

```bash
python bench/paper_v2_runlist.py --smoke --platform cpu --out /tmp/rl-smoke
```

On CPU, the GPU-only rows (`c2_native_ragged_check`) and arms (JZ-Tree,
jaxkd-cuda) skip themselves. The multi-device C2 rows run on fake CPU devices.
KeOps on macOS needs OpenMP linked by hand:

```bash
CXXFLAGS="-L$CONDA_PREFIX/lib -lomp -Wl,-rpath,$CONDA_PREFIX/lib" python bench/paper_v2_runlist.py --smoke --platform cpu --out /tmp/rl-smoke
```

## Troubleshooting

- **A row seems to hang at `autocvd free xN ...`.** It is waiting for idle
  cards, which is the rule. `nvidia-smi` shows who is using them.
- **KeOps: "CUDA libraries not found ... Switching to CPU only".** Point it at
  the toolkit (`export CUDA_PATH=/usr/local/cuda`) and remove
  `~/.cache/keops*`.
- **JZ-Tree import error about the CUDA major version.** jztree checks that
  `jax-cuda12-plugin` matches `jztree-cu12`; both are CUDA 12 in the lock.
  `JZTREE_SKIP_JAX_CUDA_CHECK=1` bypasses the check, and the bench's exactness
  check still guards the result.
- **A size runs out of memory.** This is recorded in that JSON as
  `sweep.stopped_early`; the smaller sizes are kept and the row succeeds.
