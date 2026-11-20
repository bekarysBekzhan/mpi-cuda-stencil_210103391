#!/usr/bin/env python3
"""
4-rank distributed 2D anisotropic reaction-diffusion solver (mpi4py + numba.cuda).
Launched by Cell 4:  mpirun -np 4 python3 distributed_cuda_solver.py <GITHUB_USERNAME>
"""
import os, sys, json, time, math, re, hashlib, subprocess
import numpy as np
from mpi4py import MPI
from numba import cuda, float64

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
GITHUB_USERNAME = sys.argv[1] if len(sys.argv) > 1 else ""
GLOBAL_N = 512                      # global interior cells per axis
NY = NX = 256                       # owned cells per rank
HP, WP = NY + 2, NX + 2             # padded local shape (258, 258)
SEG = NX                            # one halo segment (256 float64)
DX = DY = 1.0 / (GLOBAL_N + 1)      # 1/513
LAM = 0.15
TILE = 16
NSTEPS = 400
REPORT_EVERY = 100
CFL_FRACTION = 0.8                  # dt = 0.8 * dt_max
TAG_UP, TAG_DOWN, TAG_LEFT, TAG_RIGHT = 10, 11, 12, 13   # tag = direction of travel

# --------------------------------------------------------------------------
# Task 1: topology + hardware-bound seed
# --------------------------------------------------------------------------
def get_gpu_uuid() -> str:
    """Query active NVIDIA GPU UUID via nvidia-smi."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], encoding="utf-8")
    return out.strip().splitlines()[0].strip()


def derive_student_seed(github_user: str, gpu_uuid: str) -> int:
    """Deterministic 64-bit seed bound to GitHub handle and GPU UUID."""
    digest = hashlib.sha256(f"{github_user.strip()}::{gpu_uuid}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def init_distributed_context(github_username):
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 4, "run with mpirun -np 4"
    assert github_username.strip() and "REPLACE" not in github_username, \
        "pass your real GitHub handle as argv[1]"
    cart = comm.Create_cart(dims=[2, 2], periods=[False, False], reorder=False)
    rank = cart.Get_rank()
    row_rank, col_rank = cart.Get_coords(rank)
    nbr_up, nbr_down = cart.Shift(0, 1)      # axis 0 = rows
    nbr_left, nbr_right = cart.Shift(1, 1)   # axis 1 = columns
    cuda.select_device(0)
    gpu_uuid = get_gpu_uuid() if rank == 0 else None
    gpu_uuid = comm.bcast(gpu_uuid, root=0)       # tiny string, not a field array
    seed = derive_student_seed(github_username, gpu_uuid)
    return dict(cart=cart, rank=rank, coords=(row_rank, col_rank),
                nbr_up=nbr_up, nbr_down=nbr_down, nbr_left=nbr_left, nbr_right=nbr_right,
                gpu_uuid=gpu_uuid, seed=seed, github=github_username)


# --------------------------------------------------------------------------
# Task 2: seeded heterogeneous subdomain initialisation (rank-local only)
# --------------------------------------------------------------------------
def initialize_subdomains(ctx):
    r, c = ctx["coords"]
    rng = np.random.default_rng(ctx["seed"])
    a, b = rng.integers(1, 4, size=2)
    p1, p2 = rng.uniform(0.0, 1.0, size=2)
    centers = rng.uniform(0.2, 0.8, size=(3, 2))
    amps = rng.uniform(0.6, 1.4, size=3)
    src_c = rng.uniform(0.3, 0.7, size=2)

    gi = r * NY + np.arange(HP)                   # global row index 0..513
    gj = c * NX + np.arange(WP)
    Y, X = np.meshgrid(gi * DY, gj * DX, indexing="ij")

    kappa = 0.16 + 0.08 * np.sin(2 * np.pi * (a * X + p1)) * np.cos(2 * np.pi * (b * Y + p2))
    u0 = np.zeros((HP, WP))
    sig = 0.07
    for (cy, cx), amp in zip(centers, amps):
        u0 += amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sig ** 2))
    S = 0.02 * np.exp(-((X - src_c[1]) ** 2 + (Y - src_c[0]) ** 2) / (2 * 0.05 ** 2))

    # Dirichlet u=0 on outer physical edges
    if ctx["nbr_up"] == MPI.PROC_NULL:
        u0[0, :] = 0.0
    if ctx["nbr_down"] == MPI.PROC_NULL:
        u0[-1, :] = 0.0
    if ctx["nbr_left"] == MPI.PROC_NULL:
        u0[:, 0] = 0.0
    if ctx["nbr_right"] == MPI.PROC_NULL:
        u0[:, -1] = 0.0
    return u0.astype(np.float64), kappa.astype(np.float64), S.astype(np.float64)


# --------------------------------------------------------------------------
# Task 3: pack / unpack kernels
# --------------------------------------------------------------------------
@cuda.jit
def pack_halos_kernel(u, sbuf):
    k = cuda.grid(1)
    if k < SEG:
        sbuf[k] = u[1, 1 + k]
        sbuf[SEG + k] = u[NY, 1 + k]
        sbuf[2 * SEG + k] = u[1 + k, 1]
        sbuf[3 * SEG + k] = u[1 + k, NX]


@cuda.jit
def unpack_halos_kernel(u, rbuf):
    k = cuda.grid(1)
    if k < SEG:
        u[0, 1 + k] = rbuf[k]
        u[NY + 1, 1 + k] = rbuf[SEG + k]
        u[1 + k, 0] = rbuf[2 * SEG + k]
        u[1 + k, NX + 1] = rbuf[3 * SEG + k]


# --------------------------------------------------------------------------
# Task 4: 16x16 block, 18x18 shared tile, bounding-box (inclusive) stencil
# --------------------------------------------------------------------------
@cuda.jit
def tiled_stencil_kernel(u_in, u_out, kappa, src, dt, inv_dx2, inv_dy2, lam,
                         r_start, r_end, c_start, c_end):
    smem = cuda.shared.array(shape=(18, 18), dtype=float64)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    i = r_start + cuda.blockIdx.y * TILE + ty
    j = c_start + cuda.blockIdx.x * TILE + tx
    ok = (i <= r_end) and (j <= c_end)

    # centre
    if (i <= r_end + 1) and (j <= c_end + 1):
        smem[ty + 1, tx + 1] = u_in[i, j]
    # 1-cell halo apron
    if ok and ty == 0:
        smem[0, tx + 1] = u_in[i - 1, j]
    if ok and ty == TILE - 1:
        smem[TILE + 1, tx + 1] = u_in[i + 1, j]
    if ok and tx == 0:
        smem[ty + 1, 0] = u_in[i, j - 1]
    if ok and tx == TILE - 1:
        smem[ty + 1, TILE + 1] = u_in[i, j + 1]

    cuda.syncthreads()

    if ok:
        uc = smem[ty + 1, tx + 1]
        un = smem[ty, tx + 1]
        us = smem[ty + 2, tx + 1]
        uw = smem[ty + 1, tx]
        ue = smem[ty + 1, tx + 2]
        kc = kappa[i, j]
        k_s = 0.5 * (kappa[i + 1, j] + kc)
        k_n = 0.5 * (kc + kappa[i - 1, j])
        k_e = 0.5 * (kappa[i, j + 1] + kc)
        k_w = 0.5 * (kc + kappa[i, j - 1])
        diff = (k_s * (us - uc) - k_n * (uc - un)) * inv_dx2 \
             + (k_e * (ue - uc) - k_w * (uc - uw)) * inv_dy2
        u_out[i, j] = uc + dt * (diff - lam * uc * uc * uc + src[i, j])


# --------------------------------------------------------------------------
# Workspace
# --------------------------------------------------------------------------
class Workspace:
    def __init__(self, kappa, S, dt):
        self.sb = cuda.stream()
        self.si = cuda.stream()
        self.d_kappa = cuda.to_device(kappa)
        self.d_S = cuda.to_device(S)
        self.d_send = cuda.device_array(4 * SEG, np.float64)
        self.d_recv = cuda.device_array(4 * SEG, np.float64)
        self.h_send = cuda.pinned_array(4 * SEG, np.float64)
        self.h_recv = cuda.pinned_array(4 * SEG, np.float64)
        self.h_send[:] = 0.0
        self.h_recv[:] = 0.0
        self.dt = float(dt)
        self.inv_dx2 = 1.0 / DX ** 2
        self.inv_dy2 = 1.0 / DY ** 2


def launch_stencil(ws, stream, u_in, u_out, r0, r1, c0, c1):
    grid = ((c1 - c0) // TILE + 1, (r1 - r0) // TILE + 1)
    tiled_stencil_kernel[grid, (TILE, TILE), stream](
        u_in, u_out, ws.d_kappa, ws.d_S, ws.dt, ws.inv_dx2, ws.inv_dy2, LAM, r0, r1, c0, c1)


def launch_rings(ws, stream, u_in, u_out):
    launch_stencil(ws, stream, u_in, u_out, 1, 1, 1, NX)
    launch_stencil(ws, stream, u_in, u_out, NY, NY, 1, NX)
    launch_stencil(ws, stream, u_in, u_out, 2, NY - 1, 1, 1)
    launch_stencil(ws, stream, u_in, u_out, 2, NY - 1, NX, NX)


def exchange_halos_async(ctx, ws, d_u):
    cart = ctx["cart"]
    pack_halos_kernel[(GRID := (SEG + 127) // 128), 128, ws.sb](d_u, ws.d_send)
    ws.d_send.copy_to_host(ws.h_send, stream=ws.sb)
    ws.sb.synchronize()
    hs, hr = ws.h_send, ws.h_recv
    reqs = [
        cart.Irecv(hr[0:SEG],           source=ctx["nbr_up"],    tag=TAG_DOWN),
        cart.Irecv(hr[SEG:2 * SEG],     source=ctx["nbr_down"],  tag=TAG_UP),
        cart.Irecv(hr[2 * SEG:3 * SEG], source=ctx["nbr_left"],  tag=TAG_RIGHT),
        cart.Irecv(hr[3 * SEG:4 * SEG], source=ctx["nbr_right"], tag=TAG_LEFT),
        cart.Isend(hs[0:SEG],           dest=ctx["nbr_up"],      tag=TAG_UP),
        cart.Isend(hs[SEG:2 * SEG],     dest=ctx["nbr_down"],    tag=TAG_DOWN),
        cart.Isend(hs[2 * SEG:3 * SEG], dest=ctx["nbr_left"],    tag=TAG_LEFT),
        cart.Isend(hs[3 * SEG:4 * SEG], dest=ctx["nbr_right"],   tag=TAG_RIGHT),
    ]
    return reqs


def finish_halos(ws, reqs, d_u):
    MPI.Request.Waitall(reqs)
    ws.d_recv.copy_to_device(ws.h_recv, stream=ws.sb)
    unpack_halos_kernel[(SEG + 127) // 128, 128, ws.sb](d_u, ws.d_recv)


def step_overlapped(ctx, ws, u_in, u_out):
    reqs = exchange_halos_async(ctx, ws, u_in)
    launch_stencil(ws, ws.si, u_in, u_out, 2, NY - 1, 2, NX - 1)
    finish_halos(ws, reqs, u_in)
    launch_rings(ws, ws.sb, u_in, u_out)
    ws.sb.synchronize()
    ws.si.synchronize()


def step_serialized(ctx, ws, u_in, u_out):
    reqs = exchange_halos_async(ctx, ws, u_in)
    finish_halos(ws, reqs, u_in)
    launch_stencil(ws, ws.sb, u_in, u_out, 2, NY - 1, 2, NX - 1)
    launch_rings(ws, ws.sb, u_in, u_out)
    ws.sb.synchronize()


# --------------------------------------------------------------------------
# Task 5: reductions, PTX audit, benchmark, manifest
# --------------------------------------------------------------------------
def global_reductions(ctx, d_new, d_old):
    new, old = d_new.copy_to_host(), d_old.copy_to_host()
    on, oo = new[1:NY + 1, 1:NX + 1], old[1:NY + 1, 1:NX + 1]
    loc = np.array([on.sum() * DX * DY, ((on - oo) ** 2).sum()], dtype=np.float64)
    glob = np.zeros(2, dtype=np.float64)
    ctx["cart"].Allreduce(loc, glob, op=MPI.SUM)
    return float(glob[0]), float(math.sqrt(glob[1]))


def run_numerics(ctx, ws, u0, mode):
    step = step_overlapped if mode == "overlapped" else step_serialized
    u_in, u_out = cuda.to_device(u0), cuda.to_device(u0)
    trace = []
    E, _ = global_reductions(ctx, u_in, u_in)
    trace.append(dict(step=0, energy=E, l2_residual=0.0))
    for s in range(1, NSTEPS + 1):
        step(ctx, ws, u_in, u_out)
        u_in, u_out = u_out, u_in
        if s % REPORT_EVERY == 0:
            E, R = global_reductions(ctx, u_in, u_out)
            trace.append(dict(step=s, energy=E, l2_residual=R))
    return u_in.copy_to_host(), trace


def run_timed(ctx, ws, u0, mode, nsteps):
    step = step_overlapped if mode == "overlapped" else step_serialized
    u_in, u_out = cuda.to_device(u0), cuda.to_device(u0)
    ctx["cart"].Barrier()
    ev0, ev1 = cuda.event(), cuda.event()
    ev0.record(ws.sb)
    t0 = time.perf_counter()
    for _ in range(nsteps):
        step(ctx, ws, u_in, u_out)
        u_in, u_out = u_out, u_in
    ev1.record(ws.sb)
    ev1.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1e3
    return wall_ms, cuda.event_elapsed_time(ev0, ev1)


def max_over_ranks(ctx, x):
    out = np.zeros(1)
    ctx["cart"].Allreduce(np.array([x], dtype=np.float64), out, op=MPI.MAX)
    return float(out[0])


def ptx_audit():
    asm = "\n".join(tiled_stencil_kernel.inspect_asm().values())
    return {
        "st.shared.f64": len(re.findall(r"st\.shared(?:\.v\d)?\.f64", asm)),
        "ld.shared.f64": len(re.findall(r"ld\.shared(?:\.v\d)?\.f64", asm)),
        "bar.sync": len(re.findall(r"bar\.sync", asm)),
        "st.shared_total": len(re.findall(r"st\.shared", asm)),
        "ld.shared_total": len(re.findall(r"ld\.shared", asm)),
    }


def run_solver(ctx, u0, kappa, S):
    rank = ctx["rank"]
    kappa_max = max_over_ranks(ctx, float(kappa[1:-1, 1:-1].max()))
    dt_max = DX ** 2 / (4.0 * kappa_max)
    dt = CFL_FRACTION * dt_max
    ws = Workspace(kappa, S, dt)

    for mode in ("serialized", "overlapped"):
        run_timed(ctx, ws, u0, mode, 3)

    final_s, trace_s = run_numerics(ctx, ws, u0, "serialized")
    final_o, trace_o = run_numerics(ctx, ws, u0, "overlapped")
    max_diff = max_over_ranks(ctx, float(np.abs(final_s - final_o).max()))
    assert max_diff < 1e-12, f"serialized vs overlapped mismatch: {max_diff}"

    best = {}
    for mode in ("serialized", "overlapped"):
        runs = [run_timed(ctx, ws, u0, mode, NSTEPS) for _ in range(3)]
        wall = min(r[0] for r in runs)
        ev = min(r[1] for r in runs)
        best[mode] = (max_over_ranks(ctx, wall), max_over_ranks(ctx, ev))

    ptx = ptx_audit()
    assert ptx["st.shared_total"] > 0 and ptx["ld.shared_total"] > 0 and ptx["bar.sync"] > 0, \
        "PTX audit failed"

    manifest = dict(
        github_username=ctx["github"], gpu_uuid=ctx["gpu_uuid"], instance_seed=ctx["seed"],
        mpi_size=4, process_grid=[2, 2], local_padded_shape=[HP, WP],
        grid_global=[GLOBAL_N, GLOBAL_N], dx=DX, lam=LAM,
        kappa_max=kappa_max, dt_max=dt_max, dt=dt, cfl_fraction=CFL_FRACTION, steps=NSTEPS,
        energy_trace_serialized=trace_s, energy_trace_overlapped=trace_o,
        max_abs_diff_serialized_vs_overlapped=max_diff,
        timings=dict(serialized_ms=best["serialized"][0],
                     overlapped_ms=best["overlapped"][0],
                     serialized_cuda_event_ms=best["serialized"][1],
                     overlapped_cuda_event_ms=best["overlapped"][1],
                     overlap_gain_pct=100.0 * (best["serialized"][0] - best["overlapped"][0])
                                      / best["serialized"][0]),
        ptx_counts=ptx, field_gather_calls=0,
    )
    if rank == 0:
        with open("submission_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        print("=" * 60, "TELEMETRY (paste into Q1-Q6)", "=" * 60)
        print(json.dumps(manifest, indent=2))
    return manifest


def main():
    ctx = init_distributed_context(GITHUB_USERNAME)
    u0, kappa, S = initialize_subdomains(ctx)
    assert u0.shape == (HP, WP)
    run_solver(ctx, u0, kappa, S)


if __name__ == "__main__":
    main()
