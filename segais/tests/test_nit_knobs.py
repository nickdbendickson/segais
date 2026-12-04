"""Unit tests for the NIT Froude cap knob.

Against the public nit_step(..., froude_max=) reference API and the compiled
nit_step_cpu, face_rule="slope", friction="compound". The depth-dependent n
knob was dropped (it lowered CSI on every grid tested), so only the cap is here.
"""
from __future__ import annotations

import numpy as np
from segais.kernel.engine_nit_ref import nit_step
from segais.kernel.nit_backend import nit_step_cpu
from segais.kernel.nit_tables import build_tables

G = 9.81


def _flat(nx=20, ny=10, dx=10.0, r=4, z=0.0):
    dem = np.full((ny * r, nx * r), z)
    return build_tables(dem, r, dx / r), dx


def test_lake_at_rest_holds_with_cap():
    tables, dx = _flat()
    ny, nx = 10, 20
    eta = np.full((ny, nx), 1.0)
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))
    for _ in range(20):
        eta, qx, qy = nit_step(eta, qx, qy, tables, 0.1,
                               face_rule="slope", friction="compound",
                               froude_max=1.0)
    assert np.allclose(eta, 1.0, atol=1e-10)
    assert np.allclose(qx, 0.0, atol=1e-10)
    assert np.allclose(qy, 0.0, atol=1e-10)


def test_mass_closed():
    tables, dx = _flat(nx=30, ny=15)
    ny, nx = 15, 30
    eta = np.zeros((ny, nx))
    eta[:, :10] = 0.5
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))
    v0 = eta.sum() * (dx * dx)  # closed boundary, flat bed
    for _ in range(50):
        eta, qx, qy = nit_step(eta, qx, qy, tables, 0.05,
                               face_rule="slope", friction="compound",
                               froude_max=1.0)
    v1 = eta.sum() * (dx * dx)
    assert abs(v1 - v0) / v0 < 1e-8


def test_cap_binds_to_rectangular_limit():
    """A supercritical start is pulled to the Fr=1 rectangular limit, not to zero.

    Flat bed, eta=2 m, so the face mean depth and wet hydraulic depth are both 2 m
    and the limit is 1.0 * h * sqrt(g*h) = 2*sqrt(2g) = 8.859 m^2/s. The uncapped
    step leaves ~19.8; a correct cap lands on 8.859, stays positive, and sits below
    the uncapped value. (A cap that zeroed q would also beat the old `< 10` check.)
    """
    tables, dx = _flat(nx=5, ny=1)
    eta = np.full((1, 5), 2.0)
    qx = np.zeros((1, 6))
    qx[0, 1] = 20.0  # already supercritical on that face
    qy = np.zeros((2, 5))
    _, qx_cap, _ = nit_step(eta.copy(), qx.copy(), qy.copy(), tables, 0.1,
                            face_rule="slope", friction="compound", froude_max=1.0)
    _, qx_off, _ = nit_step(eta.copy(), qx.copy(), qy.copy(), tables, 0.1,
                            face_rule="slope", friction="compound", froude_max=0.0)
    limit = 1.0 * 2.0 * np.sqrt(G * 2.0)  # 8.859
    q = qx_cap[0, 1]
    assert q > 0.0                         # not zeroed, not reversed
    assert abs(q - limit) < 1e-2           # sits on the rectangular Fr=1 limit
    assert q < abs(qx_off[0, 1])           # and below the uncapped step (~19.8)


def test_cap_cpu_matches_reference():
    """The compiled cap must agree with the Python reference, else a broken C++
    cap would pass silently. Varied wet bed, cap on, 30 steps."""
    rng = np.random.default_rng(3)
    ny, nx, r = 16, 20, 4
    dem = rng.uniform(0.0, 1.2, (ny * r, nx * r))
    tables = build_tables(dem, r, 2.5)
    eta0 = tables["zbed"] + rng.uniform(0.0, 0.5, (ny, nx))
    e1, qx1, qy1 = eta0.copy(), np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    e2, qx2, qy2 = eta0.copy(), np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    for _ in range(30):
        e1, qx1, qy1 = nit_step(e1, qx1, qy1, tables, 0.05, n=0.05,
                                face_rule="slope", friction="compound", froude_max=1.0)
        e2, qx2, qy2 = nit_step_cpu(e2, qx2, qy2, tables, 0.05, n=0.05,
                                    face_rule="slope", friction="compound", froude_max=1.0)
    assert np.max(np.abs(e1 - e2)) == 0.0
    assert np.max(np.abs(qx1 - qx2)) < 1e-12
    assert np.max(np.abs(qy1 - qy2)) < 1e-12


# --- end-to-end wiring: the cap must be reachable from a real deck/CLI run ---

def _steep_deck(tmp_path, extra="", dirroot="results"):
    """A steep 3 x 40 channel (r=4) with a start-depth block upstream and low n, so NIT
    over-speeds downslope unless the cap bites. Written as a TOML (+ start raster) so the
    whole loader/run path is exercised; no manual h0/free injection."""
    from segais.asc import write_asc
    r, ny, nx = 4, 3, 40
    coarse = np.tile(2.0 - 0.05 * np.arange(nx) * 10.0, (ny, 1))  # 5% slope, dx=10
    fine = np.repeat(np.repeat(coarse, r, 0), r, 1)
    start = np.where(np.arange(nx) < 8, 3.0, 0.0) * np.ones((ny, 1))  # 3 m block, west third
    write_asc(str(tmp_path / "c.asc"), coarse, 0.0, 0.0, 10.0)
    write_asc(str(tmp_path / "f.asc"), fine, 0.0, 0.0, 10.0 / r)
    write_asc(str(tmp_path / "start.asc"), start, 0.0, 0.0, 10.0)
    (tmp_path / "d.toml").write_text(
        '[domain]\ndem = "c.asc"\ndem_fine = "f.asc"\nr = 4\nroughness = 0.02\n'
        'start = "start.asc"\nauto_crests = false\nsinuosity = false\n' + extra
        + '[time]\nsim_time = 20.0\ninitial_tstep = 0.5\ncfl = 0.4\n'
        '[output]\nsaveint = 100.0\ndirroot = "' + dirroot + '"\n')
    return tmp_path / "d.toml"


def test_cap_wires_through_toml_and_run(tmp_path):
    """froude_max in the [domain] table reaches deck.froude_max and actually reaches the
    step: with the cap on, the run's peak face speed collapses from the NIT over-speed."""
    from segais.cli import _run_nit_ref
    from segais.loaders.toml import load_toml

    off = load_toml(_steep_deck(tmp_path))
    assert off.froude_max == 0.0
    s_off = _run_nit_ref(off)

    on = load_toml(_steep_deck(tmp_path, extra="froude_max = 1.0\n"))
    assert on.froude_max == 1.0                      # TOML -> deck field
    s_on = _run_nit_ref(on)

    assert s_off["max_velocity_mps"] > 10.0          # uncapped NIT over-speeds here
    assert s_on["max_velocity_mps"] < 0.5 * s_off["max_velocity_mps"]  # cap bites in the run
    assert s_on["max_velocity_mps"] > 0.0


def test_cap_cli_flag_applies(tmp_path):
    """`--froude-max` on the CLI reaches the run: the capped run writes a lower peak
    face-speed raster than the default (uncapped) run on the identical deck."""
    from segais.cli import main
    from segais.loaders.par import _read_asc

    def run(dirroot, *flags):
        deck = _steep_deck(tmp_path, dirroot=dirroot)
        rc = main(["run", str(deck), "--solver", "nit", "--backend", "numpy", *flags])
        assert rc == 0
        arr, *_ = _read_asc(tmp_path / dirroot / "run.maxVc")
        return float(np.nanmax(arr[np.isfinite(arr)]))

    v_off = run("off")
    v_on = run("on", "--froude-max", "1.0")
    assert v_off > 10.0            # uncapped over-speeds
    assert v_on < 0.5 * v_off      # the flag caps it through the CLI


if __name__ == "__main__":

    test_lake_at_rest_holds_with_cap()
    test_mass_closed()
    test_cap_binds_to_rectangular_limit()
    test_cap_cpu_matches_reference()
    print("knob tests passed")
