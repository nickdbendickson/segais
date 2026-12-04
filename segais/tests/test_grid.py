"""SegaisGrid (segais.grid): conditioning a fine DEM for sub-grid tables."""
import json

import numpy as np
import pytest

from segais.grid import Conditioner, FineGrid, condition_from_config
from segais.grid import audit, bathy, carve, crest, sinks
from segais.grid.finegrid import densify, line_cells, read_lines


def plane(ny=40, nx=60, slope=0.01, z0=20.0):
    x = np.arange(nx) + 0.5
    return np.tile(z0 - slope * x, (ny, 1))


# ---- sinks ------------------------------------------------------------------------------

def test_priority_flood_fills_a_bowl_to_its_rim():
    z = np.full((9, 9), 5.0)
    z[3:6, 3:6] = 3.0
    z[4, 4] = 1.0
    f = sinks.priority_flood(z)
    assert np.array_equal(f, np.full((9, 9), 5.0))
    assert np.array_equal(sinks.priority_flood(f), f)


def test_priority_flood_edge_connection_only_by_default():
    """A pit that could only drain through a corner is still a pit for a face solver."""
    z = np.full((5, 5), 9.0)
    z[2, 2] = 1.0          # pit
    z[1, 1] = 1.0          # diagonal neighbour
    z[0, 0] = 0.0          # outlet at the corner, diagonal again
    assert sinks.priority_flood(z, conn=8)[2, 2] == 1.0
    assert sinks.priority_flood(z, conn=4)[2, 2] == 9.0


def test_priority_flood_drains_to_nodata():
    z = np.full((7, 7), 5.0)
    z[3, 3] = 2.0
    z[3, 4] = np.nan       # a hole in the data is an outlet
    assert sinks.priority_flood(z)[3, 3] == 2.0


def test_filter_sinks_fills_noise_and_keeps_the_pond():
    z = plane()
    z[10, 10] -= 0.08                       # one-pixel pit: shallow and tiny
    z[20, 20:23] -= 0.5                     # 3 px, deep but tiny (3 m2 < 10 m2)
    pond = np.zeros(z.shape, bool)
    pond[25:35, 30:45] = True               # 150 m2, 1.2 m deep
    z[pond] -= 1.2
    out, rep = sinks.filter_sinks(z, dx=1.0, max_depth=0.15, max_area=10.0)
    assert rep["filled"] == 2 and rep["kept"] == 1
    assert np.array_equal(out[pond], z[pond])
    assert out[10, 10] > z[10, 10] and np.all(out[20, 20:23] > z[20, 20:23])
    assert np.all(out >= z)
    assert rep["filled_volume_m3"] == pytest.approx(float((out - z).sum()))
    # require="all": the deep tiny pit is no longer filled
    _, rep2 = sinks.filter_sinks(z, dx=1.0, require="all")
    assert rep2["filled"] == 1
    # a keep mask protects a pit whatever its size
    keep = np.zeros(z.shape, bool)
    keep[10, 10] = True
    out3, rep3 = sinks.filter_sinks(z, dx=1.0, keep=keep)
    assert out3[10, 10] == z[10, 10] and rep3["filled"] == 1


# ---- lines and slots --------------------------------------------------------------------

def test_line_cells_are_edge_connected_and_ordered():
    g = FineGrid(40, 60, 1.0, 10)
    chain = line_cells(g, np.array([[2.2, 3.7], [51.4, 33.1]]))
    assert np.all(np.abs(np.diff(chain, axis=0)).sum(axis=1) == 1)
    row, col = g.rowcol(2.2, 3.7)
    assert tuple(chain[0]) == (int(row), int(col))
    assert len({tuple(c) for c in chain}) == len(chain)
    # a line leaving the grid is clipped
    assert len(line_cells(g, np.array([[-50.0, 20.0], [29.5, 20.0]]))) == 30


def test_slot_is_one_pixel_wide_and_graded():
    z = plane()
    z[:, 28:33] += 2.0                       # embankment across the slope
    g = FineGrid(*z.shape, 1.0, 10)
    chain = line_cells(g, np.array([[26.5, 20.5], [34.5, 20.5]]))
    out, rec = carve.cut_slot(z, chain)
    changed = np.argwhere(out != z)
    assert rec["status"] == "cut" and len(changed) == 5 and set(changed[:, 0]) == {19}
    prof = out[chain[:, 0], chain[:, 1]]
    assert np.all(np.diff(prof) <= 1e-12) and np.all(out <= z)
    assert rec["max_cut_m"] == pytest.approx(2.0, abs=0.05)
    # surveyed inverts are honoured, and a cut that is too deep is refused whole
    out2, _ = carve.cut_slot(z, chain, z_up=19.0, z_down=18.9)
    assert out2[chain[0, 0], chain[0, 1]] == pytest.approx(19.0)
    out3, rec3 = carve.cut_slot(z, chain, max_cut=1.0)
    assert rec3["status"] == "refused" and out3 is z


def test_clear_plugs_cuts_small_rises_and_reports_big_ones():
    z = plane(slope=0.01)
    row = 12
    z[row, 20:23] += 0.4                     # plug: cut
    z[row, 40:44] += 3.0                     # a real control: left
    chain = np.column_stack([np.full(58, row), np.arange(1, 59)])
    out, rec = carve.clear_plugs(z, chain, max_cut=1.0)
    assert rec["plugs_cut"] == 1 and rec["plugs_left"] == 1
    assert rec["largest_plug_left_m"] == pytest.approx(3.0, abs=0.05)
    assert np.all(np.diff(out[row, 1:40]) <= 1e-12)          # falls downstream past the plug
    assert np.array_equal(out[row, 40:44], z[row, 40:44]) and np.all(out <= z)
    changed = np.argwhere(out != z)
    assert set(changed[:, 0]) == {row} and set(changed[:, 1]) == {20, 21, 22}
    # a chain given downstream-to-upstream is turned round
    out_r, rec_r = carve.clear_plugs(z, chain[::-1], max_cut=1.0)
    assert rec_r["reversed"] and np.array_equal(out_r, out)
    # a length limit keeps long rises
    _, rec_l = carve.clear_plugs(z, chain, max_cut=1.0, max_length_px=2)
    assert rec_l["plugs_cut"] == 0


def test_least_cost_chain_uses_the_gap_and_snap_finds_the_channel():
    z = np.full((30, 30), 10.0)
    z[:, 14:17] = 13.0                       # ridge
    z[22, 14:17] = 10.0                      # gap far from the straight line
    chain = carve.least_cost_chain(z, (5, 5), (5, 25), margin=25)
    assert np.all(z[chain[:, 0], chain[:, 1]] == 10.0)
    assert np.any(chain[:, 0] == 22)
    closed = z < 11.0
    closed[22, 14:17] = False
    with pytest.raises(ValueError):
        carve.least_cost_chain(z, (5, 5), (5, 25), mask=closed)        # ends cut off
    # mapped line 3 px north of the real channel
    z2 = plane(30, 60)
    z2[16, :] -= 1.0
    mapped = np.column_stack([np.full(50, 13), np.arange(5, 55)])
    snapped = carve.snap_to_low_ground(z2, mapped, 4)
    assert np.mean(snapped[:, 0] == 16) > 0.85


# ---- crests on faces --------------------------------------------------------------------

def _coarse_reach(grid, crest_x, crest_y, level, start):
    """Coarse cells reachable from `start` across faces whose crest is below `level`."""
    seen = np.zeros((grid.nyc, grid.nxc), bool)
    seen[start] = True
    todo = [start]
    while todo:
        j, i = todo.pop()
        for dj, di, face in ((0, 1, crest_x[j, i + 1]), (0, -1, crest_x[j, i]),
                             (1, 0, crest_y[j + 1, i]), (-1, 0, crest_y[j, i])):
            a, b = j + dj, i + di
            if 0 <= a < grid.nyc and 0 <= b < grid.nxc and not seen[a, b] and face < level:
                seen[a, b] = True
                todo.append((a, b))
    return seen


@pytest.mark.parametrize("line", [
    [[23.0, -5.0], [23.0, 85.0]],                        # straight, off the faces
    [[-5.0, 7.0], [125.0, 71.0]],                        # diagonal
    [[-5.0, 40.0], [40.0, 44.0], [63.0, 85.0]],          # bent
])
def test_crest_line_becomes_an_unbroken_chain_of_faces(line):
    g = FineGrid(80, 120, 1.0, 10)
    cx, cy = crest.empty_crests(g)
    faces = crest.crest_line(g, np.zeros((80, 120)), np.array(line), crest_z=5.0)
    crest.apply_faces(cx, cy, faces)
    start = (0, 0)
    reach = _coarse_reach(g, cx, cy, 4.9, start)
    assert reach.sum() < reach.size and (~reach).any()          # the line divides the grid
    assert _coarse_reach(g, cx, cy, 5.1, start).all()           # and opens above the crest
    # every face is within one coarse cell of the line
    pts, _ = densify(np.array(line), 1.0)
    for kind, j, i, zc in faces:
        mx = i * 10.0 if kind == "x" else (i + 0.5) * 10.0
        my = 80.0 - ((j + 0.5) * 10.0 if kind == "x" else j * 10.0)
        assert np.min(np.hypot(pts[:, 0] - mx, pts[:, 1] - my)) <= 10.0
        assert zc == 5.0


def test_crest_level_from_the_dem_and_from_line_z():
    z = plane(40, 60, slope=0.0, z0=10.0)
    z[:, 33:35] = 12.5                       # embankment top inside coarse column 3
    g = FineGrid(40, 60, 1.0, 10)
    faces = crest.crest_line(g, z, np.array([[33.0, 0.0], [33.0, 40.0]]), search_px=2)
    assert {f[:1] + f[2:3] for f in faces} == {("x", 3)} and all(f[3] == 12.5 for f in faces)
    faces3 = crest.crest_line(g, z, np.array([[33.0, 0.0, 11.0], [33.0, 40.0, 13.0]]))
    assert min(f[3] for f in faces3) > 11.0 and max(f[3] for f in faces3) <= 13.0
    low = crest.crest_line(g, z, np.array([[33.0, 0.0, 11.0], [33.0, 40.0, 13.0]]), stat="min")
    assert all(a[3] <= b[3] for a, b in zip(low, faces3))


def test_barrier_scan_finds_an_embankment_inside_cells():
    z = plane(40, 60, slope=0.0, z0=10.0)
    z[:, 22:24] = 12.0                       # 2 m bank inside coarse column 2, west half
    z[18:22, :] = np.minimum(z[18:22, :], 9.0)      # an incised channel is not a barrier
    z[18:22, 22:24] = 12.0
    g = FineGrid(40, 60, 1.0, 10)
    scan = crest.barrier_scan(z, g)
    assert np.allclose(scan["leak_we"][:, 2], [2.0, 3.0, 3.0, 2.0])
    assert np.all(scan["leak_we"][:, [0, 1, 3, 4, 5]] <= 1e-12)
    assert np.all(scan["leak_ns"] <= 1e-12)
    faces = crest.faces_from_scan(scan, 0.3)
    assert sorted(faces) == [("x", j, 2, 12.0) for j in range(4)]       # west face of column 2
    z[:, 22:24] = 10.0
    z[:, 27:29] = 12.0                       # now nearer the east face
    faces = crest.faces_from_scan(crest.barrier_scan(z, g), 0.3)
    assert {f[2] for f in faces} == {3}


def test_crests_leave_storage_alone_and_culverts_stay_open():
    z = plane(40, 60, slope=0.0, z0=10.0)
    z[:, 22:24] = 12.0
    c = Conditioner(z, 1.0, 10, nodata=None)
    c.culvert(np.array([[20.5, 20.5], [25.5, 20.5]]))
    c.crest(np.array([[23.0, 0.0], [23.0, 40.0]]), search_px=1)
    res = c.result()
    from segais.kernel.nit_tables import build_tables
    plain = build_tables(res.z_fine, 10, 1.0)
    tabs = res.tables()
    assert np.array_equal(tabs["s"], plain["s"])                       # V(eta) unchanged
    assert np.all(tabs["faces_x"][[0, 2, 3], 2, :] == 12.0)
    open_row = tabs["faces_x"][1, 2]          # coarse row 1 holds fine row 19 (y = 20.5)
    assert open_row.min() == pytest.approx(10.0) and (open_row == 12.0).sum() == 9
    s = res.summary()
    assert s["faces_raised"] == 4 and s["fill_volume_m3"] == 0.0
    assert s["cut_volume_m3"] == pytest.approx(4.0)                    # 2 px x 2 m x 1 m2
    assert s["faces_below_cell_bed"] == 0


def test_levee_inside_a_cell_holds_water_only_after_conditioning():
    """The point of the stage, run through the NIT solver: water put west of a bank that
    sits inside a coarse column stays west once the bank is on a face."""
    from segais.kernel.engine_nit_ref import nit_step, depth_from_eta
    from segais.kernel.nit_tables import build_tables, cell_volume, invert_eta
    z = plane(20, 60, slope=0.0, z0=10.0)
    z[:, 24:26] = 12.0                       # bank inside coarse column 2
    east = np.s_[:, 3:]

    def run(tables):
        eta = tables["zbed"].copy()
        V = cell_volume(eta, tables)
        V[:, 0] += 100.0                     # 1 m of water in the west column
        eta = invert_eta(V, tables)
        qx = np.zeros((2, 7))
        qy = np.zeros((3, 6))
        for _ in range(400):
            eta, qx, qy = nit_step(eta, qx, qy, tables, 0.5, n=0.03)
        return depth_from_eta(eta, tables)

    leaky = run(build_tables(z, 10, 1.0))
    c = Conditioner(z, 1.0, 10, nodata=None)
    c.auto_crests(0.3)
    held = run(c.result().tables())
    assert leaky[east].max() > 0.05
    assert held[east].max() == 0.0


# ---- bathymetry -------------------------------------------------------------------------

def test_manning_depth_and_steady_profile_agree_on_a_uniform_channel():
    x = np.arange(0.0, 20000.0, 200.0)
    bed = 10.0 - 5e-4 * x
    q = np.array([20.0, 80.0, 200.0])
    hn = bathy.manning_depth(q, 40.0, 5e-4, 0.035)
    flow = 40.0 * hn * (40.0 * hn / (40.0 + 2 * hn)) ** (2 / 3) * np.sqrt(5e-4) / 0.035
    assert np.allclose(flow, q, rtol=1e-9)
    eta = bathy.steady_profile(x, bed, q, 40.0, 0.035, bed[-1] + hn)
    assert np.allclose(eta - bed, hn[:, None], atol=1e-9)
    assert np.allclose(bathy.bed_uniform(x, eta[1], q[1], 40.0, 0.035), bed, atol=1e-6)
    # backwater: a raised downstream level decays upstream
    back = bathy.steady_profile(x, bed, q[1], 40.0, 0.035, bed[-1] + hn[1] + 1.0)
    d = back - bed - hn[1]
    assert d[-1] == pytest.approx(1.0) and d[0] < 0.2 and np.all(np.diff(d) >= -1e-9)


def test_tulip_is_quadratic_then_logarithmic():
    e = np.array([0.0, 0.5, 1.0, 10.0])
    assert np.allclose(bathy.tulip(e), [0.0, 0.25, 1.0, np.log(100.0) + 1.0])
    assert bathy.tulip(0.2, sigma=0.1) == pytest.approx(np.log(4.0) + 1.0)


def test_fit_bed_recovers_a_pool_and_tulip_resists_bad_observations():
    x = np.arange(0.0, 20000.0, 200.0)
    true = 10.0 - 5e-4 * x - 1.5 * np.exp(-((x - 9000.0) / 2500.0) ** 2)
    q = np.array([20.0, 80.0, 200.0])
    hn = bathy.manning_depth(q, 40.0, 5e-4, 0.035)
    obs = bathy.steady_profile(x, true, q, 40.0, 0.035, true[-1] + hn)
    rng = np.random.default_rng(3)
    noisy = obs + rng.normal(0.0, 0.05, obs.shape)
    noisy[:, 30:38] += 4.0                   # a stretch of gross errors in every pass
    noisy[0, 5:10] = np.nan                  # and some gaps

    def rmse(b):
        return float(np.sqrt(np.mean((b - true) ** 2)))

    bt, it = bathy.fit_bed(x, noisy, q, 40.0, 0.035, knots=8, obs_sigma=0.05)
    bq, _ = bathy.fit_bed(x, noisy, q, 40.0, 0.035, knots=8, obs_sigma=0.05, misfit="quadratic")
    print(f"\nfit_bed bed RMSE: tulip {rmse(bt):.3f} m, quadratic {rmse(bq):.3f} m")
    assert rmse(bt) < 0.35 and rmse(bt) < 0.6 * rmse(bq)
    assert it["misfit"] <= it["first_guess_misfit"]


def test_flat_water_and_bed_burn():
    z = plane(40, 120, slope=0.002, z0=12.0)
    rng = np.random.default_rng(0)
    z += rng.normal(0.0, 0.02, z.shape)
    water = np.zeros(z.shape, bool)
    water[16:24, :] = True                   # an 8 m wide flattened river
    z[water] = np.tile(11.0 - 0.001 * np.arange(120), (8, 1))[..., :].ravel()
    found = bathy.flat_water(z, 1.0, min_area=200.0, tol=0.005)
    assert np.array_equal(found, water)
    c = Conditioner(z, 1.0, 10, nodata=None)
    rec = c.bathymetry(np.array([[0.5, 20.5], [119.5, 20.5]]), discharge=6.0, roughness=0.035)
    res = c.result()
    want = bathy.manning_depth(6.0, 8.0, 0.001, 0.035)
    assert rec["method"] == "uniform flow" and rec["mean_width_m"] == pytest.approx(8.0)
    assert rec["mean_depth_m"] == pytest.approx(float(want), rel=0.05)
    assert np.array_equal(res.z_fine[~water], z[~water]) and np.all(res.z_fine <= z)
    assert rec["cut_volume_m3"] == pytest.approx(float(want) * 8.0 * 120.0, rel=0.05)
    # sloped banks cut less; a surveyed bed is used as given
    c2 = Conditioner(z, 1.0, 10, nodata=None)
    rec2 = c2.bathymetry(np.array([[0.5, 20.5], [119.5, 20.5]]), discharge=6.0, taper_px=2)
    assert 0.0 < rec2["cut_volume_m3"] < rec["cut_volume_m3"]
    c3 = Conditioner(z, 1.0, 10, nodata=None)
    rec3 = c3.bathymetry(np.array([[0.5, 20.5, 9.0], [119.5, 20.5, 8.5]]))
    r3 = c3.result().z_fine
    assert rec3["method"] == "surveyed"
    assert r3[20, 0] == pytest.approx(9.0, abs=0.01) and r3[20, -1] == pytest.approx(8.5, abs=0.01)


# ---- audit and the whole pipeline -------------------------------------------------------

def test_trapped_storage_counts_only_water_below_the_lowest_face():
    z = np.full((10, 20), 5.0)
    z[3:6, 3:6] = 4.0                        # 9 m2 x 1 m pit inside the west cell
    g = FineGrid(10, 20, 1.0, 10)
    assert np.allclose(audit.dead_storage(z, g), [[9.0, 0.0]])
    z[4, 3:12] = 4.0                         # a slot through the face drains it
    assert np.allclose(audit.dead_storage(z, g), [[0.0, 0.0]])


def test_pipeline_from_config_writes_everything(tmp_path):
    rng = np.random.default_rng(0)
    z = plane(60, 120) + rng.normal(0.0, 0.01, (60, 120))
    z[28:32, :] -= 1.0                                    # channel
    z[:, 52:56] = np.maximum(z[:, 52:56], 21.5)           # road across it
    z[28:32, 20:23] += 0.4                                # plug

    def gj(name, feats):
        doc = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": p, "geometry": {"type": "LineString",
                                                              "coordinates": xy}}
            for p, xy in feats]}
        (tmp_path / name).write_text(json.dumps(doc))

    gj("culverts.geojson", [({"name": "road culvert"}, [[49.5, 30.5], [58.5, 30.5]])])
    gj("streams.geojson", [({"id": 7}, [[2.5, 30.5], [48.5, 30.5]])])
    gj("roads.geojson", [({"name": "road"}, [[54.0, 0.0], [54.0, 60.0]])])
    assert len(read_lines(tmp_path / "roads.geojson")) == 1
    cfg = {"sinks": {}, "culverts": {"lines": "culverts.geojson"},
           "channels": {"lines": "streams.geojson", "snap_px": 2},
           "crests": {"lines": "roads.geojson", "search_px": 2}, "auto_crests": {}}
    res = condition_from_config(z, 1.0, 10, cfg, tmp_path, xll=1000.0 - 1000.0, nodata=None)
    stages = [e["stage"] for e in res.log]
    assert stages == ["sinks", "culvert", "channel", "crest", "auto_crests"]
    assert res.log[1]["name"] == "road culvert" and res.log[1]["status"] == "cut"
    s = res.summary()
    assert s["trapped_storage_after_m3"] < s["trapped_storage_before_m3"]
    assert s["faces_below_cell_bed"] == 0 and s["faces_raised"] >= 6
    paths = res.write(tmp_path / "out", "t")
    faces = np.load(paths["faces"])
    assert faces["crest_x"].shape == (6, 13, 10) and faces["crest_y"].shape == (7, 12, 10)
    log = json.loads(open(paths["log"]).read())
    assert log["summary"]["pixels_changed"] == s["pixels_changed"] and len(log["edits"]) == 5
    with pytest.raises(ValueError):
        condition_from_config(z, 1.0, 10, {"levees": {}}, tmp_path, nodata=None)


def _example_run(folder, culvert, conditioned, path=False, auto_crests=True):
    """Build the worked example, optionally condition it, run the subgrid solver.
    Returns the largest depth in the coarse columns downstream of the road."""
    from segais.cli import _run_nit_ref
    from segais.loaders.toml import load_toml
    from segais.grid.example import build
    deck_path = build(folder, culvert=culvert, sim_time=300.0)
    deck = load_toml(deck_path)
    if conditioned:
        res = condition_from_config(deck.z_fine, deck.dx_fine, deck.r, deck.terrain,
                                    base_dir=folder, xll=deck.xll, yll=deck.yll,
                                    nodata=deck.nodata_fine)
        res.write(folder / "out", "example")
        deck_path.write_text(deck_path.read_text().replace(
            'dem_fine = "fine.asc"',
            'dem_fine = "out/example.fine.asc"\nface_crests = "out/example.faces.npz"'))
        deck = load_toml(deck_path)
    deck.auto_crests = auto_crests
    stats = _run_nit_ref(deck, path=path, out_dir=folder / "out")
    assert abs(stats["mass_error_m3"]) < 1e-2
    hmax = np.loadtxt(folder / "out" / "example.max", skiprows=6)
    return float(hmax[:, 8:].max())            # the road is in coarse column 7


def test_example_end_to_end(tmp_path):
    """The whole chain on the worked example: the raw DEM with no crest scan lets water
    through a road bank that sits inside coarse cells; the default hidden-barrier scan and
    the conditioned DEM both hold it; a culvert line lets it through again."""
    assert _example_run(tmp_path / "raw", culvert=False, conditioned=False,
                        auto_crests=False) > 0.3
    assert _example_run(tmp_path / "auto", culvert=False, conditioned=False) == 0.0
    assert _example_run(tmp_path / "held", culvert=False, conditioned=True) == 0.0
    assert _example_run(tmp_path / "culvert", culvert=True, conditioned=True) > 0.3
