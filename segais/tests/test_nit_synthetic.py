"""Synthetic tests for Nithila-style volume and face-area tables."""
import numpy as np

from segais.kernel.nit_tables import build_tables, cell_volume_ij, invert_eta_ij, face_wetted_area


def test_volume_channel_roundtrip():
    # 4x4 fine, r=2. Top-left coarse cell has a 1-wide channel of depth 2 m.
    dem = np.full((4, 4), 10.0)
    dem[0:2, 1] = 8.0
    tables = build_tables(dem, r=2, dx_fine=1.0)

    eta = 9.0
    V = cell_volume_ij(eta, 0, 0, tables)
    # The channel is two fine pixels long inside cell (0, 0): 2 x 1 m2 x 1 m.
    assert abs(V - 2.0) < 1e-8
    # The neighbour to the east holds none of it.
    assert cell_volume_ij(eta, 0, 1, tables) == 0.0

    eta_back = invert_eta_ij(V, 0, 0, tables)
    assert abs(eta_back - eta) < 1e-4


def test_volume_table_holds_each_cells_own_pixels():
    # Every coarse cell's table is the sorted r x r block under it, not a
    # run of pixels along the fine row.
    rng = np.random.default_rng(3)
    r, nyc, nxc = 3, 4, 5
    dem = rng.uniform(0.0, 5.0, (nyc * r, nxc * r))
    tables = build_tables(dem, r=r, dx_fine=2.0)
    for j in range(nyc):
        for i in range(nxc):
            block = dem[j * r:(j + 1) * r, i * r:(i + 1) * r]
            assert np.array_equal(tables["s"][j, i], np.sort(block.ravel()))
            assert tables["zbed"][j, i] == block.min()


def test_face_higher_sill():
    dem = np.full((4, 4), 10.0)
    dem[:, 1] = 8.0
    tables = build_tables(dem, r=2, dx_fine=1.0)

    # Face between (0,0) and (0,1): higher sill is 10 m
    a_dry = face_wetted_area(9.0, tables["faces_x"][0, 1], tables["dx_fine"])
    a_wet = face_wetted_area(11.0, tables["faces_x"][0, 1], tables["dx_fine"])
    assert a_dry == 0.0
    assert a_wet > 0.0


def test_mass_conservation_step():
    """A short free-flow step should not invent or destroy volume."""
    from segais.kernel.engine_nit_ref import nit_step
    from segais.kernel.nit_tables import cell_volume

    dem = np.full((4, 4), 10.0)
    dem[0:2, 1] = 8.0
    tables = build_tables(dem, r=2, dx_fine=1.0)

    eta = np.array([[10.5, 10.0], [10.0, 10.0]])
    qx = np.zeros((2, 3))
    qy = np.zeros((3, 2))

    V0 = float(np.sum(cell_volume(eta, tables)))
    eta2, _, _ = nit_step(eta, qx, qy, tables, dt=0.1)
    V1 = float(np.sum(cell_volume(eta2, tables)))
    # Closed domain, no sources — volume should be conserved to invert tolerance
    assert abs(V1 - V0) < 1e-4


def test_deep_lake_not_clipped():
    """A flat lake deeper than 1 m must keep its volume on a closed step."""
    from segais.kernel.engine_nit_ref import nit_step
    from segais.kernel.nit_tables import cell_volume

    tables = build_tables(np.zeros((2, 2)), r=1, dx_fine=1.0)
    eta = np.full((2, 2), 5.0)
    V0 = float(np.sum(cell_volume(eta, tables)))
    eta2, _, _ = nit_step(eta, np.zeros((2, 3)), np.zeros((3, 2)), tables, dt=0.5)
    V1 = float(np.sum(cell_volume(eta2, tables)))
    assert abs(V1 - V0) < 1e-6
    assert abs(float(eta2.max()) - 5.0) < 1e-6


def test_source_volume_and_roughness():
    """A point source adds q*dt*dx, and a larger Manning n reduces discharge."""
    from segais.deck import Series
    from segais.kernel.engine_nit_ref import nit_step, add_source_volume
    from segais.kernel.nit_tables import cell_volume

    tables = build_tables(np.zeros((1, 1)), r=1, dx_fine=1.0)
    eta = np.zeros((1, 1))
    src = [(0, 0, Series(np.array([0.0, 10.0]), np.array([2.0, 2.0])))]
    added = add_source_volume(eta, tables, src, t=0.0, dt=1.0)
    assert abs(added - 2.0) < 1e-8
    assert abs(float(np.sum(cell_volume(eta, tables))) - 2.0) < 1e-6

    slope = build_tables(np.zeros((1, 2)), r=1, dx_fine=10.0)
    eta_s = np.array([[1.2, 1.0]])
    def q_at(n):
        e = eta_s.copy()
        qx = np.zeros((1, 3))
        qy = np.zeros((2, 2))
        for _ in range(15):
            e, qx, qy = nit_step(e, qx, qy, slope, dt=1.0, n=n)
        return abs(float(qx[0, 1]))
    assert q_at(0.15) < q_at(0.01)
