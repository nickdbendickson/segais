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
    # One sub-cell of depth 1 m → 1 m³
    assert abs(V - 1.0) < 1e-8

    eta_back = invert_eta_ij(V, 0, 0, tables)
    assert abs(eta_back - eta) < 1e-4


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
