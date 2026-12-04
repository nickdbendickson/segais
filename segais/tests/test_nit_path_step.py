"""NIT step with 4-connected flood-fill path-tracing.

Confirms a ridge blocks discharge and an open face allows it.
"""
import numpy as np

from segais.kernel.nit_tables import build_tables
from segais.kernel.engine_nit_ref import nit_step


def test_path_ridge_blocks():
    """Ridge on the shared edge zeros the discharge under path-tracing."""
    r = 4
    dem = np.full((r, 2 * r), 10.0)
    dem[:, r - 1] = 12.0  # ridge on the right edge of the left cell
    tables = build_tables(dem, r=r, dx_fine=1.0)

    eta = np.array([[11.0, 11.0]])
    qx = np.zeros((1, 3))
    qy = np.zeros((2, 2))

    _, qx2, _ = nit_step(eta, qx, qy, tables, dt=1.0, path=True)
    assert abs(float(qx2[0, 1])) < 1e-9


def test_path_open_flows():
    """No ridge: path-tracing allows a downslope discharge."""
    r = 4
    dem = np.zeros((r, 2 * r))
    tables = build_tables(dem, r=r, dx_fine=1.0)

    # Free-surface slope drives flow to the right
    eta = np.array([[1.0, 0.5]])
    qx = np.zeros((1, 3))
    qy = np.zeros((2, 2))

    _, qx2, _ = nit_step(eta, qx, qy, tables, dt=1.0, path=True)
    assert float(qx2[0, 1]) > 0.0


def test_path_y_ridge_blocks():
    """A ridge on the shared north-south edge must stop y-discharge."""
    r = 4
    dem = np.zeros((2 * r, r))
    dem[r - 1, :] = 20.0
    dem[r, :] = 20.0
    tables = build_tables(dem, r=r, dx_fine=1.0)
    eta = np.array([[2.0], [1.0]])
    qx = np.zeros((2, 2))
    qy = np.zeros((3, 1))
    _, _, qy2 = nit_step(eta, qx, qy, tables, dt=1.0, path=True)
    assert abs(float(qy2[1, 0])) < 1e-9


def test_path_discharge_scales_with_depth():
    """Path-traced face area is a depth, so a deeper slope carries more discharge."""
    r = 4
    dem = np.zeros((r, 2 * r))
    tables = build_tables(dem, r=r, dx_fine=1.0)
    qs = []
    for depth in (1.0, 4.0):
        eta = np.array([[depth + 0.2, depth]])
        qx = np.zeros((1, 3))
        qy = np.zeros((2, 2))
        _, qx2, _ = nit_step(eta, qx, qy, tables, dt=1.0, path=True)
        qs.append(float(qx2[0, 1]))
    assert qs[1] > qs[0] * 1.5


def test_path_wets_a_dry_cell_through_a_slot():
    """Water enters a dry neighbour through a one-pixel slot in a bank on the shared edge,
    and not at all when the slot is closed."""
    r = 4
    dem = np.zeros((r, 2 * r))
    dem[:, r - 1:r + 1] = 5.0            # bank on both sides of the face
    eta = np.array([[2.0, 0.0]])         # left cell wet, right cell dry (surface at its bed)
    qx = np.zeros((1, 3))
    qy = np.zeros((2, 2))
    shut = build_tables(dem, r=r, dx_fine=1.0)
    eta2, qx2, _ = nit_step(eta, qx, qy, shut, dt=1.0, path=True)
    assert qx2[0, 1] == 0.0 and eta2[0, 1] == 0.0
    dem[1, r - 1:r + 1] = 0.0            # the slot
    slot = build_tables(dem, r=r, dx_fine=1.0)
    eta2, qx2, _ = nit_step(eta, qx, qy, slot, dt=1.0, path=True)
    assert qx2[0, 1] > 0.0 and eta2[0, 1] > 0.0
    # the default per-sub-edge rule conveys through the slot exactly as the flood fill does
    eta3, qx3, _ = nit_step(eta, qx, qy, slot, dt=1.0)
    assert qx3[0, 1] == qx2[0, 1] and eta3[0, 1] == eta2[0, 1]
    # the old higher-sill rule keeps the face shut until one side tops the highest face pixel
    _, qx4, _ = nit_step(eta, qx, qy, slot, dt=1.0, face_rule="sill")
    assert qx4[0, 1] == 0.0
