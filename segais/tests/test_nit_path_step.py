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
