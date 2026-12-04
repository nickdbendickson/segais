"""Contract checks for NIT with subgrid (r>1).

Mirrors the closed-lake conservation and tilted-bed direction tests used for the core.
"""
import numpy as np

from segais.kernel.nit_tables import build_tables, cell_volume
from segais.kernel.engine_nit_ref import nit_step


def test_closed_lake_conservation():
    """A flat lake with a subgrid channel should conserve volume."""
    # Fine 8x8, r=2 → coarse 4x4. Channel in one cell.
    dem_fine = np.full((8, 8), 10.0)
    dem_fine[0:4, 2] = 8.0
    tables = build_tables(dem_fine, r=2, dx_fine=1.0)

    eta = np.full((4, 4), 10.5)
    qx = np.zeros((4, 5))
    qy = np.zeros((5, 4))

    V0 = float(np.sum(cell_volume(eta, tables)))
    for _ in range(20):
        eta, qx, qy = nit_step(eta, qx, qy, tables, dt=0.5)
    V1 = float(np.sum(cell_volume(eta, tables)))
    assert abs(V1 - V0) < 1e-3


def test_tilted_bed_direction():
    """Uniform depth on a bed that rises in +x must flow toward -x.

    A flat free surface is already at rest, so the surface has to follow the bed.
    """
    dem_fine = np.zeros((8, 8))
    for i in range(8):
        dem_fine[:, i] = i * 0.1
    tables = build_tables(dem_fine, r=2, dx_fine=1.0)

    eta = tables["zbed"] + 0.5
    qx = np.zeros((4, 5))
    qy = np.zeros((5, 4))

    eta2, qx2, _ = nit_step(eta, qx, qy, tables, dt=1.0)
    assert float(qx2[:, 1:-1].sum()) < 0.0
