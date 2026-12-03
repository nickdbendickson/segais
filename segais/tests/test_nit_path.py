"""Path-tracing wetted area: a ridge that blocks the face must give zero area."""
import numpy as np

from segais.kernel.nit_connectivity import face_wetted_area_traced


def test_ridge_blocks_face():
    """A dry ridge on the shared edge zeros the traced face area."""
    r = 4
    dem_l = np.full((r, r), 10.0)
    dem_r = np.full((r, r), 10.0)
    # Ridge on the right edge of the left cell
    dem_l[:, -1] = 12.0
    # Water below the ridge on both sides
    area = face_wetted_area_traced(11.0, 11.0, dem_l, dem_r, dx_fine=1.0)
    assert area == 0.0


def test_open_face():
    """No ridge: the full face is wet. Area is depth times length, not length."""
    r = 4
    dem_l = np.full((r, r), 10.0)
    dem_r = np.full((r, r), 10.0)
    area = face_wetted_area_traced(12.0, 12.0, dem_l, dem_r, dx_fine=1.0)
    assert abs(area - r * 2.0) < 1e-6


def test_y_ridge_blocks_face():
    """A ridge on the shared north-south edge zeros the y-face. An open y-face does not."""
    r = 4
    north = np.full((r, r), 10.0)
    south = np.full((r, r), 10.0)
    north[-1, :] = 12.0
    south[0, :] = 12.0
    blocked = face_wetted_area_traced(11.0, 11.0, north, south, dx_fine=1.0, axis="y")
    assert blocked == 0.0
    open_y = face_wetted_area_traced(12.0, 12.0, np.full((r, r), 10.0), np.full((r, r), 10.0),
                                     dx_fine=1.0, axis="y")
    assert abs(open_y - r * 2.0) < 1e-6
