"""Minimal hydraulic connectivity filter for NIT faces.

A common-edge face is blocked if the higher-sill elevation is above the free
surface on both sides (no continuous wet path across the interface). This is
a conservative approximation of the paper's subgrid connectivity; it does not
trace full paths inside the coarse cell.

Use face_wetted_area_connected instead of face_wetted_area when the filter
is desired.
"""
from __future__ import annotations

import numpy as np

from .nit_tables import face_wetted_area


def face_wetted_area_connected(eta_left, eta_right, faces, dx_fine):
    """Wetted face area, zeroed if the higher sill blocks both sides."""
    eta_f = max(eta_left, eta_right)
    # Higher sill along the interface
    z_max = float(np.max(faces))
    if z_max >= eta_left and z_max >= eta_right:
        return 0.0
    return face_wetted_area(eta_f, faces, dx_fine)
