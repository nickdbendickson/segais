"""ESRI ASCII grid writer shared by the NIT driver."""
import numpy as np

NODATA = -9999.0


def write_asc(path, a, xll, yll, dx, fmt="%.3f"):
    """Write a (ny, nx) array, north row first, with NODATA -9999."""
    a = np.asarray(a, dtype=np.float64)
    header = (f"ncols {a.shape[1]}\nnrows {a.shape[0]}\nxllcorner {xll:.6f}\n"
              f"yllcorner {yll:.6f}\ncellsize {dx:.6f}\nNODATA_value {NODATA:g}")
    np.savetxt(path, a, fmt=fmt, header=header, comments="")
