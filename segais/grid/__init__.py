"""SegaisGrid: terrain conditioning for sub-grid tables.

A sub-grid solver reads cell storage V(eta) and face profiles from a fine DEM, so the fine
DEM must keep its true storage while the cell faces carry the right connectivity. The
stages here follow that rule: crests go onto cell faces (storage untouched), culverts and
channel plugs get one-pixel slots, only small pits are filled, and channel beds below the
water surface are estimated and lowered. Every edit is logged with its volume change.

See README.md in this folder for the methods and their sources.
"""
from .condition import Conditioner, Conditioned, condition_from_config
from .finegrid import FineGrid

__all__ = ["Conditioner", "Conditioned", "FineGrid", "condition_from_config"]
