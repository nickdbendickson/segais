"""Boann's own version: one number for the whole engine family.

Bump it when anything in this folder changes what a run computes or what the command line accepts
(minor for a new solver, option or output; patch for a fix; major when an existing result moves).
"""
BOANN_VERSION = "8.3.8"   # 8.3.8: FV2 hydrostatic bed reconstruction at faces (Audusse 2004, well-balanced form). 8.3.7: HYB stops a negative inflow at a dry cell. 8.3.6 zeros faces under 1 cm, counts boundary faces, and drains a 1-wide FREE edge.
