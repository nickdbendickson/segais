"""The conditioning pipeline: stages applied to one fine DEM, with a log of every edit."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audit, bathy, carve, crest, sinks
from .finegrid import FineGrid, line_cells, read_lines


@dataclass
class Conditioned:
    """Result of conditioning: a fine DEM for the volume tables and crests for the faces."""
    grid: FineGrid
    z_fine: np.ndarray          # conditioned fine DEM (NaN = no data)
    z_before: np.ndarray
    crest_x: np.ndarray         # (nyc, nxc + 1) minimum spill level per x face, -inf = none
    crest_y: np.ndarray         # (nyc + 1, nxc)
    open_px: np.ndarray | None = None   # fine pixels of culvert slots: crests leave them open
    log: list = field(default_factory=list)

    def face_crests(self):
        """Crest level per face sub-edge: (nyc, nxc + 1, r) and (nyc + 1, nxc, r).

        A face's crest applies to all of its sub-edges except those a culvert slot passes
        through, which stay at the level of the slot (-inf here).
        """
        g = self.grid
        cx = np.repeat(self.crest_x[..., None], g.r, axis=-1)
        cy = np.repeat(self.crest_y[..., None], g.r, axis=-1)
        if self.open_px is not None and self.open_px.any():
            o = self.open_px.reshape(g.nyc, g.r, g.nxc, g.r)
            west, east = o[:, :, :, 0].transpose(0, 2, 1), o[:, :, :, -1].transpose(0, 2, 1)
            north, south = o[:, 0, :, :], o[:, -1, :, :]
            cx[:, 1:-1][east[:, :-1] & west[:, 1:]] = -np.inf
            cy[1:-1, :][south[:-1, :] & north[1:, :]] = -np.inf
        return cx, cy

    def summary(self) -> dict:
        return audit.summary(self.z_before, self.z_fine, self.grid, self.crest_x, self.crest_y)

    def tables(self):
        """Sub-grid tables for the NIT solver, with the crests on the faces."""
        from segais.kernel.nit_tables import build_tables
        z = np.where(np.isfinite(self.z_fine), self.z_fine, np.nanmax(self.z_fine))
        cx, cy = self.face_crests()
        return build_tables(z, r=self.grid.r, dx_fine=self.grid.dx, crest_x=cx, crest_y=cy)

    def write(self, out_dir, name: str = "terrain", nodata: float = -9999.0) -> dict:
        """Write <name>.fine.asc, <name>.delta.asc, <name>.faces.npz and <name>.log.json."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        g = self.grid
        head = (f"ncols {g.nx}\nnrows {g.ny}\nxllcorner {g.xll:.6f}\nyllcorner {g.yll:.6f}\n"
                f"cellsize {g.dx:.9g}\nNODATA_value {nodata:g}\n")
        paths = {"fine": out / f"{name}.fine.asc", "delta": out / f"{name}.delta.asc",
                 "faces": out / f"{name}.faces.npz", "log": out / f"{name}.log.json"}
        ok = np.isfinite(self.z_fine)
        with open(paths["fine"], "w") as f:
            f.write(head)
            np.savetxt(f, np.where(ok, self.z_fine, nodata), fmt="%.4f")
        with open(paths["delta"], "w") as f:
            f.write(head)
            np.savetxt(f, np.where(ok, self.z_fine - self.z_before, nodata), fmt="%.4f")
        cx, cy = self.face_crests()
        np.savez_compressed(paths["faces"], crest_x=cx, crest_y=cy)
        with open(paths["log"], "w") as f:
            json.dump({"summary": self.summary(), "edits": self.log}, f, indent=2)
        return {k: str(v) for k, v in paths.items()}


class Conditioner:
    """Apply conditioning stages to a fine DEM.

        c = Conditioner(z_fine, dx_fine=1.0, r=10)
        c.bathymetry(river_xy, discharge=12.0, roughness=0.035)
        c.filter_sinks()
        c.culvert(culvert_xy)
        c.channel(stream_xy, snap_px=3)
        c.crest(levee_xy)
        result = c.result()

    Run the stages in that order: beds first, then pits, then slots, and crests last,
    because crests only touch faces. Lines are (m, 2) arrays of map coordinates in the
    raster's CRS; a third column carries levels where the stage uses them.
    """

    def __init__(self, z_fine, dx_fine: float, r: int, xll: float = 0.0, yll: float = 0.0,
                 nodata: float | None = -9999.0):
        z = np.array(z_fine, dtype=np.float64)
        if nodata is not None:
            z[np.isclose(z, nodata, atol=1e-4)] = np.nan
        self.grid = FineGrid(z.shape[0], z.shape[1], float(dx_fine), int(r), float(xll), float(yll))
        self.z0 = z
        self.z = z.copy()
        self.crest_x, self.crest_y = crest.empty_crests(self.grid)
        self.open_px = np.zeros(z.shape, bool)
        self.log: list = []

    # -- helpers ---------------------------------------------------------------------
    def _record(self, stage: str, rec: dict, before: np.ndarray, name=None) -> dict:
        dz = np.where(np.isfinite(before) & np.isfinite(self.z), self.z - before, 0.0)
        a2 = self.grid.dx ** 2
        rec = dict(rec)
        rec["stage"] = stage
        if name is not None:
            rec["name"] = name
        rec["cut_volume_m3"] = float(abs(dz[dz < 0].sum()) * a2)
        rec["fill_volume_m3"] = float(dz[dz > 0].sum() * a2)
        self.log.append(rec)
        return rec

    def _chain(self, xy) -> np.ndarray:
        chain = line_cells(self.grid, np.asarray(xy, float)[:, :2])
        if len(chain) < 2:
            raise ValueError("line does not cross the fine DEM")
        if not np.isfinite(self.z[chain[:, 0], chain[:, 1]]).all():
            raise ValueError("line crosses no-data pixels")
        return chain

    # -- stages ----------------------------------------------------------------------
    def filter_sinks(self, max_depth: float = 0.15, max_area: float = 10.0,
                     max_volume: float | None = None, keep: np.ndarray | None = None,
                     require: str = "any", conn: int = 4) -> dict:
        """Fill small pits only; see sinks.filter_sinks."""
        before = self.z
        self.z, rep = sinks.filter_sinks(self.z, self.grid.dx, max_depth, max_area, max_volume,
                                         keep, None, conn, require)
        return self._record("sinks", rep, before)

    def culvert(self, xy, z_up: float | None = None, z_down: float | None = None,
                max_cut: float | None = 10.0, name=None) -> dict:
        """One-pixel slot along a culvert or bridge opening line; see carve.cut_slot.

        The slot also stays open through any crest placed on the faces it crosses. A crest
        is moved up to half a coarse cell to reach a face, so the opening is carried one
        coarse cell beyond each end of the line.
        """
        before = self.z
        xy = np.asarray(xy, float)[:, :2]
        self.z, rec = carve.cut_slot(self.z, self._chain(xy), z_up, z_down, max_cut)
        if rec["status"] == "cut":
            reach = self.grid.dxc

            def beyond(p, q):                      # p moved away from q by one coarse cell
                d = p - q
                return p + d / max(np.hypot(*d), 1e-12) * reach

            ext = np.vstack([beyond(xy[0], xy[1]), xy, beyond(xy[-1], xy[-2])])
            cells = line_cells(self.grid, ext)
            self.open_px[cells[:, 0], cells[:, 1]] = True
        return self._record("culvert", rec, before, name)

    def channel(self, xy, snap_px: int = 0, max_cut: float = 1.0,
                max_length: float | None = None, name=None) -> dict:
        """Clear plugs along a channel line, optionally snapped to the low ground first."""
        before = self.z
        chain = self._chain(xy)
        if snap_px > 0:
            chain = carve.snap_to_low_ground(self.z, chain, int(snap_px))
        npx = None if max_length is None else max(1, int(round(max_length / self.grid.dx)))
        self.z, rec = carve.clear_plugs(self.z, chain, max_cut, npx)
        rec["snapped"] = bool(snap_px > 0)
        return self._record("channel", rec, before, name)

    def crest(self, xy, crest_z: float | None = None, search_px: int = 1, stat: str = "max",
              name=None) -> dict:
        """Put a levee or road crest onto the nearest cell faces; see crest.crest_line."""
        faces = crest.crest_line(self.grid, self.z, np.asarray(xy, float), crest_z,
                                 search_px, stat)
        raised = crest.apply_faces(self.crest_x, self.crest_y, faces)
        levels = [f[3] for f in faces]
        rec = {"faces": len(faces), "faces_raised": raised,
               "crest_min_m": float(min(levels)) if levels else None,
               "crest_max_m": float(max(levels)) if levels else None,
               "status": "raised" if raised else "unchanged"}
        return self._record("crest", rec, self.z, name)

    def auto_crests(self, min_height: float = 0.15) -> dict:
        """Find barriers hidden inside cells and put them on faces; see crest.barrier_scan."""
        scan = crest.barrier_scan(self.z, self.grid)
        faces = crest.faces_from_scan(scan, min_height)
        raised = crest.apply_faces(self.crest_x, self.crest_y, faces)
        leak = np.maximum(scan["leak_we"], scan["leak_ns"])
        rec = {"cells_with_hidden_barrier": int((leak > min_height).sum()),
               "largest_leak_m": float(leak.max()) if leak.size else 0.0,
               "faces_raised": raised, "min_height_m": min_height,
               "status": "raised" if raised else "unchanged"}
        return self._record("auto_crests", rec, self.z)

    def bathymetry(self, xy, discharge: float | None = None, roughness: float = 0.035,
                   width: float | None = None, water: np.ndarray | None = None,
                   bed: np.ndarray | None = None, taper_px: int = 0,
                   water_min_area: float = 400.0, slope_window_m: float = 200.0,
                   name=None) -> dict:
        """Lower the channel bed below the surveyed water surface along a river line.

        The bed comes from `bed` (surveyed levels at the line's vertices, or the line's
        third column) or, failing that, from uniform flow at `discharge` on the surveyed
        water-surface slope (bathy.bed_uniform). `discharge` should be the flow on the day
        of the survey. `water` is the mask of open water; by default it is found as flat
        patches of the DEM. The line must run downstream.
        """
        g = self.grid
        before = self.z
        xy = np.asarray(xy, float)
        chain = self._chain(xy)
        if water is None:
            water = bathy.flat_water(self.z, g.dx, water_min_area)
        station = bathy.assign_stations(water, chain)
        x = np.arange(len(chain)) * g.dx
        wse = self.z[chain[:, 0], chain[:, 1]]
        if bed is None and xy.shape[1] >= 3:
            bed = xy[:, 2]
        rec: dict = {}
        if bed is not None:
            bed = np.asarray(bed, float)
            seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
            sv = np.concatenate([[0.0], np.cumsum(seg)])
            cx, cy = g.xy(chain[:, 0], chain[:, 1])
            # chainage of each chain pixel = nearest vertex-interpolated point
            dense = np.linspace(0.0, sv[-1], max(2, 4 * len(chain)))
            px, py = np.interp(dense, sv, xy[:, 0]), np.interp(dense, sv, xy[:, 1])
            near = np.array([np.argmin((px - a) ** 2 + (py - b) ** 2) for a, b in zip(cx, cy)])
            bed_along = np.interp(dense[near], sv, bed)
            rec["method"] = "surveyed"
        else:
            if discharge is None:
                raise ValueError("bathymetry needs a bed profile or a discharge")
            win = max(2, int(round(slope_window_m / g.dx)))
            w = (np.full(len(chain), float(width)) if width is not None
                 else bathy.channel_width(station, len(chain), g.dx, win))
            wet = station[chain[:, 0], chain[:, 1]] >= 0
            wse_w = np.where(wet, wse, np.nan)
            if not wet.any():
                raise ValueError("the river line does not touch any open water")
            wse_w = np.interp(x, x[wet], wse_w[wet])
            bed_along = bathy.bed_uniform(x, wse_w, float(discharge), w, float(roughness), win)
            rec.update(method="uniform flow", discharge_m3s=float(discharge),
                       roughness=float(roughness), mean_width_m=float(np.mean(w[wet])),
                       mean_depth_m=float(np.mean((wse_w - bed_along)[wet])))
        self.z, r2 = bathy.burn_bed(self.z, water, chain, bed_along, taper_px)
        rec.update(r2)
        return self._record("bathymetry", rec, before, name)

    def result(self) -> Conditioned:
        return Conditioned(self.grid, self.z.copy(), self.z0.copy(), self.crest_x.copy(),
                           self.crest_y.copy(), self.open_px.copy(), list(self.log))


def condition_from_config(z_fine, dx_fine: float, r: int, cfg: dict, base_dir=".",
                          xll: float = 0.0, yll: float = 0.0,
                          nodata: float | None = -9999.0) -> Conditioned:
    """Run the stages named in a `[terrain]` table (see README.md), in the standard order.

    Line files are GeoJSON in the raster's CRS. Per-feature properties override the stage
    settings: z_up / z_down for culverts, crest_z for crests, discharge / width / roughness
    for bathymetry. A feature's "name" or "id" is copied to the log.
    """
    base = Path(base_dir)
    c = Conditioner(z_fine, dx_fine, r, xll, yll, nodata)

    def feats(sec):
        return read_lines(base / sec["lines"]) if "lines" in sec else []

    def label(p):
        return p.get("name", p.get("id"))

    def num(p, key, default=None):
        v = p.get(key, default)
        return None if v is None else float(v)

    known = {"bathymetry", "sinks", "culverts", "channels", "crests", "auto_crests"}
    extra = set(cfg) - known
    if extra:
        raise ValueError(f"unknown [terrain] entries: {sorted(extra)}")

    sec = cfg.get("bathymetry")
    if sec:
        for ft in feats(sec):
            p = ft["properties"]
            c.bathymetry(ft["xy"], discharge=num(p, "discharge", sec.get("discharge")),
                         roughness=num(p, "roughness", sec.get("roughness", 0.035)),
                         width=num(p, "width", sec.get("width")),
                         taper_px=int(sec.get("taper_px", 0)),
                         water_min_area=float(sec.get("water_min_area", 400.0)),
                         name=label(p))
    sec = cfg.get("sinks")
    if sec is not None:
        c.filter_sinks(max_depth=float(sec.get("max_depth", 0.15)),
                       max_area=float(sec.get("max_area", 10.0)),
                       max_volume=sec.get("max_volume"), require=str(sec.get("require", "any")))
    sec = cfg.get("culverts")
    if sec:
        for ft in feats(sec):
            p = ft["properties"]
            c.culvert(ft["xy"], z_up=num(p, "z_up"), z_down=num(p, "z_down"),
                      max_cut=sec.get("max_cut", 10.0), name=label(p))
    sec = cfg.get("channels")
    if sec:
        for ft in feats(sec):
            c.channel(ft["xy"], snap_px=int(sec.get("snap_px", 0)),
                      max_cut=float(sec.get("max_cut", 1.0)), max_length=sec.get("max_length"),
                      name=label(ft["properties"]))
    sec = cfg.get("crests")
    if sec:
        for ft in feats(sec):
            p = ft["properties"]
            c.crest(ft["xy"], crest_z=num(p, "crest_z"), search_px=int(sec.get("search_px", 1)),
                    stat=str(sec.get("stat", "max")), name=label(p))
    sec = cfg.get("auto_crests")
    if sec is not None:
        c.auto_crests(min_height=float(sec.get("min_height", 0.15)))
    return c.result()
