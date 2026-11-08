"""Digitize Akimov 2017 Fig. 4A (DOPC red, POPC black, DMPC green) from the raster figure
replication_plan/figures/raw-001.png, and Fig. 5A (reference lipid, J0 = -0.1 / 0 / +0.1) from
raw5-000.png.  Writes replication_plan/digitized.json: {fig: {curve: [[r, W], ...]}}.
Pixel <-> data calibration is from axis tick marks (CAL).  Accuracy about +-1 kT."""
import json
import numpy as np
from PIL import Image

FIG = "replication_plan/figures/"

def load(f):
    return np.array(Image.open(FIG + f).convert("RGB")).astype(int)

def mask_color(im, kind):
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    if kind == "red":     return (R > 170) & (G < 80) & (B < 110) & (R - G > 120)
    if kind == "green":   return (G > 170) & (R < 140) & (B < 140)
    if kind == "black":   return (R < 90) & (G < 90) & (B < 90) & (abs(R - G) < 20) & (abs(G - B) < 20)
    if kind == "blue":    return (B > 170) & (R < 110) & (G > 100) & (G < 230)
    if kind == "magenta": return (R > 170) & (B > 90) & (G < 90) & (B - G > 40)
    if kind == "green5":  return (G > 110) & (R < 110) & (G - R > 50) & (B < G - 10)
    if kind == "magenta5": return (R > 190) & (G < 70) & (B > 50) & (B < 140)
    raise ValueError(kind)

def clusters(rows):
    out = []
    for y in rows:
        if out and y - out[-1][-1] <= 2: out[-1].append(y)
        else: out.append([y])
    return [float(np.mean(g)) for g in out]

def trace(mask, x0px, ppn, ymap, r_start, r_end, step, y_start, excl, win):
    out = []; prev = y_start; gap = 0
    rs = np.arange(r_start, r_end + 1e-9, step if r_end > r_start else -step)
    for r in rs:
        c = int(round(x0px + r * ppn))
        rows = [y for y in np.where(mask[:, c])[0]
                if not any(a <= c <= b and ya <= y <= yb for a, b, ya, yb in excl)]
        cl = [y for y in clusters(rows) if abs(y - prev) <= win + 5 * gap]
        if not cl:
            gap += 1
            continue
        gap = 0
        y = min(cl, key=lambda v: abs(v - prev)); prev = y
        out.append([float(r), float(ymap(y))])
    return sorted(out)

def first_row(mask, c, excl, lo, hi):
    rows = [y for y in np.where(mask[lo:hi, c])[0] + lo
            if not any(a <= c <= b and ya <= y <= yb for a, b, ya, yb in excl)]
    return clusters(rows)

def fig4a():
    im = load("raw-001.png")
    x0, ppn = 40.0, (347.0 - 40.0) / 4
    ymap = lambda y: (302.25 - y) / (74.75 / 20)
    excl = [(140, 232, 85, 104), (270, 345, 85, 112), (300, 365, 205, 240)]
    res = {}
    for name, kind, rstart, rend in [("DOPC", "red", 2.9, 0.1), ("POPC", "black", 3.2, 0.1), ("DMPC", "green", 2.5, 0.1)]:
        m = mask_color(im, kind)
        c0 = int(round(x0 + rstart * ppn))
        cl = first_row(m, c0, excl, 40, 296)
        y0 = cl[0] if len(cl) == 1 else min(cl)
        inward = trace(m, x0, ppn, ymap, rstart, rend, 0.05, y0, excl, 16)
        rmax = {"DOPC": 3.1, "POPC": 3.7, "DMPC": 4.0}[name]
        outward = trace(m, x0, ppn, ymap, rstart + 0.05, rmax, 0.05, y0, excl, 16)
        res[name] = sorted(inward + outward)
    return res

if __name__ == "__main__":
    out = {"fig4A": fig4a()}
    json.dump(out, open("replication_plan/digitized.json", "w"))
    for k, v in out["fig4A"].items():
        print(k, [(round(r, 2), round(w, 1)) for r, w in v[::5]])


def fig5a():
    im = load("raw5-000.png")
    x0, ppn = 31.0, (266.0 - 31.0) / 4
    ymap = lambda y: (232.0 - y) / 2.8625
    excl = [(150, 262, 20, 48), (205, 262, 128, 152), (140, 262, 174, 192), (45, 160, 45, 100)]
    res = {}
    for name, kind, rstart in [("J0=-0.1", "green5", 3.5), ("J0=0", "blue", 3.5), ("J0=+0.1", "magenta5", 1.2)]:
        m = mask_color(im, kind)
        cl = first_row(m, int(round(x0 + rstart * ppn)), excl, 0, 228)
        if not cl:
            print("no start for", name); continue
        y0 = cl[0]
        inward = trace(m, x0, ppn, ymap, rstart, 0.1, 0.05, y0, excl, 16)
        outward = trace(m, x0, ppn, ymap, rstart + 0.05, 4.0, 0.05, y0, excl, 16)
        res[name] = sorted(inward + outward)
    return res


if __name__ == "__main__" and True:
    d = json.load(open("replication_plan/digitized.json"))
    d["fig5A"] = fig5a()
    json.dump(d, open("replication_plan/digitized.json", "w"))
    for k, v in d["fig5A"].items():
        print(k, [(round(r, 2), round(w, 1)) for r, w in v[::6]])


def fig3d():
    im = load("raw-000.png")
    x0, ppn = 430.5, (738.5 - 430.5) / 3
    ymap = lambda y: (672.0 - y) / 5.2
    excl = [(540, 735, 525, 600)]
    m = mask_color(im, "black") | (  # coloured markers lie on the curve: count them as curve
        (im[..., 2] > 100) & (im[..., 0] < 120))
    m = mask_color(im, "black")
    c0 = int(round(x0 + 2.6 * ppn))
    cl = first_row(m, c0, excl, 430, 668)
    y0 = min(cl, key=lambda v: v)
    inward = trace(m, x0, ppn, ymap, 2.6, 0.1, 0.025, y0, excl, 14)
    outward = trace(m, x0, ppn, ymap, 2.625, 3.0, 0.025, y0, excl, 14)
    return {"reference": sorted(inward + outward)}


if __name__ == "__main__":
    d = json.load(open("replication_plan/digitized.json"))
    d["fig3D"] = fig3d()
    json.dump(d, open("replication_plan/digitized.json", "w"))
    v = d["fig3D"]["reference"]
    print("fig3D", [(round(r, 2), round(w, 1)) for r, w in v[::8]])
