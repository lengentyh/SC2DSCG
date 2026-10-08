"""Synthetic checks on the matcher: every criterion must be able to FAIL."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from motif_presence import MOTIFS, VARIANTS, find_matches, inplane_metric

C = 33.5727
TET = inplane_metric(4.0, 4.0, 90.0)
HEX = inplane_metric(5.0, 5.0, 120.0)


def run(motif, xy, z, el, mode="exact", variant="V2", cell=TET, c=C):
    return find_matches(np.array(xy, float), np.array(z, float), el, cell, c,
                        MOTIFS[motif], VARIANTS[variant], mode)


def check(name, got, want):
    ok = (got == want)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  (got {got}, want {want})")
    assert ok, name


print("cuprate, exact")
# textbook CuO2 plane at the standard origin, all atoms coplanar
check("at origin", bool(run("cuprate", [(0,0),(.5,0),(0,.5)], [.5,.5,.5], ["Cu","O","O"])), True)
# same plane translated by (1/2,1/2): V2 must find it, V0 must not
sh = [(.5,.5),(0,.5),(.5,0)]
check("shifted, V2", bool(run("cuprate", sh, [.5,.5,.5], ["Cu","O","O"])), True)
check("shifted, V0", bool(run("cuprate", sh, [.5,.5,.5], ["Cu","O","O"], variant="V0")), False)
# wrong species
check("wrong species", bool(run("cuprate", [(0,0),(.5,0),(0,.5)], [.5,.5,.5], ["Ni","O","O"])), False)
# O pushed out of the layer: dz = 0.02 frac = 0.67 A > 0.5 A
check("z too far", bool(run("cuprate", [(0,0),(.5,0),(0,.5)], [.5,.52,.5], ["Cu","O","O"])), False)
# dz = 0.01 frac = 0.336 A < 0.5 A
check("z inside", bool(run("cuprate", [(0,0),(.5,0),(0,.5)], [.5,.51,.5], ["Cu","O","O"])), True)
# only one O present
check("missing O", bool(run("cuprate", [(0,0),(.5,0)], [.5,.5], ["Cu","O"])), False)
# in-plane off by 0.3 A: V2 (exact) misses, V3 (0.5 A) finds
off = [(0,0),(.5+0.3/4.0,0),(0,.5)]
check("0.3 A off, V2", bool(run("cuprate", off, [.5]*3, ["Cu","O","O"])), False)
check("0.3 A off, V3", bool(run("cuprate", off, [.5]*3, ["Cu","O","O"], variant="V3")), True)

print("cuprate, any_pattern")
# Ni + S + S is an A/B/B pattern -> hit under pattern, miss under exact
check("NiS2 pattern", bool(run("cuprate", [(0,0),(.5,0),(0,.5)], [.5]*3, ["Ni","S","S"], mode="pattern")), True)
check("NiS2 exact", bool(run("cuprate", [(0,0),(.5,0),(0,.5)], [.5]*3, ["Ni","S","S"])), False)
# all three the same element violates A != B
check("all same", bool(run("cuprate", [(0,0),(.5,0),(0,.5)], [.5]*3, ["Ni","Ni","Ni"], mode="pattern")), False)
# the two B sites must agree with each other
check("B sites differ", bool(run("cuprate", [(0,0),(.5,0),(0,.5)], [.5]*3, ["Ni","S","Se"], mode="pattern")), False)

print("lieb_au")
check("Au lieb exact", bool(run("lieb_tetra_au", [(0,0),(.5,0),(0,.5)], [.5]*3, ["Au"]*3)), True)
check("Nb lieb exact", bool(run("lieb_tetra_au", [(0,0),(.5,0),(0,.5)], [.5]*3, ["Nb"]*3)), False)
check("Nb lieb uniform", bool(run("lieb_tetra_au", [(0,0),(.5,0),(0,.5)], [.5]*3, ["Nb"]*3, mode="pattern")), True)
check("mixed uniform", bool(run("lieb_tetra_au", [(0,0),(.5,0),(0,.5)], [.5]*3, ["Nb","Nb","Ta"], mode="pattern")), False)

print("kagome (anchor = (1/2,1/2))")
kag = [(.5,0),(0,.5),(.5,.5)]
check("V kagome", bool(run("kagome", kag, [.5]*3, ["V"]*3, cell=HEX)), True)
# anchor is site 2 = (1/2,1/2). Put the OTHER two at +-0.4 A from it: both pass,
# even though they are 0.8 A apart from each other -- anchor-relative by design.
d = 0.4 / C
check("anchor-relative ok", bool(run("kagome", kag, [.5-d,.5+d,.5], ["V"]*3, cell=HEX)), True)
# now move site 0 to 0.6 A from the anchor -> fail
d2 = 0.6 / C
check("anchor-relative fail", bool(run("kagome", kag, [.5-d2,.5,.5], ["V"]*3, cell=HEX)), False)
check("Nb kagome uniform", bool(run("kagome", kag, [.5]*3, ["Nb"]*3, mode="pattern", cell=HEX)), True)

print("distinctness and extras")
# a 4th spectator atom must not break anything
check("spectator", bool(run("cuprate", [(0,0),(.5,0),(0,.5),(.25,.25)], [.5]*4, ["Cu","O","O","K"])), True)
# two independent CuO2 planes stacked 3 A apart -> 2 distinct matches
dz = 3.0 / C
m = run("cuprate", [(0,0),(.5,0),(0,.5)]*2, [.5]*3 + [.5+dz]*3, ["Cu","O","O"]*2)
check("two layers -> 2 matches", len(m), 2)

print("\nALL SYNTHETIC CHECKS PASSED")
