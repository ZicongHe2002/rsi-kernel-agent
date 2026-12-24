"""Reference fixtures, not a production scheduler or device benchmark."""
from collections import Counter
from decimal import Decimal as D
from itertools import combinations, product

DATA = """H01|257 383 509 641 769 421 557 559 263 389 521 647 773 431 563 509|1.630353125|1.469745|1.469835625|1.402385625|1|1
H02|321 353 622 401 494 30 644 515 636 1576 194 1260 220 388 453 85|1.901153125|1.60743625|1.607775625|1.544014375|1|1
H03|110 82 1315 283 1004 1501 693 282 967 1065 815 75|1.875280625|1.7546125|1.754421875|1.690489375|1|1
H04|613 393 351 1601 627 829 1091 1458 539 690|1.937450625|1.7965075|1.796199375|1.739245|1|1
H05|2501 1140 473 95 273 2772 938|2.569438125|2.478934375|2.478824375|2.51394875|1|0
H06|3162 883 902 1918 1024 303|2.61070375|2.4289275|2.4290725|2.465796875|1|0
H07|6206 1150 504 332|4.343215625|4.2487975|4.24888|4.5910525|1|0
H08|2277 5915|4.06481125|3.971366875|3.97179375|4.30222875|1|0
H09|624 1004 845 130 245 451 55 717 895 161 3065|2.137983125|1.935595|1.935665|1.93232875|1|0
H10|1365 174 288 377 403 266 123 28 456 428 110 607 637 620 537 130 1643|1.83199|1.639183125|1.63924625|1.59345|1|1
H11|342 2945 3904 1001|3.445646875|3.296845|3.296375|3.43288625|1|0
H12|8192|5.85807625|5.731085|5.73097125|6.42492125|1|0
H13|770 780 435 222 863 515 737 277 2823 104 666|2.3147675|2.17872875|2.178626875|2.1741375|1|0
H14|239 730 2404 727 1398 331 194 250 608 385 402 524|2.068464375|1.963253125|1.96313875|1.932620625|1|0
H15|137 1084 395 482 1919 683 1508 580 137 834 113 320|1.999388125|1.84551|1.8455525|1.788134375|1|1
H16|184 8008|5.933834375|5.793555|5.794020625|6.425655|1|0"""

def history():
    rows = {}
    for line in DATA.splitlines():
        k, s, g, m6, m7, f, g_pass, f_pass = line.split("|")
        rows[k] = dict(lengths=tuple(map(int, s.split())), g12=D(g), r6=D(m6),
                       r7=D(m7), f16=D(f), g_pass=int(g_pass), f_pass=int(f_pass))
    return rows

def probes():
    rows = {}
    for j, flags in enumerate(product((0, 1), repeat=4)):
        rows[f"M{j:02d}"] = tuple(
            n for bit in flags for n in
            ((1792, 128, 128) if bit else (128, 1792, 128))
        )
    for i, units in enumerate((
        (5,13,17,1,1,3,1,3,6,2,1,11),
        (3,1,6,5,17,13,11,1,2,1,1,3),
        (3,11,17,3,2,1,5,1,6,1,13,1),
        (3,17,13,1,1,11,1,6,1,5,3,2),
    )):
        rows["X" + "ABCD"[i]] = tuple(n * 128 for n in units)
    x = [384,1024,256,896,128,384,896,256,1664,1792,384,128]
    rows["T1"] = tuple(x)
    x[:2] = [128,1280]
    rows["T2"] = tuple(x)
    for j, (a, b) in enumerate(((3,11), (2,8), (8,9)), start=3):
        x[a-1], x[b-1] = x[b-1], x[a-1]
        rows[f"T{j}"] = tuple(x)
    return rows

def oracle(lengths):
    if (not lengths or any(type(n) is not int or n <= 0 for n in lengths)
            or sum(lengths) != 8192):
        raise ValueError("invalid packed input")
    count = Counter()
    start = 0
    for n in lengths:
        for q in range(start, start + n):
            for kblock in range(start // 512, q // 512 + 1):
                lo = max(start, kblock * 512)
                hi = min(q + 1, (kblock + 1) * 512)
                count[q // 512, kblock] += hi - lo
        start += n
    active = frozenset(count)
    full = frozenset(k for k, v in count.items() if v == 512 * 512)
    n, f = len(active), len(full)
    u = 4 * 96 * 128 * sum(count.values())
    assert u == 24576 * sum(v * (v+1) for v in lengths)
    assert all(0 < v <= 512 * 512 for v in count.values())
    assert not any((q, q) in full for q in range(16))
    bits = "".join(str(int(v)) for v in (8*f < n, f <= 4, n <= 40, u < 235_000_000_000))
    return dict(n=n, f=f, useful=u, scheduled=n*512*512*4*96*128,
                active=active, full=full, bits=bits)

def separates(vectors):
    return len(set(zip(*vectors))) == 4

def check():
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    h, p = history(), probes()
    layouts = {k:r["lengths"] for k, r in h.items()}
    layouts.update(p)
    assert len(h) == 16 and len(p) == 25 and len(set(layouts.values())) == 41
    o = {k:oracle(v) for k,v in layouts.items()}
    groups = [list(h)] + [[k for k in p if k.startswith(s)] for s in ("M","X","T")]
    totals = [(sum(o[k]["n"] for k in g), sum(o[k]["f"] for k in g)) for g in groups]
    assert totals == [(999,454), (640,128), (160,30), (193,23)]
    assert all(o[k]["bits"] == str(r["f_pass"])*4 for k,r in h.items())
    assert sum(r["g_pass"] for r in h.values()) == 16
    assert sum(r["f_pass"] for r in h.values()) == 6
    assert sum(r["f16"] < r["r7"] for r in h.values()) == 9
    sums = [sum(r[x] for r in h.values()) for x in ("g12","r6","r7","f16")]
    assert sums == list(map(D,("46.522556875","44.1400825","44.140399375","45.953295")))
    g, m6, m7, f = sums
    def pct(ratio):
        return (100 * ratio).quantize(D("0.01"))
    assert pct(1-m6/g) == D("5.12") and pct(1-f/m7) == D("-4.11")
    assert pct(max(r["f16"]/r["r7"]-1 for r in h.values())) == D("12.11")
    assert o["H01"]["useful"] == 111872507904 and o["H12"]["useful"] == 1649468768256
    def bound_ms(k):
        return 1000 * max(D(o[k]["useful"])/D("917.504e12"), D(805306368)/D("1638e9"))
    assert pct(bound_ms("H01")/h["H01"]["r6"]) == D("33.45")
    assert pct(sum(bound_ms(k) for k in h)/m6) == D("26.62")
    m, x, t = groups[1:]
    assert len({o[k]["active"] for k in m}) == 1
    assert Counter(o[k]["f"] for k in m) == {4:1,6:4,8:6,10:4,12:1}
    assert {(o[k]["useful"],o[k]["scheduled"]) for k in m} == {(319102648320,515396075520)}
    assert [(o[k]["n"],o[k]["f"]) for k in x] == [(37,5),(37,10),(43,5),(43,10)]
    assert {o[k]["useful"] for k in x} == {268368347136}
    assert [o[k]["bits"] for k in t] == ["1111","1110","1100","1000","0000"]
    assert [o[k]["useful"] for k in t] == [227297722368] + [238572011520]*4
    assert [(o[k]["n"],o[k]["f"]) for k in t] == [(35,4),(35,4),(41,4),(41,5),(41,6)]
    assert all(o["T1"][k] == o["T2"][k] for k in ("active","full"))
    assert len({tuple(sorted(p[k])) for k in t[1:]}) == 1
    vectors = [o[k]["bits"] for k in m + x]
    assert [sum(separates(z) for z in combinations(vectors,j)) for j in (1,2,3)] == [0,0,17]
    for bad in ((), (8191,), (0,8192), (True,8191), (8193,-1)):
        try:
            oracle(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert len(p)*6*2*20 == 6000
    assert 8*2*3*2*4*20 + 8*2*2*2*7*20 == 16640
    print("PASS: 16 historical + 25 structural layouts; minimum separating subset = 3")
    print("PASS: G12->R6 +5.12%, R7->F16 -4.11%; no device performance inferred")

if __name__ == "__main__":
    check()
