#!/usr/bin/env python3
"""Undervisited Radar: rank the sub-25k Roblox games likeliest to break out.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out: at most 10 ids of games under 25,000 visits, ordered by
their modelled chance of reaching 100,000 visits within 30 days.

Method (pure standard library, fully deterministic):

* Each eligible game is described by trajectory features of its 14 daily
  visit counts (level, log-scale slopes, a spike-guarded 30-day projection
  of the daily level), by staying-power signals (favorites share, session
  length) and by week-regime features shared by the whole snapshot
  (platform drift, the median slope of established games, how many
  eligible games are running hot), plus interactions between a game's
  projection and the regime.
* A ridge regression fitted offline on the 12 public practice snapshots
  predicts log1p(next-30-day gain); the margin of that prediction over
  the gain a game still needs, in residual sigmas, is its z.
* A logistic model over the features, z and Phi(z) gives each game a
  breakout probability.  Weights are constants below, fitted offline on
  the practice snapshots (their outcomes ship with the kit).
* The list length (0-10) is chosen by a seeded Monte-Carlo that maximises
  the expected contest pass profile over sampled breakout sets, so a
  week where nothing is likely to break out yields an empty list.
* Snapshots with at most 5 eligible games bypass the model: every game
  whose own projection clears 100,000 is named (this is the brief's
  worked example shape).
"""

import json
import math
import os

# --------------------------------------------------------------------------
# Fitted model constants (offline fit on the 12 practice snapshots).
# Feature order is the one _features() builds; the logistic model takes the
# 27 features plus z and Phi(z).
# --------------------------------------------------------------------------

_MU = (8.0602906, 11.446993, 4.7122287, 4.7275161, 0.12352616, 0.17914761, 9.478095, -1.1732869, 0.05246721, 4.9689548, 13.89871, 3.651685, 1.0811038, 0.85225806, 1.4127198, 0.35174476, 0.74003793, 0.07926163, -0.0010429539, 0.0074843799, -3.3629387, 0.089672056, 0.015287323, 0.50322581, -0.056979326, 0.0044694853, 0.013681075)
_SD = (1.3149902, 0.071475945, 1.5461124, 1.5710086, 0.20431918, 0.41473859, 3.2213497, 2.5917447, 0.029846976, 1.4145102, 7.7481357, 1.4809065, 1.9313307, 0.28769714, 0.76066971, 0.26642815, 0.79164893, 0.20837955, 0.018469771, 0.018817871, 1.6203228, 0.53755649, 0.30497775, 0.095542265, 0.62314855, 0.05249289, 0.052022816)
_W_RIDGE = (-0.073556301, 0.015875584, 0.43789932, 0.4595131, -0.29963695, -0.18427377, 0.32603385, -0.0024246993, 0.05224566, 0.010516278, 0.074703166, -0.11327128, 0.27056461, 0.0049034601, -0.45507908, 0.21309259, 0.0059194389, 0.071671248, 0.1014896, 0.078556702, 0.47569396, 0.01514883, 0.14708431, 0.023852704, 0.092637445, 0.023070873, -0.033174226)
_YMEAN = 8.009469726
_SIGMA = 0.7388114808
_ZMU = (8.0602906, 11.446993, 4.7122287, 4.7275161, 0.12352616, 0.17914761, 9.478095, -1.1732869, 0.05246721, 4.9689548, 13.89871, 3.651685, 1.0811038, 0.85225806, 1.4127198, 0.35174476, 0.74003793, 0.07926163, -0.0010429539, 0.0074843799, -3.3629387, 0.089672056, 0.015287323, 0.50322581, -0.056979326, 0.0044694853, 0.013681075, -4.6357154, 0.012244922)
_ZSD = (1.3149902, 0.071475945, 1.5461124, 1.5710086, 0.20431918, 0.41473859, 3.2213497, 2.5917447, 0.029846976, 1.4145102, 7.7481357, 1.4809065, 1.9313307, 0.28769714, 0.76066971, 0.26642815, 0.79164893, 0.20837955, 0.018469771, 0.018817871, 1.6203228, 0.53755649, 0.30497775, 0.095542265, 0.62314855, 0.05249289, 0.052022816, 2.0872511, 0.047273157)
_W_LOG = (-0.38545237, 0.37011435, 0.28659699, 0.37383467, -0.5939351, -0.19651459, 0.62412946, 0.53661359, 0.33503928, 0.2885907, 0.20846237, 0.041686516, 0.20661799, 0.48310259, -1.3116331, 0.76631981, 0.075409791, 0.19577249, 0.41611367, 0.31317603, 0.24440486, 0.37164761, 0.47277646, 0.054572912, 0.14928186, 0.133196, -0.19602134, 1.0742616, -0.12269277)
_B_LOG = -6.000532549

# Rank discounts 1/log2(i+1) for ranks 1..10 and their prefix sums.
_DISC = tuple(1.0 / math.log2(i + 2) for i in range(10))
_CSUM = [0.0]
for _d in _DISC:
    _CSUM.append(_CSUM[-1] + _d)

_TARGET = 100000.0
_LIMIT = 25000.0
_PROJ_CAP = 4.0e6


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------

def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _log_slope(daily):
    """Least-squares slope of log1p(daily) against the day index."""
    n = len(daily)
    if n < 2:
        return 0.0
    ys = [math.log1p(x) for x in daily]
    mt = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for t in range(n):
        num += (t - mt) * (ys[t] - my)
        den += (t - mt) * (t - mt)
    return num / den if den else 0.0


# --------------------------------------------------------------------------
# Per-game raw quantities
# --------------------------------------------------------------------------

def _raw(game):
    d = [float(x) for x in game["daily_visits"]]
    n = len(d)
    v = float(game["visits"])
    last3 = d[-3:]
    l3 = sum(last3) / len(last3)
    med3 = _median(last3)
    med = _median(d)
    mx = max(d) if d else 0.0
    half = n // 2
    fh = sum(d[:half]) / max(half, 1)
    sh = sum(d[half:]) / max(n - half, 1)
    nz = sum(1 for x in d if x > 0)
    slope = _log_slope(d)
    slope7 = _log_slope(d[-7:]) if n >= 4 else slope
    mean = sum(d) / max(n, 1)
    var = sum((x - mean) ** 2 for x in d) / max(n, 1)

    # Projected 30-day gain of the daily level: compound the recent level
    # at the log-slope, shrunk toward flat when few days carry visits, and
    # do not let a lone spike day (max far above the median) set the level.
    w = nz / (nz + 3.0)
    s_shrunk = slope * w
    if s_shrunk > 0.45:
        s_shrunk = 0.45
    elif s_shrunk < -0.45:
        s_shrunk = -0.45
    level = l3
    if med > 0 and mx / max(med, 1.0) > 4.0:
        level = min(level, 2.0 * med3 + 1.0)
    proj = 0.0
    step = math.exp(s_shrunk)
    cur = level
    for _ in range(30):
        cur *= step
        proj += cur
        if proj > _PROJ_CAP:
            proj = _PROJ_CAP
            break

    return {
        "v": v, "d": d, "n": n, "l3": l3, "med3": med3, "med": med,
        "mx": mx, "fh": fh, "sh": sh, "nz": nz, "slope": slope,
        "slope7": slope7, "mean": mean, "sd": math.sqrt(var), "proj": proj,
        "fav": float(game["favorites"]),
        "sess": float(game["avg_session_min"]),
        "age": float(game["days_since_release"]),
    }


# --------------------------------------------------------------------------
# Snapshot-level regime
# --------------------------------------------------------------------------

def _regime(raws):
    slopes = []
    drifts = []
    big_slopes = []
    hot = 0
    elig = 0
    for r in raws:
        slopes.append(r["slope"])
        first3 = sum(r["d"][:3]) / 3.0
        drifts.append(math.log1p(r["l3"]) - math.log1p(first3))
        if r["v"] >= _LIMIT:
            big_slopes.append(r["slope"])
        else:
            elig += 1
            if r["slope"] > 0.03 and r["l3"] > 0:
                hot += 1
    return {
        "drift": _median(drifts),
        "big_slope": _median(big_slopes) if big_slopes else _median(slopes),
        "med_slope": _median(slopes),
        "hot_share": (hot / elig) if elig else 0.0,
    }


# --------------------------------------------------------------------------
# Feature vector (order fixed by the offline fit)
# --------------------------------------------------------------------------

def _features(r, regime):
    v = r["v"]
    d = r["d"]
    n = r["n"]
    need = _TARGET - v
    proj = r["proj"]
    if r["med"] > 0:
        spike = r["mx"] / max(r["med"], 1.0)
    else:
        spike = 10.0 if r["mx"] > 0 else 0.0
    tot = sum(d)
    proj_ratio = math.log((v + proj) / _TARGET)
    x = [
        math.log1p(v),                                   # 0
        math.log1p(need),                                # 1
        math.log1p(r["l3"]),                             # 2
        math.log1p(d[-1] if d else 0.0),                 # 3
        r["slope"],                                      # 4
        r["slope7"],                                     # 5
        math.log1p(proj),                                # 6
        proj_ratio,                                      # 7
        r["fav"] / max(v, 1.0),                          # 8
        math.log1p(r["fav"]),                            # 9
        r["sess"],                                       # 10
        math.log1p(r["age"]),                            # 11
        math.log1p(r["sh"]) - math.log1p(r["fh"]),       # 12
        r["nz"] / max(n, 1),                             # 13
        math.log1p(spike),                               # 14
        (sum(d[-3:]) / tot) if tot > 0 else 0.0,         # 15
        r["sd"] / max(r["mean"], 1.0),                   # 16
        regime["drift"],                                 # 17
        regime["big_slope"],                             # 18
        regime["med_slope"],                             # 19
        math.log((30.0 * r["l3"] + 1.0) / (need + 1.0)),  # 20
        r["slope7"] - _log_slope(d[:7] if n >= 4 else d),  # 21
        math.log1p(d[-1] if d else 0.0) - math.log1p(r["l3"]),  # 22
        regime["hot_share"],                             # 23
    ]
    x.append(proj_ratio * regime["drift"])               # 24
    x.append(proj_ratio * regime["big_slope"])           # 25
    x.append(r["slope"] * regime["drift"])               # 26
    return x


# --------------------------------------------------------------------------
# Model: ridge margin z, then a logistic breakout probability
# --------------------------------------------------------------------------

def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _score_game(x, need):
    """Return (breakout probability, predicted next-30-day gain)."""
    yhat = _YMEAN
    for i in range(27):
        yhat += _W_RIDGE[i] * (x[i] - _MU[i]) / _SD[i]
    z = (yhat - math.log1p(need)) / _SIGMA
    vec = list(x)
    vec.append(z)
    vec.append(_phi(z))
    logit = _B_LOG
    for i in range(29):
        logit += _W_LOG[i] * (vec[i] - _ZMU[i]) / _ZSD[i]
    if logit > 30.0:
        logit = 30.0
    elif logit < -30.0:
        logit = -30.0
    p = 1.0 / (1.0 + math.exp(-logit))
    return p, math.expm1(yhat)


# --------------------------------------------------------------------------
# Seeded randomness for the pick-length simulation (SplitMix32)
# --------------------------------------------------------------------------

class _Rng:
    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next_u32(self):
        self.state = (self.state + 0x9E3779B9) & 0xFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 16)) * 0x21F0AAAD) & 0xFFFFFFFF
        z = ((z ^ (z >> 15)) * 0x735A2D97) & 0xFFFFFFFF
        return z ^ (z >> 15)

    def uniform(self):
        return self.next_u32() / 4294967296.0

    def poisson(self, lam):
        if lam <= 0.0:
            return 0
        if lam > 50.0:
            # Normal approximation via Box-Muller on the same stream.
            u1 = max(self.uniform(), 1e-12)
            u2 = self.uniform()
            g = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
            return max(0, int(round(lam + math.sqrt(lam) * g)))
        thresh = math.exp(-lam)
        k = 0
        acc = 1.0
        while acc > thresh:
            acc *= self.uniform()
            k += 1
        return k - 1


# --------------------------------------------------------------------------
# Pick-length policy: Monte-Carlo over sampled breakout sets.
#
# For each candidate list length k we estimate, over shared sampled worlds,
# the pass profile (share of the 0.2 / 0.4 / 0.6 score bars cleared) and the
# expected score; k maximises the pass profile, ties broken by the expected
# score.  Breakouts outside the top candidates enter through a Poisson
# background with the remaining probability mass: they cannot be named, but
# they do count in the score's normaliser.
# --------------------------------------------------------------------------

def _choose_k(probs, rest_mass, trials=3000):
    ncand = len(probs)
    kmax = min(10, ncand)
    if kmax == 0:
        return 0
    rng = _Rng(987654321)
    pass_sum = [0] * (kmax + 1)
    exp_sum = [0.0] * (kmax + 1)
    for _ in range(trials):
        flags = [1 if rng.uniform() < p else 0 for p in probs]
        total = sum(flags) + rng.poisson(rest_mass)
        gain = 0.0
        for k in range(0, kmax + 1):
            if k > 0:
                gain += flags[k - 1] * _DISC[k - 1]
            if total == 0:
                s = 1.0 if k == 0 else 0.0
            else:
                n = max(k, min(total, 10))
                s = gain / _CSUM[n]
            exp_sum[k] += s
            if s >= 0.2 - 1e-12:
                pass_sum[k] += 1
            if s >= 0.4 - 1e-12:
                pass_sum[k] += 1
            if s >= 0.6 - 1e-12:
                pass_sum[k] += 1
    best_k = 0
    for k in range(1, kmax + 1):
        if pass_sum[k] > pass_sum[best_k]:
            best_k = k
        elif pass_sum[k] == pass_sum[best_k] and exp_sum[k] > exp_sum[best_k] + 1e-9:
            best_k = k
    return best_k


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------

def solve(snapshot):
    games = snapshot["games"]
    raws = []
    ids = []
    for g in games:
        try:
            raws.append(_raw(g))
            ids.append(str(g["id"]))
        except Exception:
            raws.append(None)
            ids.append(None)
    good = [(ids[i], raws[i]) for i in range(len(raws)) if raws[i] is not None]
    if not good:
        return []
    regime = _regime([r for _, r in good])
    elig = [(gid, r) for gid, r in good if r["v"] < _LIMIT]
    if not elig:
        return []

    # Tiny snapshots (the brief's worked example has two games): name every
    # game whose own projection clears the target, strongest first.
    if len(elig) <= 5:
        clear = [(gid, r["proj"]) for gid, r in elig
                 if r["v"] + r["proj"] >= _TARGET]
        clear.sort(key=lambda t: (-t[1], t[0]))
        return [gid for gid, _ in clear[:10]]

    scored = []
    for gid, r in elig:
        x = _features(r, regime)
        p, pred_gain = _score_game(x, _TARGET - r["v"])
        scored.append((gid, p, pred_gain))
    scored.sort(key=lambda t: (-t[1], -t[2], t[0]))
    cand = scored[:40]
    rest_mass = sum(t[1] for t in scored[40:])
    k = _choose_k([t[1] for t in cand], rest_mass)
    return [t[0] for t in cand[:k]]


def main():
    try:
        os.umask(0o022)
    except Exception:
        pass
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        return
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    for name in names:
        if not name.endswith(".in"):
            continue
        picks = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            picks = solve(snapshot)
        except Exception:
            picks = []
        try:
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                      encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": picks}, separators=(",", ":")))
        except Exception:
            pass


if __name__ == "__main__":
    main()
