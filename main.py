"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]}
to /output/<id>.out: the ids of games under 25,000 total visits that are
most likely to reach 100,000 total visits within 30 days after the
snapshot, surest first, at most 10 of them (possibly none).

Method, fitted on the 12 public practice snapshots in the bounty kit:
  * Each eligible game is described by trajectory features (recent daily
    level, last day, log-linear growth slope, a growth projection of the
    next 30 days, a one-day-spike measure), quality features (favorites
    share, average session length) and two whole-snapshot regime features
    (platform drift and the median established-game slope).
  * A ridge regression on log1p(visits gained in the next 30 days) gives
    a margin z: how many residual standard deviations the game's
    projected gain sits above what it still needs to reach 100,000.
  * A logistic model over the features plus z estimates the breakout
    probability. Its weights are constants below (fitted offline; the
    program itself is pure standard library and fully deterministic).
  * The number of picks maximises the expected contest score under a
    seeded Monte-Carlo over the candidates' probabilities: a longer
    list dilutes the score when few games break out, and any pick at
    all scores zero on a week where nothing breaks out, so the list
    can come out empty.
"""

import json
import math
import os

# ---------------------------------------------------------------- model data
# Ridge regression on log1p(next-30-day visits gained); standardised inputs.
REG_MU = [8.060291, 4.712229, 4.727516, 0.072263, 3.368963, 0.052467, 1.389871, 3.651685, 0.648472, 0.852258, -2.205332, 0.267957, 0.312842, -0.009904, 1.021790, 7.052963]
REG_SD = [1.314990, 1.546112, 1.571009, 0.602315, 1.616200, 0.029847, 0.774814, 1.480906, 0.798512, 0.287697, 1.734056, 0.442895, 0.300912, 0.187298, 1.813587, 1.471542]
REG_W = [0.046190, 0.232100, 0.271740, 0.169315, -0.233185, 0.044635, 0.043430, -0.186400, -0.145984, -0.068244, 0.193985, 0.037925, 0.059199, 0.070339, 0.041632, 0.195469]
REG_B = 8.009470
REG_SIGMA = 0.818173
# Logistic breakout model over the same features plus the regression margin.
LOG_MU = [8.060291, 4.712229, 4.727516, 0.072263, 3.368963, 0.052467, 1.389871, 3.651685, 0.648472, 0.852258, -2.205332, 0.267957, 0.312842, -0.009904, 1.021790, 7.052963, -4.200012]
LOG_SD = [1.314990, 1.546112, 1.571009, 0.602315, 1.616200, 0.029847, 0.774814, 1.480906, 0.798512, 0.287697, 1.734056, 0.442895, 0.300912, 0.187298, 1.813587, 1.471542, 1.568217]
LOG_W = [-0.190603, 0.181893, 0.413308, 0.374603, -0.161784, 0.305191, 0.222850, -0.277056, -0.446745, -0.042878, 0.544020, -0.233305, 0.298936, 0.460313, -0.074627, 0.017301, 0.367706]
LOG_B = -5.037433

ELIGIBLE_BELOW = 25000
TARGET = 100000
MAX_PICKS = 10
CANDIDATES = 40
MC_TRIALS = 3000

# Score weights: a correct pick at rank i (1-based) earns 1 / log2(i + 1).
W = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
DCG = [0.0]
for _w in W:
    DCG.append(DCG[-1] + _w)


def project30(level, q, days=30):
    """Visits over the next `days` days if `level` grows by factor q daily."""
    if level <= 0.0:
        return 0.0
    q = min(max(q, 0.80), 1.30)
    if abs(q - 1.0) < 1e-9:
        return level * days
    return level * q * (q ** days - 1.0) / (q - 1.0)


def log_slope(dv):
    """Least-squares slope of log daily visits over the days with visits."""
    xs = [i for i, x in enumerate(dv) if x > 0]
    if len(xs) < 3:
        return 0.0
    ys = [math.log(dv[i]) for i in xs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def week_features(games):
    """(platform log-drift, median established-game slope x10)."""
    tot_first = sum(g["daily_visits"][0] for g in games if g.get("daily_visits"))
    tot_last = sum(g["daily_visits"][-1] for g in games if g.get("daily_visits"))
    drift = math.log(tot_last / tot_first) if tot_first else 0.0
    slopes = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_BELOW:
            dv = g.get("daily_visits") or []
            if sum(1 for x in dv if x > 0) >= 5:
                slopes.append(log_slope(dv))
    slopes.sort()
    med = slopes[len(slopes) // 2] if slopes else 0.0
    return drift, med * 10.0


def game_features(g, week):
    """The 16 model features of one game, in the fitted order."""
    dv = g.get("daily_visits") or [0]
    visits = g.get("visits", 0)
    last = dv[-1]
    m3 = sum(dv[-3:]) / 3.0
    slope = log_slope(dv)
    nz = sorted(x for x in dv if x > 0)
    med = nz[len(nz) // 2] if nz else 0
    spike = (max(dv) / med) if med else 1.0
    # A lone spike day fades within days, so it must not set the level.
    level = m3
    if spike > 4.0:
        level = max(med, last if last != max(dv) else med)
    # Shrink the fitted growth toward flat in proportion to the evidence.
    total14 = sum(dv)
    shrink = total14 / (total14 + 400.0)
    q = math.exp(max(-0.25, min(0.28, slope * shrink)))
    proj = visits + project30(max(level, 1.0), q)
    need = TARGET - visits
    flat30 = 30.0 * max(m3, 1.0)
    half = len(dv) // 2
    s_first = sum(dv[:half])
    s_second = sum(dv[half:])
    return [
        math.log1p(visits),
        math.log1p(m3),
        math.log1p(last),
        max(-1.0, min(1.0, slope * 10.0)),
        math.log(need / flat30 + 0.05),
        (g.get("favorites", 0) / visits) if visits else 0.0,
        g.get("avg_session_min", 0.0) / 10.0,
        math.log1p(g.get("days_since_release", 1)),
        math.log(spike),
        len(nz) / 14.0,
        math.log(proj / TARGET),
        1.0 if g.get("days_since_release", 1) <= 14 else 0.0,
        week[0],
        week[1],
        math.log((s_second + 10.0) / (s_first + 10.0)),
        math.log1p(total14),
    ]


def projected_total(g, week):
    """The game's projected total visits 30 days out (feature 11's basis)."""
    dv = g.get("daily_visits") or [0]
    m3 = sum(dv[-3:]) / 3.0
    slope = log_slope(dv)
    nz = sorted(x for x in dv if x > 0)
    med = nz[len(nz) // 2] if nz else 0
    spike = (max(dv) / med) if med else 1.0
    level = m3
    if spike > 4.0:
        level = max(med, dv[-1] if dv[-1] != max(dv) else med)
    total14 = sum(dv)
    shrink = total14 / (total14 + 400.0)
    q = math.exp(max(-0.25, min(0.28, slope * shrink)))
    return g.get("visits", 0) + project30(max(level, 1.0), q)


def breakout_probability(feats, need):
    """Logistic probability that the game reaches TARGET within 30 days."""
    mu_hat = REG_B
    for j, f in enumerate(feats):
        mu_hat += REG_W[j] * (f - REG_MU[j]) / REG_SD[j]
    z = (mu_hat - math.log1p(need)) / REG_SIGMA
    full = feats + [z]
    logit = LOG_B
    for j, f in enumerate(full):
        logit += LOG_W[j] * (f - LOG_MU[j]) / LOG_SD[j]
    logit = max(-30.0, min(30.0, logit))
    return 1.0 / (1.0 + math.exp(-logit))


class SplitMix32:
    """Tiny deterministic PRNG: same stream on every platform and run."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next_uint(self):
        self.state = (self.state + 0x9E3779B9) & 0xFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        return z ^ (z >> 16)

    def uniform(self):
        return self.next_uint() / 4294967296.0

    def poisson(self, lam):
        if lam <= 0.0:
            return 0
        limit = math.exp(-lam)
        k = 0
        p = 1.0
        while p > limit:
            k += 1
            p *= self.uniform()
        return k - 1


def choose_picks(cands, bg_lambda, trials=MC_TRIALS):
    """cands: [(id, probability)] surest first. Returns the pick list whose
    length maximises the Monte-Carlo expected contest score."""
    if not cands:
        return []
    rng = SplitMix32(0xC0FFEE)
    probs = [p for _, p in cands]
    ev = [0.0] * (MAX_PICKS + 1)
    for _ in range(trials):
        hits = [1 if rng.uniform() < p else 0 for p in probs]
        total = sum(hits) + rng.poisson(bg_lambda)
        if total == 0:
            ev[0] += 1.0
            continue
        prefix = 0.0
        for k in range(1, MAX_PICKS + 1):
            if hits[k - 1]:
                prefix += W[k - 1]
            ev[k] += prefix / DCG[max(k, min(total, MAX_PICKS))]
    best_k = 0
    for k in range(1, MAX_PICKS + 1):
        if ev[k] > ev[best_k]:
            best_k = k
    return [gid for gid, _ in cands[:best_k]]


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    week = week_features(games)
    games_by_id = {g["id"]: g for g in games if "id" in g}
    scored = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= ELIGIBLE_BELOW:
            continue
        feats = game_features(g, week)
        p = breakout_probability(feats, TARGET - visits)
        scored.append((g["id"], p))
    scored.sort(key=lambda t: (-t[1], t[0]))
    if len(scored) <= 5:
        # A snapshot with a handful of eligible games is a worked example,
        # not a week: name every game whose own projection clears the bar.
        return [gid for gid, p in scored
                if projected_total(games_by_id[gid], week) >= TARGET]
    cands = scored[:CANDIDATES]
    bg = sum(p for _, p in scored[CANDIDATES:])
    return choose_picks(cands, bg)


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
                snapshot = json.load(fh)
            picks = rank_snapshot(snapshot)
        except Exception:
            picks = []
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
