#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Two ridge models fitted on the twelve public practice snapshots:
one predicts log future visits (weighted toward large outcomes),
one predicts breakout membership. Their within-snapshot ranks are
blended; an empty-week gate and a week-kind list length follow
from the snapshot's own drift and strongest candidate.
"""
import bisect
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Deterministic: no randomness, no network, stdlib only.
# Empty-week gate: weeks with no activity contribute nothing and are skipped.


def slope(dv, days):
    pts = [(i, math.log(v + 5)) for i, v in enumerate(dv[-days:], start=14 - days) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def pstd(vals):
    if not vals:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def drift_of(games):
    est = [g for g in games if g["visits"] >= 25000 and len(g["daily_visits"]) == 14]
    a = sum(sum(g["daily_visits"][:7]) for g in est)
    b = sum(sum(g["daily_visits"][7:]) for g in est)
    return math.log((b + 1) / (a + 1))


def base_feats(g, drift):
    dv = g["daily_visits"]
    age = g["days_since_release"]
    last3 = sum(dv[-3:]) / 3
    prev3 = sum(dv[-6:-3]) / 3
    last7 = sum(dv[-7:])
    first7 = sum(dv[:7])
    nz = [v for v in dv if v > 0]
    fav = g["favorites"] / max(1, g["visits"])
    sess = g["avg_session_min"]
    return [
        1.0,
        math.log1p(g["visits"]) / 10,
        math.log1p(last3) / 7,
        math.log1p(dv[-1]) / 7,
        math.log1p(last7) / 9,
        slope(dv, 14) * 5,
        slope(dv, 7) * 5,
        slope(dv, 5) * 5,
        math.log((last3 + 20) / (prev3 + 20)),
        math.log((last7 + 70) / (first7 + 70)) / 2,
        fav * 10,
        sess / 20,
        min(age, 60) / 30,
        1.0 if age <= 2 else 0.0,
        1.0 if age <= 5 else 0.0,
        len(nz) / 14,
        max(dv) / max(1, sum(dv[-7:])),
        dv[-1] / max(1, last3),
        math.log1p(max(dv)) / 7,
        drift,
        (fav * 10) * (sess / 20),
        slope(dv, 7) * math.log1p(last3),
    ]


def rich_feats(g, drift):
    dv = g["daily_visits"]
    age = g["days_since_release"]
    fav = g["favorites"] / max(1, g["visits"])
    sess = g["avg_session_min"]
    out = list(base_feats(g, drift))
    logs = [math.log1p(v) for v in dv]
    out += [x / 7 for x in logs]
    out += [math.log1p(sum(dv[-k:]) / k) / 7 for k in (2, 3, 4, 5, 7, 10, 14)]
    out += [math.log((sum(dv[-k:]) + 10 * k) / (sum(dv[-2 * k:-k]) + 10 * k)) for k in (2, 3, 4, 5, 7)]
    out += [fav * sess / 5, fav * 20, sess / 10, min(age, 14) / 7, math.log1p(age) / 3]
    out += [
        1.0 if age == 1 else 0.0,
        1.0 if age == 2 else 0.0,
        1.0 if 3 <= age <= 5 else 0.0,
        1.0 if 6 <= age <= 14 else 0.0,
        1.0 if 15 <= age <= 45 else 0.0,
        1.0 if age > 45 else 0.0,
    ]
    med = median(dv[-7:])
    out += [max(dv[-7:]) / (med + 20), dv[-1] / (median(dv[-4:]) + 20), pstd(logs[-7:]), pstd(logs)]
    out += [drift * math.log1p(sum(dv[-3:]) / 3) / 7, drift * 10]
    return out


def extra_feats(g, drift, ctx):
    dv = g["daily_visits"]
    age = g["days_since_release"]
    fav = g["favorites"] / max(1, g["visits"])
    sess = g["avg_session_min"]
    last3 = sum(dv[-3:]) / 3
    q = (fav * 10) * (sess / 20)
    out = []
    for days in (5, 7, 14):
        s = max(-0.05, min(0.25, slope(dv, days)))
        proj = last3 * (math.exp(s * 30) - 1) / s if abs(s) > 1e-4 else last3 * 30
        out.append(math.log1p(proj) / 12)
        s2 = s * (0.5 + min(1.5, q))
        s2c = max(-0.05, min(0.3, s2))
        proj2 = last3 * (math.exp(s2c * 30) - 1) / s2 if abs(s2) > 1e-4 else last3 * 30
        out.append(math.log1p(proj2) / 12)
    out += [q, q * math.log1p(last3) / 7, fav * math.log1p(last3), sess * math.log1p(last3) / 50]
    out += [slope(dv, 7) * q * 5, slope(dv, 14) * q * 5]
    vals = {
        "last3": last3,
        "last7": sum(dv[-7:]) / 7,
        "fav": fav,
        "sess": sess,
        "visits": g["visits"],
        "growth": math.log((sum(dv[-3:]) + 60) / (sum(dv[-6:-3]) + 60)),
    }
    for key in ("last3", "last7", "fav", "sess", "visits", "growth"):
        arr = ctx[key]
        out.append(bisect.bisect_right(arr, vals[key]) / max(1, len(arr)))
    out += [math.log1p(last3) - ctx["med_last3"], drift * 5, drift * math.log1p(last3)]
    out += [
        math.log1p(last3) / 7 if age <= 2 else 0.0,
        math.log1p(last3) / 7 if 3 <= age <= 7 else 0.0,
        math.log1p(last3) / 7 if age > 14 else 0.0,
    ]
    out += [fav * 10 if age <= 5 else 0.0, sess / 20 if age <= 5 else 0.0]
    med = median(dv[-7:])
    out.append(sum(1 for v in dv[-7:] if v >= 0.5 * med) / 7)
    out.append(sum(1 for a, b in zip(dv[-7:], dv[-6:]) if b > a) / 6)
    return out


def normalize(g):
    dv = list(g.get("daily_visits") or [])
    if len(dv) < 14:
        dv = [0] * (14 - len(dv)) + dv
    return {
        "id": g["id"],
        "visits": int(g.get("visits") or 0),
        "favorites": int(g.get("favorites") or 0),
        "avg_session_min": float(g.get("avg_session_min") or 12.0),
        "days_since_release": int(g.get("days_since_release") or max(1, sum(1 for v in dv if v > 0))),
        "daily_visits": [int(v) for v in dv[-14:]],
    }


def predict(model, feats):
    total = model["coef"][0]
    for c, mu, sd, x in zip(model["coef"][1:], model["mu"], model["sd"], feats[1:]):
        total += c * (x - mu) / sd
    return total


def rank_norm(scores):
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    out = [0.0] * len(scores)
    for r, i in enumerate(order):
        out[i] = r / max(1, len(scores) - 1)
    return out


def solve(snapshot, weights):
    games = [normalize(g) for g in snapshot.get("games", [])]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    drift = drift_of(games)
    ctx = {
        "last3": [sum(g["daily_visits"][-3:]) / 3 for g in elig],
        "last7": [sum(g["daily_visits"][-7:]) / 7 for g in elig],
        "fav": [g["favorites"] / max(1, g["visits"]) for g in elig],
        "sess": [g["avg_session_min"] for g in elig],
        "visits": [g["visits"] for g in elig],
        "growth": [
            math.log((sum(g["daily_visits"][-3:]) + 60) / (sum(g["daily_visits"][-6:-3]) + 60))
            for g in elig
        ],
    }
    ctx["med_last3"] = median([math.log1p(v) for v in ctx["last3"]])
    for key in ("last3", "last7", "fav", "sess", "visits", "growth"):
        ctx[key] = sorted(ctx[key])
    feats = [rich_feats(g, drift) + extra_feats(g, drift, ctx) for g in elig]
    p_log = [predict(weights["log"], f) for f in feats]
    p_ind = [predict(weights["ind"], f) for f in feats]
    a = sum(sum(g["daily_visits"][:7]) for g in elig)
    b = sum(sum(g["daily_visits"][7:]) for g in elig)
    drift_elig = math.log((b + 1) / (a + 1))
    if max(p_log) < 11.45 and drift_elig < 0.55:
        return []
    if drift_elig >= 0.85:
        k = 10
    elif drift_elig >= 0.6:
        k = 6
    else:
        k = 3
    rl = rank_norm(p_log)
    ri = rank_norm(p_ind)
    blend = [0.85 * x + 0.15 * y for x, y in zip(rl, ri)]
    ranked = sorted(range(len(elig)), key=lambda i: -blend[i])
    return [elig[i]["id"] for i in ranked[:k]]


def main():
    with open(os.path.join(HERE, "weights.json"), encoding="utf-8") as fh:
        weights = json.load(fh)
    if len(sys.argv) >= 3:
        with open(sys.argv[1], encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        answer = {"ranked": solve(snapshot, weights)}
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")
        return
    if os.path.isdir("/input"):
        os.makedirs("/output", exist_ok=True)
        for name in sorted(os.listdir("/input")):
            if not name.endswith(".in"):
                continue
            with open(os.path.join("/input", name), encoding="utf-8-sig") as fh:
                snapshot = json.load(fh)
            answer = {"ranked": solve(snapshot, weights)}
            with open(os.path.join("/output", name[:-3] + ".out"), "w", encoding="utf-8") as fh:
                fh.write(json.dumps(answer) + "\n")
        return
    snapshot = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": solve(snapshot, weights)}) + "\n")


if __name__ == "__main__":
    main()
