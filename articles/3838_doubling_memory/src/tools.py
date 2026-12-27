"""書き出し・見出しの値・別の作りの確かめ（場面のファイルから使う）"""
import csv
import json
import numpy as np
from common import (play, ALL, FIELD_EXPECTED, field_check, rounded, mean_band, ratio_band, RES)

# 20組を1人で取る手数の平均が、M枚を覚える人と同じになるように合わせた「1手ごとに忘れる割合」
FADE = {3: .339, 5: .169, 6: .119, 8: .0565, 10: .0238, 12: .0105, 24: 0.0, ALL: 0.0}


def name_of(m):
    return "全部" if m >= ALL else f"{m}枚"


def hands(m, **k):
    """1人で遊ぶときの手数。by_fade=True なら、M枚の代わりに割合で忘れる人にする"""
    if k.pop("by_fade", False):
        return play((ALL,), fade=FADE[m], **k)["hands"]
    return play((m,), **k)["hands"]


def points(x):
    """小さい順に並べた10%の所・真ん中・90%の所（間の値は作らない）"""
    return [int(v) for v in np.quantile(x, [.1, .5, .9], method="inverted_cdf")]


def pct(t):
    return [100 * v for v in t]


def field_part():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def low_high(values, main):
    """作り直しの最小・最大と、主な値がその中かどうか"""
    lo, hi = float(min(values)), float(max(values))
    return {"values": [float(v) for v in values], "min": lo, "max": hi, "main_inside": bool(lo <= main <= hi)}


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(keys)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in keys])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1 and len(set(keys)) == len(keys)


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def one_by_one(keep, pairs, seconds, runs, seed):
    """確かめ：札を1枚ずつ動かす別の作り。覚えは「見た順に並べた場所の一覧」で持つ。返り値は手数と、人ごとの取った組"""
    rng = np.random.default_rng([seed, 9]); P = len(seconds); H = []; S = []
    for run in range(runs):
        face = [int(v) for v in rng.permutation(np.arange(2 * pairs) // 2)]
        left = set(range(2 * pairs)); seen = []; who = run % P; got = [0] * P; t = 0
        while left:
            t += 1; where = {}; pair = None
            for p in seen:
                if face[p] in where:
                    pair = (where[face[p]], p) if pair is None or face[p] < face[pair[0]] else pair
                where[face[p]] = p
            if pair is None:
                new = sorted(left - set(seen)); a = new[rng.integers(len(new))]
                if face[a] in where:
                    b = where[face[a]]
                else:
                    c = [p for p in new if p != a]
                    if seconds[who] == "seen" and seen:
                        c = seen
                    b = c[rng.integers(len(c))]
                pair = (a, b)
            a, b = pair
            for p in pair:
                if p in seen:
                    seen.remove(p)
            if face[a] == face[b]:
                left -= {a, b}; got[who] += 1
            else:
                seen += [a, b]; seen = seen[-keep:] if len(seen) > keep else seen; who = (who + 1) % P
        H.append(t); S.append(got)
    return np.array(H), np.array(S)
