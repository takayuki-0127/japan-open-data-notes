"""4本の記事で同じ道具：差の幅、2人の遊びのまとめ、csv の書き出し、札を1枚ずつ動かす別の作り"""
import csv
import numpy as np
from common import play, mean_band, share_band, ratio_band, by_turn, field_check, rounded, FIELD_EXPECTED, ALL, RES, DATA

# 1手ごとにこの割合で忘れる人。20組を1人で取る手数が M 枚覚える人と同じになるように合わせた割合
FADE = {5: .169, 6: .119, 8: .0565, 12: .0105}


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "items": len(got), "all_equal": got == FIELD_EXPECTED}


def diff_band(a, b):
    """別々に遊んだ a の平均−b の平均と、その幅"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean(); e = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return [float(d), float(d - e), float(d + e)]


def change_band(a, b):
    """a の平均が b の平均より何%変わったかと、その幅"""
    return [100 * (v - 1) for v in ratio_band(a, b)]


def duel(r):
    """2人の遊び：0番の人から見た勝ち・引き分け・取った組"""
    d = r["score"][:, 0] - r["score"][:, 1]
    return {"win_more_pct": list(share_band(d > 0)), "tie_pct": list(share_band(d == 0)), "win_less_pct": list(share_band(d < 0)),
            "win_tie_half_pct": [100 * v for v in mean_band((d > 0) + 0.5 * (d == 0))],
            "pairs_more": list(mean_band(r["score"][:, 0])), "pairs_less": list(mean_band(r["score"][:, 1])),
            "gap": list(mean_band(d)), "gap_sd": float(d.std(ddof=1))}


def span(values):
    return [float(min(values)), float(max(values))]


def outside(v, s):
    return "範囲の中" if s[0] <= v <= s[1] else "範囲の外"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(x) for x in csv.reader(f)}) == 1


def plain(keep, runs, seed, pairs=20, copies=2, odd=0, again=True):
    """札を1枚ずつ動かす別の作り。返り値は手数と、人ごとの取った組。覚えは『見た順に並べた札の列』で持つ"""
    rng = np.random.default_rng([seed, 9]); P = len(keep); hands = []; score = []
    base = [i // copies for i in range(2 * pairs)] + [1000 + i for i in range(odd)]
    for g in range(runs):
        face = [base[i] for i in rng.permutation(len(base))]
        table = set(range(len(face))); mem = [[] for _ in keep]; who = g % P; t = 0; got = [0] * P
        def pick(cards):
            cards = sorted(cards); return cards[int(rng.random() * len(cards))]
        while sum(got) < pairs:
            t += 1; my = mem[who]; seen = {}; known = []
            for c in my:
                seen.setdefault(face[c], []).append(c)
            known = sorted(f for f, v in seen.items() if len(v) >= 2)
            if known:
                a, b = seen[known[0]][:2]
            else:
                a = pick(table - set(my) or table)
                mate = [c for c in my if face[c] == face[a] and c != a]
                b = mate[0] if mate else pick(table - set(my) - {a} or table - {a})
            if face[a] == face[b]:
                table -= {a, b}; got[who] += 1
                mem = [[c for c in m if c not in (a, b)] for m in mem]
                if not again:
                    who = (who + 1) % P
            else:
                for i, m in enumerate(mem):
                    m = [c for c in m if c not in (a, b)] + [a, b]
                    mem[i] = m[max(0, len(m) - keep[i]):]
                who = (who + 1) % P
        hands.append(t); score.append(got)
    return dict(hands=np.array(hands), score=np.array(score))
