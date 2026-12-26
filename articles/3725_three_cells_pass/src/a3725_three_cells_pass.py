"""3725 6回・7回折った所で3区画だけを見て「混ざった」とすると、むらが10%を超えているのに合格にする割合（粘土のこね混ぜ）

共通の場（場の種3717）の粘土200個。色の割合が狙い（0.5）の2割以内の区画の数から、
でたらめに選んだ3区画がどれも2割以内になる割合を、組み合わせの数で出す。"""
import csv
import json
import time
from itertools import combinations
from math import comb
from common import *

SRC = "出典：作成者が置いた架空の粘土の断面（乱数の種 3717）"
BASE = dict(seed=FIELD_SEED, runs=RUNS, grains=GRAINS, low=LOW, high=HIGH, style="fold", side=SIDE, sides=False)
SETTINGS = {"切って重ねる": dict(style="cut"), "折る場所3〜7割": dict(low=.3, high=.7), "折る場所4.5〜5.5割": dict(low=.45, high=.55),
            "折る側でたらめ": dict(sides=True), "64区画": dict(side=8), "144区画": dict(side=12)}
REMAKE = [371701, 371702, 371703, 371704, 371705]
OTHER, MANY = 371706, 2000      # 別の種で、くり返しを10倍にした確かめ


class Clay:
    """決まりを1つ変えた場。C は折る場所［粘土×回目］、S は左右逆に置くか"""
    def __init__(self, **change):
        self.o = o = dict(BASE, **change)
        self.C = draw_places(o["seed"], o["runs"], o["low"], o["high"])
        self.S = draw_sides(o["seed"], o["runs"]) if o["sides"] else None
        self.R = range(o["runs"])

    def grains(self, r):
        return draw_grains(r, self.o["seed"], self.o["grains"])

    def fold(self, x, y, r, k, c=None):
        """r 番目の粘土の k+1 回目"""
        if self.S is not None and self.S[r, k]:
            x = 1 - x
        return fold(x, y, self.C[r, k] if c is None else c, self.o["style"])

    def mura(self, x, y):
        return unevenness(counts(x, y, self.o["side"]))

    def scene_seed(self, n):
        return n if self.o["seed"] == FIELD_SEED else n * 100 + self.o["seed"] % 100


# ---- 粒を使わない数え方：色の付いた長方形（左・右・下・上）を、折る所で切り分けて動かす ----
def box_fold(b, c):
    d = 1 - c
    p, q = b[b[:, 0] < c], b[b[:, 1] > c]
    lo = np.maximum(q[:, 0], c)
    return np.concatenate([np.column_stack([p[:, 0] / c, np.minimum(p[:, 1], c) / c, c * p[:, 2], c * p[:, 3]]),
                           np.column_stack([(1 - q[:, 1]) / d, (1 - lo) / d, c + d * (1 - q[:, 3]), c + d * (1 - q[:, 2])])])


def overlap(lo, hi, cuts):
    return np.clip(np.minimum(hi[:, None], cuts[1:]) - np.maximum(lo[:, None], cuts[:-1]), 0, None)


def box_shares(b, side=SIDE):
    """区画ごとの色の割合［縦×横］"""
    e = np.arange(side + 1) / side
    return np.einsum("ni,nj->ij", overlap(b[:, 2], b[:, 3], e), overlap(b[:, 0], b[:, 1], e)) * side * side


def box_mura(b, side=SIDE):
    p = box_shares(b, side)
    return float(p.std() / p.mean())


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(list(rows[0]))
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r.values()])


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def span(v):
    return [float(min(v)), float(max(v))]


def say(*a):
    print(*a, f"({time.process_time():.0f}秒)", flush=True)


FOLDS = (5, 6, 7, 8)


def look_at(w, folds=FOLDS, want=((3, .2, .1),), drawn=False):
    """want＝（見る数・合格の幅・むらの線）の組ごとに、粘土1個ずつの合格になる割合と、むらが線を超えたか"""
    rng = np.random.default_rng([w.scene_seed(3725), 0])
    P = np.zeros((len(want), len(folds), len(w.R))); B = np.zeros_like(P, bool); H = np.zeros((len(folds), len(w.R)))
    n = w.o["side"] ** 2
    for r in w.R:
        x, y = w.grains(r); i = 0
        for k in range(max(folds)):
            x, y = w.fold(x, y, r, k)
            if k + 1 not in folds:
                continue
            K = counts(x, y, w.o["side"]).ravel(); off = abs(K * n / K.sum() - 1); u = unevenness(K)
            for j, (look, tol, line) in enumerate(want):
                P[j, i, r] = comb(int((off <= tol).sum()), look) / comb(n, look); B[j, i, r] = u > line
            if drawn:
                pick = np.argsort(rng.random((100, n)), 1)[:, :3]
                H[i, r] = (off[pick] <= .2).all(1).mean()
            i += 1
    return P, B, H


def summary(p, b):
    return {"over_line": float(b.mean()), "passed": mean_band(p), "wrong_pass": mean_band(p * b),
            "pass_among_over": float((p * b).sum() / b.sum()) if b.any() else None, "over_among_passed": float((p * b).sum() / p.sum())}


def pair(w, **kw):
    P, B, _ = look_at(w, (6, 7), **kw)
    return [three(P[j, 0] * B[j, 0], P[j, 1] * B[j, 1]) for j in range(len(P))]


def three(a, b):
    """6回目・7回目・7回目−6回目"""
    return [mean_band(a), mean_band(b), mean_band(b - a)]


def row(name, kind, q):
    return {"case": name, "kind": kind} | {f"{t}_{k}": v for k, p in zip(("6", "7", "7minus6"), q) for t, v in zip(("mean", "low", "high"), p)}


def by_boxes(seed, runs, folds=FOLDS):
    C = draw_places(seed, runs); P = np.zeros((len(folds), runs)); B = np.zeros_like(P, bool)
    for r in range(runs):
        b = np.array([[0, .5, 0, 1.]])
        for k in range(max(folds)):
            b = box_fold(b, C[r, k])
            if k + 1 in folds:
                s = box_shares(b).ravel(); i = folds.index(k + 1)
                P[i, r] = comb(int((abs(s / .5 - 1) <= .2).sum()), 3) / comb(100, 3); B[i, r] = s.std() / s.mean() > MARK
    return {str(k): summary(P[i], B[i]) for i, k in enumerate(folds)}, P, B


MARK = .1


def main():
    out = start(); say("場の確かめ", out["field_check"]["all_equal"])
    w = Clay()
    want = [(3, .2, .1)] + [(n, .2, .1) for n in (1, 2, 5, 10)] + [(3, t, .1) for t in (.1, .3)] + [(3, .2, l) for l in (.15, .2)]
    P, B, H = look_at(w, want=want, drawn=True)
    out["main"] = {str(k): dict(summary(P[0, i], B[0, i]), wrong_pass_drawn_100=float((H[i] * B[0, i]).mean())) for i, k in enumerate(FOLDS)}
    names = ["主な置き方"] + [f"{n}区画を見る" for n in (1, 2, 5, 10)] + ["1割以内なら合格", "3割以内なら合格", "むらの線15%", "むらの線20%"]
    rows = [row(m, "見方", three(P[j, 1] * B[j, 1], P[j, 2] * B[j, 2])) for j, m in enumerate(names)]
    say("見方")
    def add(name, kind, p):
        rows.append(row(name, kind, p))
    for name, ch in SETTINGS.items():
        q = pair(Clay(**ch), want=[(3, .2, .1), (3, .2, .15)]); add(name, "場の決まり", q[0]); add(name + "・むらの線15%", "場の決まりと線", q[1]); say(name)
    rem = []
    for s in REMAKE:
        q = pair(Clay(seed=s))[0]; rem.append([q[0][0], q[1][0]]); add(f"作り直し（種 {s}）", "作り直し", q); say(s)
    out["remake_range"] = {"6": span([a for a, _ in rem]), "7": span([b for _, b in rem])}
    for g in (50_000, 200_000, 400_000):
        add(f"粒{g // 10_000}万個", "粒の数", pair(Clay(grains=g))[0]); say(g)
    more = Clay(seed=OTHER, runs=1000)
    pm, bm, _ = look_at(more, (6, 7), [(3, .2, .1)])
    out["other_seed_1000"] = {str(k): summary(pm[0, i], bm[0, i]) for i, k in enumerate((6, 7))}; say("別の種1,000個")
    out["no_grains_200"], bp, bb = by_boxes(FIELD_SEED, RUNS)
    out["no_grains_other_seed_2000"], _, _ = by_boxes(OTHER, MANY); say("粒なし")
    diff = 0
    for r in range(3):          # 層の足し算とも照らす
        b = np.array([[0, .5, 0, 1.]])
        for k in range(7):
            b = box_fold(b, w.C[r, k])
        diff = max(diff, float(abs(box_shares(b) - layer_shares(w.C[r, :7])).max()))
    out["boxes_vs_layers_max_diff_below_1e-12"] = diff < 1e-12
    # 3つの場所の全部の組を1つずつ数える（合格になる割合が0%でも100%でもない、番号のいちばん若い粘土の7回目）
    one = next(r for r in w.R if 0 < P[0, 2, r] < 1)
    x, y = w.grains(one)
    for k in range(7):
        x, y = w.fold(x, y, one, k)
    ok = abs(counts(x, y).ravel() / (GRAINS / 100) - 1) <= .2
    hit = sum(1 for a, b, c in combinations(range(100), 3) if ok[a] and ok[b] and ok[c])
    out["all_triples_one_clay_fold7"] = {"no": one + 1, "passed": hit, "all": comb(100, 3), "same_as_formula": hit / comb(100, 3) == P[0, 2, one]}
    out["cases"] = rows
    write_csv(RES / "cases.csv", rows)
    write_csv(DATA / "clays.csv", [{"clay": r + 1} | {k2: v for i, k in enumerate(FOLDS) for k2, v in ((f"pass_{k}", P[0, i, r]), (f"over10_{k}", int(B[0, i, r])))} for r in w.R])

    # 図1
    fig, ax = plt.subplots(figsize=(8, 4.4)); m = out["main"]; X = np.arange(4)
    tot = [100 * m[str(k)]["passed"][0] for k in FOLDS]; bad = [[100 * t for t in m[str(k)]["wrong_pass"]] for k in FOLDS]
    ax.bar(X, tot, .6, color=LIGHT, label="合格になる割合の全部")
    ax.bar(X, [b[0] for b in bad], .6, color=BLUE, label="うち、むらが10%を超えている（まちがいの合格）")
    ax.errorbar(X, [b[0] for b in bad], [[b[0] - b[1] for b in bad], [b[2] - b[0] for b in bad]], fmt="none", ecolor=INK, lw=1.2, capsize=4)
    for i in range(4):
        ax.text(i, max(tot[i], bad[i][2]) + 1.5, f"{round_half_up(tot[i], 1)}%", ha="center", fontsize=9.5)
        t = f"{round_half_up(bad[i][0], 1)}%"
        if i in (1, 2): ax.text(i, bad[i][0] / 2, t, ha="center", va="center", color="white", fontsize=11)
        else: ax.text(i + .33, bad[i][0], t, ha="left", va="center", color=BLUE, fontsize=10)
    ax.set_xticks(X, [f"{k}回目" for k in FOLDS]); ax.set_xlim(-.5, 3.75); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("200個のうちの割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("3区画を見て決める合格と、そのうちのまちがい（むらの線10%）")
    save(fig, "a3725_pass_by_fold.png", SRC + "。黒い線は、まちがいの合格の幅")

    # 図2
    pickup = ["主な置き方", "むらの線15%", "むらの線20%", "1区画を見る", "10区画を見る", "切って重ねる", "折る場所3〜7割", "折る場所4.5〜5.5割", "折る側でたらめ", "64区画", "144区画"]
    fig, ax = plt.subplots(figsize=(8.4, 5.6)); look = {q["case"]: q for q in rows}
    for i, name in enumerate(pickup):
        q = look[name]; c = BLUE if i == 0 else GRAY; a, b = 100 * q["mean_6"], 100 * q["mean_7"]; yy = len(pickup) - 1 - i
        ax.plot([a, b], [yy, yy], color=c, lw=2.5, zorder=1)
        ax.plot(a, yy, "o", mfc="white", mec=c, mew=2, ms=10); ax.plot(b, yy, "o", color=c, ms=10)
        if b < a: ax.text(max(a, b) + 1.6, yy, "6回目のほうが多い", va="center", fontsize=9.5)
    ax.plot([], [], "o", mfc="white", mec=INK, mew=2, ms=9, ls="", label="6回目"); ax.plot([], [], "o", color=INK, ms=9, ls="", label="7回目")
    ax.set_yticks(range(len(pickup)), pickup[::-1]); ax.set_xlim(-1, 84); ax.set_ylim(-.6, len(pickup) - .2); ax.set_xlabel("むらが線を超えているのに合格にする割合（%）")
    ax.legend(frameon=False, loc="lower right", fontsize=10); ax.set_title("むらの線・見る数・区画の数で、6回目と7回目の大小が入れかわる")
    save(fig, "a3725_order_flips.png", SRC + "。青が主な置き方、灰は1つだけ変えた置き方")

    # 図3
    aim = m["7"]["pass_among_over"]
    no = next(r for r in w.R if B[0, 2, r] and abs(P[0, 2, r] - aim) < .05)
    x, y = w.grains(no)
    for k in range(7):
        x, y = w.fold(x, y, no, k)
    K = counts(x, y); S = K / (GRAINS / 100) * 50; good = abs(S / 50 - 1) <= .2
    out["shown_clay"] = {"no": no + 1, "unevenness": unevenness(K), "cells_within": int(good.sum()), "pass": float(P[0, 2, no]), "share_min": float(S.min()), "share_max": float(S.max())}
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].plot(x[:20000], y[:20000], ".", color=INK, ms=1.1, mew=0)
    axes[0].set_title("7回折った断面（黒い点が色の粒）", fontsize=11.5)
    for j in range(10):
        for i in range(10):
            axes[1].add_patch(plt.Rectangle((i / 10, j / 10), .1, .1, fc=LIGHT if good[j, i] else "white", ec=GRAY, lw=.6))
            axes[1].text(i / 10 + .05, j / 10 + .05, f"{round_half_up(S[j, i], 1)}", ha="center", va="center", fontsize=8.5, fontweight="normal" if good[j, i] else "bold")
    axes[1].set_title(f"区画ごとの色の割合（%）。水色の{int(good.sum())}区画が40〜60%", fontsize=11.5)
    for a in axes:
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(True)
    fig.suptitle(f"むらは{round_half_up(100 * out['shown_clay']['unevenness'], 2)}%でも、3区画とも水色になる割合は{round_half_up(100 * P[0, 2, no], 1)}%", y=.99)
    save(fig, "a3725_one_clay.png", SRC + f"。むらが10%を超えた粘土のうち、合格になる割合が平均に近い（5ポイント以内）、番号のいちばん若い{no + 1}個目。粒は初めの2万個", y=.03)
    with open(RES / "a3725_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda v: v.item())
    say("終わり")


if __name__ == "__main__":
    main()
