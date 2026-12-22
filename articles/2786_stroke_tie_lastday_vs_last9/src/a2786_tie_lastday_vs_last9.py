"""2786 合計の同じ選手を最後の日の打数で分けるのと最後の9つの穴の打数で分けるのとで、1位が入れかわる大会は何%なのか？（打数の数え方）

企画166の共通の場（場の種2781、上限なしの打数）をそのまま使い、4日の合計が同じ1位の選手を2つの決まりで分ける。
場を作り直す確かめの種は 2786×100＋k（k＝1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT

T0 = time.time()
R = lambda x, n=4: c.round_half_up(x, n)


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def check():
    got = c.field_check()
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def dump(no, out):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - T0, 1))


SRC = "出典：作成者が置いた架空のデータ（記事2786）"
ALL = slice(None)
LAST9_ONLY = [(3, slice(9, 18))]
FRONT9 = [(3, slice(0, 9)), (3, slice(0, 6)), (3, slice(0, 3)), (3, slice(0, 1))]   # 最後の日の前の9つの穴（確かめ）
DAY1 = [(0, ALL), (1, ALL), (2, ALL)]                                              # 1日目から順（確かめ：最後の9つの穴と重ならない打数）


def tie_size(S):
    t = S.sum(axis=(1, 3))
    return (t == t.min(axis=1, keepdims=True)).sum(axis=1)


def undecided_after(S, order):
    """1位で並んだ選手を order の k 段目まで比べても1人に決まらない大会の数（k＝0〜len）"""
    t = S.sum(axis=(1, 3)).astype(np.int64)
    alive = t == t.min(axis=1, keepdims=True)
    res = [int((alive.sum(axis=1) > 1).sum())]
    for d, hs in order:
        k = np.where(alive, S[:, d, :, hs].sum(axis=-1).astype(np.int64), 10 ** 9)
        alive &= k == k.min(axis=1, keepdims=True)
        res.append(int((alive.sum(axis=1) > 1).sum()))
    return res


def compare(S, o1, o2):
    tied = tie_size(S) > 1
    d = c.winner_countback(S, o1) != c.winner_countback(S, o2)
    return {"tied_tours": int(tied.sum()), "tied_pct": R(tied.mean() * 100), "differ_tours": int(d.sum()),
            "differ_pct": R(d.mean() * 100), "differ_among_tied_pct": R(d.sum() / tied.sum() * 100)}


def main():
    out = {"field_check": check()}
    holes, pl, S = c.simulate_field()
    n = len(S)
    size = tie_size(S)
    m = compare(S, c.ORDER_LASTDAY, c.ORDER_LAST9)
    m["tours"] = n
    m["tie_size_counts"] = {str(k): int((size == k).sum()) for k in range(1, int(size.max()) + 1)}
    wd, w9 = c.winner_countback(S, c.ORDER_LASTDAY), c.winner_countback(S, c.ORDER_LAST9)
    m["differ_by_tie_size"] = {str(k): int(((wd != w9) & (size == k)).sum()) for k in range(2, int(size.max()) + 1)}
    m["undecided_lastday_steps"] = undecided_after(S, c.ORDER_LASTDAY)   # 0段目＝並んだ大会、最後の日→3→2→1日目
    m["undecided_last9_steps"] = undecided_after(S, c.ORDER_LAST9)       # 後ろ9→6→3→1つ
    p = m["differ_pct"] / 100
    m["se_points"] = R(np.sqrt(p * (1 - p) / n) * 100)
    out["main"] = m

    C = c.cap(S, holes)
    rows = []
    for name, X, a, b in [("最後の日 と 最後の9つの穴（主な比べ）", S, c.ORDER_LASTDAY, c.ORDER_LAST9),
                          ("上限あり（基準＋3）の打数で", C, c.ORDER_LASTDAY, c.ORDER_LAST9),
                          ("最後の9つの穴で決まらなければすぐ記号の順", S, c.ORDER_LASTDAY, LAST9_ONLY),
                          ("最後の日 と 最後の日の前の9つの穴", S, c.ORDER_LASTDAY, FRONT9),
                          ("1日目から順 と 最後の9つの穴", S, DAY1, c.ORDER_LAST9)]:
        rows.append({"variant": name, **compare(X, a, b)})
    out["variants"] = rows

    # 並んだ大会の中身
    tot = S.sum(axis=(1, 3))
    data = []
    for t in np.flatnonzero(size > 1):
        who = np.flatnonzero(tot[t] == tot[t].min())
        data.append({"tour": int(t) + 1, "tied": "・".join(f"P{i + 1:02d}" for i in who), "total": int(tot[t].min()),
                     "last_day": "・".join(str(int(S[t, 3, i].sum())) for i in who),
                     "last9": "・".join(str(int(S[t, 3, i, 9:].sum())) for i in who),
                     "winner_lastday": f"P{wd[t] + 1:02d}", "winner_last9": f"P{w9[t] + 1:02d}", "differ": int(wd[t] != w9[t])})
    wcsv(DATA / "tied_tours.csv", data)
    # 2人で並んだ大会：最後の日の差と最後の9つの穴の差（記号の若い方−もう1人）
    xy = []
    for t in np.flatnonzero(size == 2):
        i, j = np.flatnonzero(tot[t] == tot[t].min())
        xy.append((int(S[t, 3, i].sum()) - int(S[t, 3, j].sum()), int(S[t, 3, i, 9:].sum()) - int(S[t, 3, j, 9:].sum()), bool(wd[t] != w9[t])))
    xs = np.array([q[0] for q in xy]); ys = np.array([q[1] for q in xy]); df = np.array([q[2] for q in xy])
    out["pairs"] = {"tours": len(xy), "opposite_sign": int((xs * ys < 0).sum()), "same_sign": int((xs * ys > 0).sum()),
                    "either_zero": int((xs * ys == 0).sum()), "differ_opposite": int((df & (xs * ys < 0)).sum()),
                    "differ_either_zero": int((df & (xs * ys == 0)).sum()),
                    "lastday_zero": int((xs == 0).sum()), "last9_zero": int((ys == 0).sum()), "corr": R(np.corrcoef(xs, ys)[0, 1])}
    del S, C

    reb = []
    for k in range(1, 6):
        _, _, S2 = c.simulate_field(seed=2786 * 100 + k)
        reb.append({"seed": 278600 + k, **compare(S2, c.ORDER_LASTDAY, c.ORDER_LAST9)})
        del S2
    out["rebuild"] = reb
    out["rebuild_pooled"] = {"tied_tours": sum(r["tied_tours"] for r in reb), "differ_tours": sum(r["differ_tours"] for r in reb),
                             "differ_pct": R(sum(r["differ_tours"] for r in reb) / 5000 * 100),
                             "differ_among_tied_pct": R(sum(r["differ_tours"] for r in reb) / sum(r["tied_tours"] for r in reb) * 100)}
    wcsv(RES / "variants.csv", rows); wcsv(RES / "rebuild.csv", reb)

    # 図1：1,000大会の内わけ
    fig, ax = plt.subplots(figsize=(8, 4))
    v = [n - m["tied_tours"], m["tied_tours"] - m["differ_tours"], m["differ_tours"]]
    labs = ["1位が1人で\n決まっていた", "同じ合計で並び、\nどちらでも同じ1位", "同じ合計で並び、\n1位が入れかわる"]
    ax.barh(range(3), v, color=[LIGHT, BLUE, ORANGE], height=0.55)
    for i, t in enumerate(v):
        ax.text(t + 10, i, f"{t}大会（{t / n * 100:.1f}%）", va="center", fontsize=10)
    ax.set_yticks(range(3)); ax.set_yticklabels(labs); ax.invert_yaxis(); ax.set_xlim(0, 1130); ax.set_xticks(range(0, 1001, 200))
    ax.set_xlabel("大会の数（1,000大会のうち）"); ax.set_title("分け方で1位が変わる大会は、同じ合計で並んだ大会の一部")
    save(fig, "a2786_breakdown.png", SRC)

    # 図2：2人で並んだ大会の差
    fig, ax = plt.subplots(figsize=(7, 5.6))
    lim = int(max(np.abs(xs).max(), np.abs(ys).max())) + 2
    ax.axhline(0, color=GRAY, lw=0.8); ax.axvline(0, color=GRAY, lw=0.8)
    for mk, cc, lab in [(~df, BLUE, "どちらでも同じ1位"), (df, ORANGE, "1位が入れかわる")]:
        pts, cnt = np.unique(np.column_stack([xs[mk], ys[mk]]), axis=0, return_counts=True)
        ax.scatter(pts[:, 0], pts[:, 1], s=34 * cnt, color=cc, alpha=0.8, label=f"{lab}（{int(mk.sum())}大会）", edgecolor="white", linewidth=0.8)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks(range(-10, 11, 2)); ax.set_yticks(range(-10, 11, 2))
    ax.set_xlabel("最後の日の打数の差（記号の若い方−もう1人）"); ax.set_ylabel("最後の9つの穴の打数の差（同じ向き）")
    lg = ax.legend(frameon=False, fontsize=9, loc="upper left")
    for h in lg.legend_handles:
        h.set_sizes([40])
    ax.set_title(f"2人で並んだ{len(xy)}大会の、2つの分け方の差")
    save(fig, "a2786_pairs.png", SRC + "。点の大きさは重なった大会の数、濃い赤茶の点は両方の色が重なった所")

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    nm = [r["variant"] for r in rows] + [f"場を作り直す{k}" for k in range(1, 6)]
    vv = [r["differ_among_tied_pct"] for r in rows + reb]
    ax.barh(range(len(vv)), vv, color=[ORANGE] + [BLUE] * 4 + [LIGHT] * 5, height=0.62)
    for i, t in enumerate(vv):
        ax.text(t + 0.8, i, f"{t:.1f}%", va="center", fontsize=9)
    ax.set_yticks(range(len(vv))); ax.set_yticklabels(nm, fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, max(vv) * 1.15)
    ax.set_xlabel("1位が同じ合計で並んだ大会のうち、1位が入れかわる割合（%）"); ax.set_title("比べる決まりと場を変えた確かめ")
    save(fig, "a2786_variants.png", SRC)
    dump(2786, out)


if __name__ == "__main__":
    main()
