"""2860 新しく足した物をいちばん後ろに置くのと前に置くのとで、足した物がよく使われるようになるまでの探す回数の合計は何倍違うのか？（前に戻す並べ方）

前へ戻す並べ方で20,000回使った後に、101個目の物（使う回数の2%）を足す。足した物が10回使われるまでの探す回数を、後ろに置いた場合と前に置いた場合で比べる。
同じ乱数で2,000回くり返す（種2860）。
"""
import copy
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

R = lambda x, n=4: c.round_half_up(x, n)


def B(v):
    """回ごとの値の平均と幅（平均、下、上）"""
    return [R(z) for z in c.mean_band(v)]


def ratio_band(a, b):
    """平均の比 a÷b と、回を束にして1,000回引き直した幅（2.5〜97.5%）。引き直しの種は1"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    i = g.integers(0, len(a), (1000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return [R(z) for z in (a.mean() / b.mean(), *np.quantile(r, [.025, .975]))]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for x in rows:
            f.write(",".join(str(v) for v in x) + "\n")


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(no, out):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2860、乱数の種 2860）"
REP, WARM, SEED = 2000, 20_000, 2860
SETS = (("front", .02, 10), ("front", .02, 5), ("front", .02, 20), ("front", .01, 10), ("front", .05, 10), ("swap", .02, 10))
NAME = {"front": "前へ戻す", "swap": "1つ前と入れかえる"}


def warm_up(rule):
    """100個の一覧を WARM 回使って落ち着かせる。返り値：並びと、続きの乱数"""
    g = np.random.default_rng([SEED, 1]); s = c.Shelf(c.start_pos(np.random.default_rng([SEED, 0]), REP, 100), rule); p = c.shares()
    for _ in range(WARM):
        s.use(c.draw_uses(g.random(REP), p))
    return s.pos, g


def add_item(base, g, rule, s, K):
    """割合 s の101個目を足し、足した物が K 回使われるまで流す"""
    g = copy.deepcopy(g); q = np.append(c.shares() * (1 - s), s); U = []; done = np.zeros(REP, int)
    while (done < K).any():
        x = c.draw_uses(g.random(REP), q); U.append(x); done += x == 100
    res = {}; ks = {}
    for place in ("back", "front"):
        pos = np.concatenate([base + (place == "front"), np.full((REP, 1), 100 if place == "back" else 0)], axis=1).astype(np.int16)
        t = c.Shelf(pos, rule); cnt = np.zeros(REP, int); own = np.zeros((REP, K)); al = np.zeros(REP); n = np.zeros(REP); first = np.zeros(REP); seen = []
        for x in U:
            on = cnt < K; k = t.use(x)[0]; h = np.where((x == 100) & on)[0]
            own[h, cnt[h]] = k[h]; al += k * on; n += on; first += on & (cnt == 0); seen.append(np.where(on & (cnt > 0), k, 0)); cnt[h] += 1
        res[place] = (own, al, n, first); ks[place] = seen
    same = all((a == b).all() for a, b in zip(ks["back"], ks["front"]))
    return res["back"], res["front"], same


def main():
    t0 = time.time(); out = start(); W = {r: warm_up(r) for r in ("front", "swap")}; S = {}; keep = None
    for rule, s, K in SETS:
        b, f, same = add_item(*W[rule], rule, s, K); bo, fo = b[0].sum(1), f[0].sum(1); od, ad = bo - fo, b[1] - f[1]
        d = {"rule": NAME[rule], "new_share": s, "until_uses": K, "own_back": B(bo), "own_front": B(fo), "own_ratio": ratio_band(bo, fo), "own_diff": B(od),
             "all_back": B(b[1]), "all_front": B(f[1]), "all_ratio": ratio_band(b[1], f[1]), "all_diff": B(ad), "others_extra_when_front": B(od - ad),
             "uses": B(b[2]), "uses_until_first": B(b[3]), "same_after_first_use": bool(same), "share_front_total_less_pct": R((ad > 0).mean() * 100), "own_share_of_all_front_pct": R(fo.mean() / f[1].mean() * 100)}
        if rule == "front":
            E = c.front_item_means(np.append(c.shares() * (1 - s), s))[-1]
            d["formula"] = {"new_item_mean": R(E), "back": R(101 + (K - 1) * E), "front": R(K * E), "ratio": R((101 + (K - 1) * E) / (K * E)), "diff": R(101 - E), "all_diff": R(102 - 2 * E), "uses": R(K / s)}
            # ほかの物が余分に探す回数は、足した物が初めて使われるまでに使われた物の種類の数＝（前に置いた足した物の1回目の番目）−1
            d["others_extra_equals_first_minus_1"] = bool((od - ad == f[0][:, 0] - 1).all())
        S[f"{rule}_share{int(s * 100)}_until{K}"] = d
        if keep is None:
            keep = (b, f); d["own_by_nth"] = {"back": [R(v) for v in b[0].mean(0)], "front": [R(v) for v in f[0].mean(0)]}
    out["settings"] = S; M = S["front_share2_until10"]
    out["main"] = {k: M[k] for k in ("own_ratio", "own_back", "own_front", "all_ratio", "all_back", "all_front", "all_diff", "own_diff", "formula")}
    out["item10_share_after_pct"] = R(c.shares()[9] * .98 * 100)
    dump(2860, out)
    wcsv(RES / "settings.csv", ["rule", "new_share", "until_uses", "own_back", "own_front", "own_ratio", "own_ratio_lo", "own_ratio_hi", "own_ratio_formula", "all_back", "all_front", "all_ratio", "all_ratio_lo", "all_ratio_hi", "all_diff"],
         [[d["rule"], d["new_share"], d["until_uses"], d["own_back"][0], d["own_front"][0], *d["own_ratio"], d.get("formula", {}).get("ratio", ""), d["all_back"][0], d["all_front"][0], *d["all_ratio"], d["all_diff"][0]] for d in S.values()])
    b, f = keep
    wcsv(DATA / "runs_total.csv", ["run", "own_back", "own_front", "all_back", "all_front", "uses"], [[i + 1, *(int(v[i]) for v in (b[0].sum(1), f[0].sum(1), b[1], f[1], b[2]))] for i in range(REP)])
    nth = M["own_by_nth"]; wcsv(DATA / "own_by_nth_use.csv", ["nth_use", "back", "front"], [[i + 1, nth["back"][i], nth["front"][i]] for i in range(10)])

    # 図1：足した物だけと、全部の物
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for a, k, t, nd, top in ((ax[0], "own", "足した物だけ（10回ぶん）", 1, 380), (ax[1], "all", "全部の物（同じ間）", 1, 15500)):
        y = [M[f"{k}_back"][0], M[f"{k}_front"][0]]; a.bar([0, 1], y, .55, color=[ORANGE, BLUE]); a.set_xticks([0, 1]); a.set_xticklabels(["いちばん後ろに置く", "いちばん前に置く"]); a.set_ylim(0, top); a.set_ylabel("探す回数の合計（回）")
        for i, v in enumerate(y):
            a.text(i, v + top * .012, f"{R(v, nd):,.1f}", ha="center", fontsize=10)
        a.set_title(f"{t}：{R(M[k + '_ratio'][0], 2 if k == 'own' else 4)}倍", fontsize=12)
    fig.tight_layout(); save(fig, "a2860_own_vs_all.png", SRC + "。2つの図で縦軸の幅が違う")

    # 図2：何回目に使ったか
    fig, ax = plt.subplots(figsize=(8, 4.2)); g = np.arange(1, 11)
    ax.plot(g, nth["back"], "o-", color=ORANGE, lw=2, label="いちばん後ろに置く"); ax.plot(g, nth["front"], "s--", color=BLUE, lw=2, label="いちばん前に置く")
    ax.text(1.15, nth["back"][0], f"{R(nth['back'][0], 1):.0f}番目", va="center", fontsize=9, color=ORANGE); ax.text(1, nth["front"][0] - 4, f"{R(nth['front'][0], 1):.1f}番目", va="top", ha="center", fontsize=9, color=BLUE)
    ax.text(6, 32, "2回目からは、どちらに置いても同じ番目", ha="center", fontsize=9); ax.set_xticks(g); ax.set_ylim(0, 110); ax.set_xlim(.5, 10.5)
    ax.set_xlabel("足した物を使うのが何回目か"); ax.set_ylabel("足した物の探す回数の平均（番目）"); ax.legend(frameon=False, fontsize=9); ax.set_title("違うのは最初の1回だけ"); save(fig, "a2860_by_nth_use.png", SRC)

    # 図3：何回使われるまで数えるか
    fig, ax = plt.subplots(figsize=(8, 4.4)); g = np.arange(2, 31)
    for s, col in ((.01, GRAY), (.02, BLUE), (.05, ORANGE)):
        E = c.front_item_means(np.append(c.shares() * (1 - s), s))[-1]; ax.plot(g, (101 + (g - 1) * E) / (g * E), color=col, lw=2, label=f"足した物が使う回数の{int(s * 100)}%（式）")
        pts = [(d["until_uses"], d["own_ratio"][0]) for d in S.values() if d["rule"] == NAME["front"] and d["new_share"] == s]
        ax.plot(*zip(*pts), "o", color=col, ms=7)
        for u, v in pts:
            low = s == .01 or u == 20          # 線が重なる所は、線の下に点と同じ色で書く
            ax.text(u if low else u + .4, v - .28 if low else v + .08, f"{R(v, 2):.2f}倍", fontsize=9, color=col, va="top" if low else "baseline", ha="center" if low else "left")
    ax.axhline(1, color=INK, lw=.8, ls=":"); ax.set_xlim(1, 30.5); ax.set_ylim(.5, 5); ax.set_xticks([2, 5, 10, 15, 20, 25, 30]); ax.set_xlabel("足した物が何回使われるまで数えるか"); ax.set_ylabel("後ろに置く ÷ 前に置く（足した物だけ、倍）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("何倍かは、どこまで数えるかで決まる（丸は数えた値）"); save(fig, "a2860_ratio_by_until.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
