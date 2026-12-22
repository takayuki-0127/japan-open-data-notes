"""2993 土地の4分の1だけを掘るとかけらの数は4分の1になるのに、つないでまとめた器の数は全体の何%になるのか？（かけらの数）

共通の場（場の種2985、2,000回）で残る割合を30%とし、40m四方の土地の4分の1だけを掘る。
かけらの散らばる広さ（1・3・9m）と、掘る形（角の1か所・細長い1本・5m四方を16か所）を変え、
土地を全部掘ったときのつないだ数の何%になるかを数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2993
SRC = "出典：作成者が置いた架空のデータ（記事2993、乱数の種 2985）"
REMAKE = tuple(range(299301, 299306))      # 場を作り直す確かめの種
P = 0.3
SHAPES = ("角の1か所", "細長い1本", "5m四方を16か所")
SH = np.array(COUNTS) / sum(COUNTS)


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """図に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def share(a, c):
    return 100 * a / c


def dug(x, y, how):
    """掘った4分の1に入る片"""
    if how == "角の1か所":
        return (x < LAND / 2) & (y < LAND / 2)
    if how == "細長い1本":
        return x < LAND / 4
    return (x // 5 % 2 == 0) & (y // 5 % 2 == 0)


def places_no_return(F, spread, seed=FIELD_SEED):
    """確かめ：make_places と同じ乱数で、土地の端を越えた片を反対側から入れない場所"""
    s = F["u"].shape; c = np.random.default_rng([seed, 3]).random((s[0], s[1], 2)) * LAND; g = np.random.default_rng([seed, 4])
    return tuple((c[:, :, a, None] + spread * g.standard_normal(s)).astype(np.float32) for a in (0, 1))


def one(k, d, how, spread, p):
    """全部の土地で残った片 k と、掘った所に入る片 d から、かけら・つないだ数・底の割合を出す"""
    e = k & d; L, A = count_linked(e), count_linked(k)
    return {"shape": how, "spread_m": float(spread), "keep_pct": round(100 * p, 6),
            "pieces_pct": b3(share, count_pieces(e), count_pieces(k)), "linked_pct": b3(share, L, A), "base_pct": b3(share, count_base(e), count_base(k)),
            "linked_n": m3(L), "linked_all_n": m3(A), "linked_pct_swing": swing(100 * L / A),
            "four_times_over_all": b3(lambda a, c: 4 * a / c, L, A), "four_times_n": m3(4 * L)}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); k = keep_even(F, P); kind = F["kind"]
    res["formula"] = {"no_spread_pct": 25.0, "random_quarter_pct": float(100 * (1 - none_share(P / 4) @ SH) / (1 - none_share(P) @ SH)),
                      "random_quarter_pct_by_keep": {str(round(100 * p)): float(100 * (1 - none_share(p / 4) @ SH) / (1 - none_share(p) @ SH)) for p in KEEPS}}
    # 広さ×掘る形（残る30%）
    sweep = []; size = []
    for s in (.001, .5, 1., 2., 3., 5., 7., 9., 12., 20., 1000.):
        x, y = make_places(F, s)
        for how in SHAPES:
            d = dug(x, y, how); sweep.append(one(k, d, how, s, P))
            if how == SHAPES[0] and s in SPREADS:
                for j in range(3):
                    w = kind == j; e = (k & d)[:, w]; size.append({"spread_m": s, "size": KINDS[j], "linked_n": m3(count_linked(e)), "linked_all_n": m3(count_linked(k[:, w])), "linked_pct": b3(share, count_linked(e), count_linked(k[:, w]))})
    res["sweep"] = sweep; res["by_size"] = size
    res["main"] = [r for r in sweep if r["shape"] == SHAPES[0] and r["spread_m"] in SPREADS]
    # 残る割合
    x, y = make_places(F, 3.); keeps = []
    for p in KEEPS:
        kk = keep_even(F, p)
        for how in SHAPES:
            keeps.append(one(kk, dug(x, y, how), how, 3., p))
    res["by_keep"] = keeps
    # 端を越えた片を反対側から入れず、なくなると置く
    nr = []
    for s in SPREADS:
        x, y = places_no_return(F, s); inside = (x >= 0) & (x < LAND) & (y >= 0) & (y < LAND); ki = k & inside
        for how in (SHAPES[0], SHAPES[2]):
            nr.append({**one(ki, dug(x, y, how) & inside, how, s, P), "lost_piece_pct": b3(lambda a, c: 100 * (1 - a / c), count_pieces(ki), count_pieces(k))})
    res["no_return"] = nr
    del F, k, x, y, d, kk, ki, inside, e
    res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); k = keep_even(G, P); r = {"seed": sd}
        for s in SPREADS:
            x, y = make_places(G, s, sd); A = count_linked(k)
            for how, nm in ((SHAPES[0], "corner"), (SHAPES[2], "spots16")):
                r[f"{nm}_{int(s)}m"] = float(100 * count_linked(k & dug(x, y, how)).mean() / A.mean())
        res["remake"].append(r)
    json.dump(res, open(RES / "a2993_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_spread_shape.csv", sweep); write_csv(RES / "by_keep.csv", keeps); write_csv(RES / "no_return.csv", nr)
    write_csv(DATA / "main_corner.csv", res["main"]); write_csv(DATA / "by_size.csv", size)

    # 図1：かけら・底・つないだ数
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); X = np.arange(3)
    for dx, key, c, h, lb in ((-.26, "pieces_pct", PURPLE, "", "かけらの数"), (0, "base_pct", ORANGE, "..", "底の数"), (.26, "linked_pct", BLUE, "", "つないだ数")):
        v, e = err(res["main"], key); ax.bar(X + dx, v, .25, yerr=e, color=c, hatch=h, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label=lb)
        for i, z in zip(X, v): ax.text(i + dx, z + .7, t(z, 1), ha="center", fontsize=10)
    ax.axhline(25, color=INK, ls=":", lw=1.2); ax.text(2.45, 25.4, "4分の1", fontsize=9, ha="left")
    ax.set_xlim(-.5, 2.85); ax.set_ylim(0, 55); ax.set_xticks(X); ax.set_xticklabels([f"散らばる広さ{int(s)}m" for s in SPREADS]); ax.set_ylabel("土地を全部掘ったときを100とした割合（%）")
    ax.set_title("角の4分の1を掘る：つないだ数だけ4分の1より多く残る"); ax.legend(frameon=False, loc="upper left", ncol=3)
    save(fig, "a2993_quarter.png", SRC + "。残る割合30%。縦の細い線は2,000回の平均の幅")

    # 図2：広さと掘る形
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); show = (.5, 1., 2., 3., 5., 7., 9., 12., 20.)
    for how, ls, mk in zip(SHAPES, ("-", "--", "-."), ("o", "s", "^")):
        r = [z for z in sweep if z["shape"] == how and z["spread_m"] in show]; v, e = err(r, "linked_pct")
        ax.errorbar([z["spread_m"] for z in r], v, yerr=e, color=BLUE, ls=ls, marker=mk, ms=6, mfc=BLUE if mk == "o" else "white", ecolor=INK, elinewidth=1, label=how)
    ax.axhline(25, color=INK, ls=":", lw=1.2); ax.text(20, 25.4, "4分の1（25%）", fontsize=9, ha="right")
    f = res["formula"]["random_quarter_pct"]; ax.axhline(f, color=GRAY, ls="--", lw=1.4); ax.text(.1, f + .5, f"片の場所がでたらめなとき（式）{t(f, 1)}%", fontsize=9, ha="left", color=INK)
    ax.set_xlim(0, 20.6); ax.set_ylim(20, 52); ax.set_xticks([1, 3, 5, 7, 9, 12, 20]); ax.set_xlabel("かけらの散らばる広さ（標準偏差、m）"); ax.set_ylabel("つないだ数（全部掘ったときの%）\n縦軸は20%から", linespacing=1.5)
    ax.set_title("同じ4分の1でも、散らばる広さと掘る形で変わる"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .2), title="掘る形")
    save(fig, "a2993_spread_shape.png", SRC + "。残る割合30%。縦の細い線は2,000回の平均の幅")

    # 図3：4倍した数
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for dx, how, h in ((-.27, SHAPES[0], ""), (0, SHAPES[1], "//"), (.27, SHAPES[2], "xx")):
        r = [z for z in sweep if z["shape"] == how and z["spread_m"] in SPREADS]; v, e = err(r, "four_times_n")
        ax.bar(X + dx, v, .26, yerr=e, color=BLUE, hatch=h, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label=how)
        for i, z in zip(X, v): ax.text(i + dx, 12, t(z, 0), ha="center", fontsize=10, color="white", bbox={"fc": BLUE, "ec": "none", "pad": 1.5})
    a = res["main"][0]["linked_all_n"][0]
    ax.axhline(200, color=GRAY, lw=1.6); ax.text(2.47, 203, "本当の200個", fontsize=9)
    ax.axhline(a, color=INK, ls=":", lw=1.2); ax.text(2.47, a - 4, f"全部掘って\nつないだ{t(a, 1)}個", fontsize=9, va="top")
    ax.set_xlim(-.5, 3.05); ax.set_ylim(0, 420); ax.set_xticks(X); ax.set_xticklabels([f"散らばる広さ{int(s)}m" for s in SPREADS]); ax.set_ylabel("4分の1でつないだ数×4（個）")
    ax.set_title("4分の1でつないだ数を4倍すると、広く散るほど多く出る"); ax.legend(frameon=False, loc="upper left", ncol=3, title="掘る形")
    save(fig, "a2993_four_times.png", SRC + "。残る割合30%。縦の細い線は2,000回の平均の幅")

    # 図4：端を越えた片の置き方
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for ax, src, tt in ((axes[0], sweep, "反対側から入れる（主な場）"), (axes[1], nr, "土地の外でなくなる")):
        for dx, how, h in ((-.2, SHAPES[0], ""), (.2, SHAPES[2], "xx")):
            r = [z for z in src if z["shape"] == how and z["spread_m"] in SPREADS]; v, e = err(r, "linked_pct")
            ax.bar(X + dx, v, .38, yerr=e, color=BLUE, hatch=h, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label=how)
            for i, z in zip(X, v): ax.text(i + dx, z + .8, t(z, 1), ha="center", fontsize=10)
        ax.axhline(25, color=INK, ls=":", lw=1.2); ax.set_xticks(X); ax.set_xticklabels([f"{int(s)}m" for s in SPREADS]); ax.set_xlabel("かけらの散らばる広さ"); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 60)
    axes[0].set_ylabel("つないだ数（全部掘ったときの%）"); axes[0].legend(frameon=False, loc="upper left", ncol=2, title="掘る形")
    fig.suptitle("端を越えた片の置き方でも、広さによる動きは変わる", fontsize=13); fig.tight_layout()
    save(fig, "a2993_edge.png", SRC + "。残る割合30%。点線は25%。縦の細い線は2,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
