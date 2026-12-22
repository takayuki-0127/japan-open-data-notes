"""3064 土地の3割が掘れず、場所がそちらに偏っていると、掘れる所だけの結果から見込む場所の数は本当の何%になるのか？（試し掘りの間隔）

共通の場（場の種3057、5,000回）の土地を36m四方の100ますに分け、30ますを掘れない所にする。
場所の真ん中は、1㎡あたりで掘れない側に3倍多く置く。掘れる所の穴で見つかった数を、見つかる割合（式）と掘れる広さで割り戻す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3064
SRC = "出典：作成者が置いた架空のデータ（記事3064、乱数の種 3057）"
REMAKE = tuple(range(306401, 306406))      # 場を作り直す確かめの種
CELL = 36.                                 # ますの1辺（m）
WS = (.5, 1., 2., 3., 5.)                  # 1㎡あたりで、掘れない側が掘れる側の何倍多いか
HOW = {"strip": "片側にまとまる", "apart": "ばらばら"}


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def pct(f):
    """1回ごとの割合（%）"""
    return 100. * f.mean(-1)


def rng(*k):
    return np.random.default_rng(list(k))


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
    """図に付ける幅（平均と、平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def sg(x, nd=1):
    """符号つきの表示"""
    v = round_half_up(x, nd); return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.{nd}f}"


EB = {"ecolor": INK, "elinewidth": 1}

def blocked(seed, how):
    """100ますのうち掘れない30ます［回×100］。strip 土地の左の3列、apart 回ごとにでたらめ"""
    m = np.zeros((RUNS, 100), bool)
    if how == "strip": m[:, :30] = True
    else: np.put_along_axis(m, rng(seed, 7).random((RUNS, 100)).argsort(1)[:, :30], True, 1)
    return m


def survey(seed, F, how, w, d, s=20., p=OUT):
    """場所を置き、掘れる所の穴だけで数える。返す値：見つかったか・真ん中が掘れない側か［回×場所］、真ん中の位置、掘れないます"""
    v, c, o = rng(seed, 4).random((RUNS, SITES)), rng(seed, 5).random((RUNS, SITES)), rng(seed, 6).random((RUNS, 1, 2))
    m = blocked(seed, how); order = np.argsort(~m, 1, kind="stable"); inb = v < .3 * w / (.3 * w + .7)      # order は掘れないますが先
    k = np.where(inb, (c * 30).astype(int), 30 + (c * 70).astype(int)); cell = np.take_along_axis(order, k, 1)
    xy = np.stack([cell // 10, cell % 10], -1) * CELL + F["xy"] % CELL
    dx, dy, i, j = holes_near(xy, s, d / 2, shift=o); hx, hy = [((z + o[..., a, None]) * s) % LAND for a, z in ((0, i), (1, j))]
    r = np.broadcast_to(np.arange(RUNS)[:, None, None], i.shape); ok = ~m[r, np.minimum(hx // CELL, 9).astype(int) * 10 + np.minimum(hy // CELL, 9).astype(int)]
    f = found_by_count((ok & (dx ** 2 + dy ** 2 < d * d / 4)).sum(-1), F["u"], p)
    return f, inb, xy, m, o


def one(seed, F, how, w, d):
    """見込み（見つかった数÷見つかる割合÷0.7）が本当の20か所の何%か。掘れる側の場所とはみ出しで見つかった分に分ける"""
    f, inb, _, _, _ = survey(seed, F, how, w, d); q = area_share(d, 20., OUT); g = 100 / q / .7 / SITES; e = g * f.sum(1)
    return {"how": how, "bias": w, "diam_m": d, "found_rate_formula_pct": 100 * q, "sites_in_blocked_pct": float(100 * .3 * w / (.3 * w + .7)), "formula_pct": float(100 / (.7 + .3 * w)), "estimate_pct": m3(e), "estimate_swing": swing(e),
            "not_scaled_pct": m3(.7 * e), "found_sites": m3(f.sum(1)), "from_dug_side_pct": m3(g * (f & ~inb).sum(1)), "from_blocked_side_pct": m3(g * (f & inb).sum(1)), "blocked_share_of_found_pct": b3(lambda x, y: 100 * x / y, (f & inb).sum(1), f.sum(1))}


def border(seed, how):
    """掘れる所と掘れない所の境の長さ（m）［回］。土地の端は反対側とつながる"""
    g = blocked(seed, how).reshape(RUNS, 10, 10)
    return CELL * sum((g != np.roll(g, 1, a)).sum((1, 2)) for a in (1, 2))


def main():
    t0 = time.time(); res = {"field_check": check_field()}; F = make_field()
    res["by_bias"] = [one(NO, F, h, w, 20.) for h in HOW for w in WS]
    res["main"] = [r for r in res["by_bias"] if r["bias"] == 3]
    res["by_diam"] = [one(NO, F, h, 3., d) for h in HOW for d in (10., 20., 30., 40.)]
    res["border_m"] = {h: m3(border(NO, h)) for h in HOW}
    res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); res["remake"].append({"seed": sd, **{f"{h}_{str(w).rstrip('0').rstrip('.')}": one(sd, G, h, w, 20.)["estimate_pct"] for h in HOW for w in (.5, 1., 3.)}})
    json.dump(res, open(RES / "a3064_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_bias.csv", res["by_bias"]); write_csv(RES / "by_diam.csv", res["by_diam"]); write_csv(DATA / "remake.csv", res["remake"])

    HB = {"color": LIGHT, "edgecolor": INK, "linewidth": .8, "hatch": "//"}; X = np.arange(len(WS))
    # 図1：偏りの強さごとの見込み
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 7), sharex=True)
    for ax, h in zip(axes, HOW):
        r = [z for z in res["by_bias"] if z["how"] == h]; v, e = err(r, "estimate_pct")
        for i, z in enumerate(r): ax.bar(i, v[i], .6, yerr=e[:, i:i + 1], error_kw=EB, label={0: "場所が掘れない側か掘れる側に偏る", 1: "偏りなし（1倍）"}.get(i), **({"color": BLUE} if z["bias"] == 1 else HB))
        ax.plot(X, [z["formula_pct"] for z in r], ls="none", marker="D", ms=8, mfc=GRAY, mec="white", label="式（真ん中が掘れる側の場所だけ見つかるなら）")
        for i, z in zip(X, r): ax.text(i, max(z["estimate_pct"][2], z["formula_pct"]) + 5, t(z["estimate_pct"][0], 1) + "%", ha="center")
        ax.axhline(100, color=INK, ls=":", lw=1.2); ax.set_ylim(0, 142); ax.set_yticks(range(0, 121, 20)); ax.set_ylabel("本当の数に対する見込み（%）"); ax.set_title(f"掘れない所が{HOW[h]}", fontsize=12)
    axes[0].legend(frameon=False, loc="upper right", fontsize=9.5, bbox_to_anchor=(1, 1.04)); axes[1].set_xticks(X); axes[1].set_xticklabels(["0.5倍", "1倍", "2倍", "3倍", "5倍"]); axes[1].set_xlabel("1㎡あたりで、掘れない側に場所が何倍多いか")
    fig.suptitle("掘れる所だけの結果から見込む場所の数は、偏りの強さで変わる", fontsize=13); fig.tight_layout()
    save(fig, "a3064_by_bias.png", SRC + "。径20m・20mおき・物の出る割合50%。縦の細い線は5,000回の平均の幅")

    # 図2：径ごと
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True); K = np.arange(4)
    for ax, h in zip(axes, HOW):
        r = [z for z in res["by_diam"] if z["how"] == h]; a = np.array([z["from_dug_side_pct"][0] for z in r]); b = np.array([z["from_blocked_side_pct"][0] for z in r]); v, e = err(r, "estimate_pct")
        ax.bar(K, a, .6, color=LIGHT, edgecolor=INK, linewidth=.8, label="真ん中が掘れる側の場所の分"); ax.bar(K, b, .6, bottom=a, color="white", edgecolor=INK, linewidth=.8, hatch="xx", label="真ん中が掘れない側で、はみ出して見つかった分"); ax.errorbar(K, v, yerr=e, ls="none", ecolor=INK, elinewidth=1)
        for i, z in enumerate(r): ax.text(i, z["estimate_pct"][2] + (7 if z["estimate_pct"][2] > 90 else 2), t(v[i], 1) + "%", ha="center")
        ax.axhline(62.5, color=GRAY, lw=1.6, ls="--", label="式の値 62.5%"); ax.axhline(100, color=INK, ls=":", lw=1.2); ax.set_xticks(K); ax.set_xticklabels(["10m", "20m", "30m", "40m"]); ax.set_xlabel("場所の径"); ax.set_title(f"掘れない所が{HOW[h]}", fontsize=12); ax.set_ylim(0, 135); ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("本当の数に対する見込み（%）"); axes[0].legend(frameon=False, loc="upper left", fontsize=9.5); fig.suptitle("掘れない側に3倍多いとき：場所が大きいほど、はみ出して見つかる分が増える", fontsize=13); fig.tight_layout()
    save(fig, "a3064_by_diameter.png", SRC + "。20mおき・物の出る割合50%。縦の細い線は5,000回の平均の幅")

    # 図3：1回目の土地
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.8))
    for ax, h in zip(axes, HOW):
        f, inb, xy, m, o = survey(NO, F, h, 3., 20.)
        for c in np.flatnonzero(m[0]): ax.add_patch(plt.Rectangle((c // 10 * CELL, c % 10 * CELL), CELL, CELL, fc="none", ec=GRAY, hatch="///", lw=0))
        q = [(np.arange(18) + o[0, 0, a]) * 20 for a in (0, 1)]; gx, gy = [z.ravel() for z in np.meshgrid(*q)]; ok = ~m[0, (gx // CELL).astype(int) * 10 + (gy // CELL).astype(int)]; ax.scatter(gx[ok], gy[ok], s=7, color=INK, zorder=4)
        for k in range(SITES):
            for ox in (-LAND, 0, LAND):
                for oy in (-LAND, 0, LAND): ax.add_patch(plt.Circle(xy[0, k] + (ox, oy), 10, fc=LIGHT if f[0, k] else "white", ec=INK, lw=1, zorder=3))
        ax.set_xlim(0, LAND); ax.set_ylim(0, LAND); ax.set_aspect("equal"); ax.set_xticks(range(0, 361, 72)); ax.set_yticks(range(0, 361, 72)); ax.set_xlabel("m"); ax.set_title(f"{HOW[h]}：掘れない側に{int(inb[0].sum())}か所、見つかった{int(f[0].sum())}か所", fontsize=11)
    H = [plt.Rectangle((0, 0), 1, 1, fc="none", ec=GRAY, hatch="///", lw=0, label="掘れない所"), plt.Line2D([], [], ls="none", marker="o", ms=11, mfc=LIGHT, mec=INK, label="見つかった場所"), plt.Line2D([], [], ls="none", marker="o", ms=11, mfc="white", mec=INK, label="見落とした場所"), plt.Line2D([], [], ls="none", marker="o", ms=3, color=INK, label="穴")]
    fig.legend(handles=H, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.01)); fig.suptitle("掘れない3割の置き方2通り（1回目の土地。場所は掘れない側に3倍多い）", fontsize=13); fig.tight_layout(rect=(0, .08, 1, 1))
    save(fig, "a3064_land_example.png", SRC + "。360m四方、場所の径20m、20mおき")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
