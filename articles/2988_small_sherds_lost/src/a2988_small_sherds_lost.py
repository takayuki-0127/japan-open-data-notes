"""2988 小さいかけらほど残りにくい場所では、残る割合の平均が同じ30%でも、底がふつうの広さの片のときといちばん広い片のときとで、底の数・ふちの長さの合計・かけらの数から出す見込みは、どちら向きに何%ずれるのか？（かけらの数）

共通の場（場の種2985、器200個、2,000回）。片ごとの残る割合を、広さの平方根に比例（上限1、片の数で量った平均30%）とする。
底の数・ふちの長さの合計・かけらの数を、どれも30%で割り戻し、200個からのずれを見る。底の片がふつうの広さ・いちばん広い・いちばん狭いの3通りで数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2988
SRC = "出典：作成者が置いた架空のデータ（記事2988、乱数の種 2985）"
REMAKE = tuple(NO * 100 + i for i in range(1, 6))      # 場を作り直す確かめの種
BASES = (("usual", "ふつうの広さ"), ("max", "いちばん広い"), ("min", "いちばん狭い"))
WAYS = (("base", "底の数から", ORANGE), ("rim", "ふちの長さの合計から", GREEN), ("pieces", "かけらの数から", PURPLE))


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
    """棒や点に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=1):
    return f"{round_half_up(abs(x), nd):.{nd}f}"


def sg(x, nd=1):
    """符号つきの文字"""
    s = t(x, nd); return s if float(s) == 0 else ("+" if x > 0 else "−") + s


EB = {"ecolor": INK, "elinewidth": 1.1, "capsize": 2.5}


def rates(F, p=.3, power=.5):
    """片ごとの残る割合（ない片は0）。power=0 はどの片も同じ"""
    if power == 0: return np.where(F["area"] > 0, p, 0.)
    return np.minimum(1, size_scale(F, p, power) * F["area"] ** power) * (F["area"] > 0)


def off(F, k, p):
    """3つの見込みの、200個からのずれ（%）。k は残る・残らない、または片ごとの残る割合"""
    return {"base": count_base(k) / p / 2 - 100, "rim": sum_rim(F, k) / p / 2 - 100, "pieces": count_pieces(k) / (p * F["n"].mean()) / 2 - 100}


def row(F, name, base, p=.3, power=.5, q=None):
    q = rates(F, p, power) if q is None else q; r = {"name": name, "base_piece": base, "keep_pct": round(100 * p), "power": power}
    a, b = off(F, F["u"] < q, p), off(F, q, p)
    for w, _, _ in WAYS: r[w] = m3(a[w]); r[w + "_swing"] = swing(a[w]); r[w + "_by_rate"] = m3(b[w])
    return r


def main():
    t0 = time.time(); res = {"field_check": check_field(), "main": [], "by_size": [], "power": [], "settings": []}
    nm = dict(BASES)
    for b, l in BASES:
        F = make_field(base=b); q = rates(F); k = F["u"] < q; real = F["area"] > 0
        r = row(F, "主な場", l, q=q); r["kept_pct_pieces"] = float(100 * k.sum() / real.sum()); r["kept_pct_base"] = float(100 * k[:, :, 0].mean()); r["kept_pct_rim_length"] = float(100 * (F["rim"] * k).sum() / F["rim"].sum())
        r["base_area_mean"] = float(F["area"][:, :, 0].mean()); r["all_area_mean"] = float(F["area"].sum() / real.sum()); res["main"].append(r)
        for j, s in enumerate(KINDS):
            v = F["kind"] == j; res["by_size"].append({"base_piece": l, "size": s, "kept_pct_pieces": float(100 * k[:, v].sum() / real[:, v].sum()), "kept_pct_base": float(100 * k[:, v, 0].mean()), "kept_pct_rim_length": float(100 * (F["rim"][:, v] * k[:, v]).sum() / F["rim"][:, v].sum())})
        if b == "usual":
            rim = F["rim"]; res["by_rim_length"] = []
            for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1.01)):
                w = (rim > lo) & (rim <= hi) if lo else (rim > 0) & (rim <= hi); res["by_rim_length"].append({"rim_over": lo, "rim_to": min(hi, 1), "pieces_pct": float(100 * w.sum() / (rim > 0).sum()), "length_pct": float(100 * rim[w].sum() / rim.sum()), "kept_pct": b3(lambda x, y: 100 * x / y, (k & w).sum((1, 2)), w.sum((1, 2)))})
            a = F["area"]; c = 1.
            for _ in range(60): c *= .3 / ((np.minimum(1, c * a ** .5) * a).sum() / a.sum())
            z = np.minimum(1, c * a ** .5); res["settings"].append({**row(F, "平均30%を広さで量る", l, q=z), "kept_pct_pieces": float(100 * (F["u"] < z).sum() / real.sum())}); del a, z
        for pw in (0, .25, .5, 1.):
            if b != "min": res["power"].append(row(F, "効き方", l, power=pw))
        if b != "min": res["settings"] += [row(F, f"残る{round(100 * p)}%", l, p=p) for p in (.1, .6)]
        del F, q, k, real
    for name, kw in (("器の広さが全部同じ（1・1・1）", dict(surface=(1., 1., 1.))), ("大の器の広さを8に（1・2・8）", dict(surface=(1., 2., 8.))), ("片の広さのばらつきを大きく", dict(shape=1.))):
        for b in ("usual", "max"): F = make_field(base=b, **kw); res["settings"].append({**row(F, name, nm[b])}); del F
    for r in res["settings"]: r.setdefault("kept_pct_pieces", "")
    res["remake"] = []
    for sd in REMAKE:
        for b in ("usual", "max"): F = make_field(sd, base=b); res["remake"].append({"seed": sd, **row(F, "作り直し", nm[b])}); del F

    json.dump(res, open(RES / "a2988_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for n in ("main", "settings", "by_size", "remake", "by_rim_length"): write_csv(RES / (n + ".csv"), res[n])
    write_csv(DATA / "power.csv", res["power"])

    # 図1：底の片の広さ3通り
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for ax, r in zip(axes, res["main"]):
        for i, (w, l, c) in enumerate(WAYS):
            v = r[w]; ax.bar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=c, width=.62, error_kw=EB, label=l); ax.text(i, v[0] + (2 if v[0] > -.6 else -2), sg(v[0]) + "%", ha="center", va="bottom" if v[0] > -.6 else "top", fontsize=10.5)
        ax.axhline(0, color=INK, ls=":", lw=1.1); ax.set_xticks(range(3), ["底", "ふち", "かけら"]); ax.set_title("底が" + r["base_piece"].replace("さ", "さの") + "片" + ("（確かめ）" if r["base_piece"] == "いちばん狭い" else ""), fontsize=12); ax.set_ylim(-46, 50)
    axes[0].set_ylabel("200個からのずれ（%）"); h, l = axes[0].get_legend_handles_labels(); fig.suptitle("狭い片ほど残りにくいとき、どの数え方がずれるかは底の片の広さで変わる", fontsize=13); fig.tight_layout()
    fig.legend(h, l, frameon=False, fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(.5, .01)); save(fig, "a2988_three_estimates.png", SRC + "。残る割合の平均は片の数で量って30%。黒い細い線は平均の幅で、ふつうの広さの底は0をまたぐ", y=-.07)

    # 図2：効き方を動かす
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    for ax, l in zip(axes, ("ふつうの広さ", "いちばん広い")):
        s = [r for r in res["power"] if r["base_piece"] == l]
        for (w, lb, c), mk, ls in zip(WAYS, "sDo", ("--", "-", ":")): y, e = err(s, w); ax.errorbar([r["power"] for r in s], y, yerr=e, color=c, marker=mk, ls=ls, ms=6, label=lb, **EB)
        ax.axhline(0, color=INK, ls=":", lw=1); ax.axvline(.5, color=INK, ls=":", lw=1); ax.text(.51, 78, "主な場", fontsize=9.5); ax.set_xticks([0, .25, .5, 1], ["0\n（同じ残り方）", "0.25", "0.5", "1"]); ax.set_title("底が" + l.replace("さ", "さの") + "片", fontsize=12); ax.set_xlabel("広さの効き方（残る割合が広さの何乗に比例するか）")
    axes[0].set_ylabel("200個からのずれ（%）"); axes[0].legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(0, .62)); axes[0].set_ylim(-8, 85)
    fig.suptitle("広さが強く効くほど、ずれが大きくなる数え方がある", fontsize=13); fig.tight_layout(); save(fig, "a2988_power.png", SRC + "。残る割合の平均は30%")

    # 図3：器の広さの置き方で、底のずれの向き
    P = {(r["name"], r["base_piece"]): r["base"] for r in res["settings"] + res["main"]}; ns = ["器の広さが全部同じ（1・1・1）", "主な場", "大の器の広さを8に（1・2・8）"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax, l in zip(axes, ("ふつうの広さ", "いちばん広い")):
        y, e = err([{"v": P[n, l]} for n in ns], "v"); ax.bar(range(3), y, yerr=e, color=ORANGE, width=.58, error_kw=EB, label="底の数から出した見込み"); m = max(abs(y))
        for i, v in enumerate(y): ax.text(i, v + (m * .06 if v > 0 else -m * .06), sg(v) + "%", ha="center", va="bottom" if v > 0 else "top", fontsize=10.5)
        ax.axhline(0, color=INK, ls=":", lw=1.1); ax.set_xticks(range(3), ["器の広さが同じ\n（1・1・1）", "主な場\n（1・2・4）", "大がとても広い\n（1・2・8）"]); ax.set_title("底が" + l.replace("さ", "さの") + "片", fontsize=12)
    axes[0].set_ylim(-10, 15); axes[1].set_ylim(0, 68); axes[0].set_ylabel("200個からのずれ（%）"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("底のずれは、器の大きさごとの広さの置き方でも変わる", fontsize=13); fig.tight_layout(); save(fig, "a2988_surface.png", SRC + "。かっこは小・中・大の器の広さ。左右で縦の目盛りが違う")
    print("秒 %.1f" % (time.time() - t0), res["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
