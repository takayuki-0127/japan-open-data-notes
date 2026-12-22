"""2999 残った写しが5本から12本に増えると、多数決で戻した文の間違いは何割減るのか？（写しの系統）

共通の場（場の種2997、1,000回）。12本は、同じ残る順の先頭から採るので、5本に7本を足したもの。1〜20本の全部も数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2999
SRC = "出典：作成者が置いた架空の場（記事2999、乱数の種 2997）"
REMAKE = (299701, 299702, 299703, 299704)  # 場を作り直す確かめの種


def m3(v):
    """1回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回ごとの振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列（10%点・90%点）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif v is None:                    # 12本が0語で、割り算の幅が出ない所
                o[k] = o[k + "_low"] = o[k + "_high"] = ""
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
    """平均と、図に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def dump(res, name):
    json.dump(res, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


INKBAR = {"ecolor": INK, "elinewidth": 1, "capsize": 3}


def V(F, m):
    """残った m 本の多数決の間違い"""
    return wrong(vote(kept(F, m), F["tie"], F["alt"]))


def cut(x, y):
    """x から y へ何%減るか"""
    return 100 * (1 - y / x)


def compare(name, a, c):
    return {"setting": name, "five": m3(a), "twelve": m3(c), "five_minus_twelve": m3(a - c), "cut_pct": b3(cut, a, c) if c.any() else None, "twelve_more_pct": m3(100. * (c > a)), "same_pct": m3(100. * (c == a)), "twelve_fewer_pct": m3(100. * (c < a))}


SETTINGS = [("間違い0.5%", {"p": .005}), ("間違い3%", {"p": .03}), ("直に写した写し1本", {"first": 1}), ("直に写した写し2本", {"first": 2}), ("直に写した写し5本", {"first": 5}), ("20本とも直に写した", {"first": 20}), ("直前の3本からだけ写す", {"recent": 3})]


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); W = {m: V(F, m) for m in range(1, 21)}; a, c = W[5], W[12]
    res["main"] = {**compare("主な場", a, c), "five_swing": swing(a), "twelve_swing": swing(c), "twelve_to_twenty": m3(c - W[20]), "five_to_twenty_cut_pct": b3(cut, a, W[20])}
    rows = [{"copies": m, "vote": m3(W[m]), "best": m3(wrong(kept(F, m)).min(1)), "swing": swing(W[m]), **({"change_from_one_fewer": m3(W[m] - W[m - 1])} if m > 1 else {"change_from_one_fewer": [0.0, 0.0, 0.0]})} for m in range(1, 21)]
    res["by_copies"] = rows; res["odd_steps"] = {"5→7": m3(W[7] - W[5]), "7→9": m3(W[9] - W[7]), "9→11": m3(W[11] - W[9]), "5→8": m3(W[8] - W[5]), "12→20": m3(W[20] - W[12])}
    del F
    rob = [res["main"] | {"twenty": m3(W[20])}]; rob = [{k: rob[0][k] for k in ("setting", "five", "twelve", "five_minus_twelve", "cut_pct", "twelve_more_pct", "same_pct", "twelve_fewer_pct", "twenty")}]
    for name, kw in SETTINGS:
        F = make_field(**kw); rob.append({**compare(name, V(F, 5), V(F, 12)), "twenty": m3(V(F, 20))}); del F
    res["robust"] = rob; res["remake"] = []
    for s in REMAKE:
        F = make_field(s); res["remake"].append({"seed": s, **compare("作り直し", V(F, 5), V(F, 12))}); del F
    dump(res, "a2999_main.json"); write_csv(RES / "by_copies.csv", rows); write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "runs_five_twelve.csv", [{"run": i + 1, "five_wrong": int(p), "twelve_wrong": int(q)} for i, (p, q) in enumerate(zip(a, c))])

    # 図1：残った本数と間違い
    x = np.arange(1, 21); y, e = err(rows, "vote"); z, ez = err(rows, "best"); fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.errorbar(x, y, yerr=e, color=BLUE, marker="o", ms=5, ecolor=INK, elinewidth=1, label="多数決で戻した文"); ax.errorbar(x, z, yerr=ez, color=ORANGE, marker="s", ms=4.5, ecolor=INK, elinewidth=1, ls="--", label="いちばん良い1本（答えを知っているから選べる）")
    for n, dx, dy in ((5, 0, -24), (12, 0, 14), (20, -8, 14)): ax.annotate(f"{n}本 {t(y[n-1])}語", (n, y[n - 1]), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=10, color=BLUE, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=5)
    ax.vlines([5, 12], 0, 24, color=INK, ls=":", lw=1); ax.set_xticks(x); ax.set_ylim(0, 31); ax.set_xlim(.4, 21); ax.set_xlabel("残った写しの本数"); ax.set_ylabel("もとの文と違う語（語）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("5本から先は、増やしても少しずつしか減らない")
    save(fig, "a2999_by_copies.png", SRC + "。細い縦線は1,000回の平均の幅")

    # 図2：直に写した写しの本数
    pick = ("直に写した写し1本", "直に写した写し2本", "主な場", "直に写した写し5本", "20本とも直に写した", "直前の3本からだけ写す"); R = [next(r for r in rob if r["setting"] == n) for n in pick]; k = np.arange(len(R)); fig, ax = plt.subplots(figsize=(9, 4.8))
    for key, dx, st, lab in (("five", -.2, {"color": "white", "edgecolor": BLUE, "hatch": "//"}, "5本残ったとき"), ("twelve", .2, {"color": BLUE}, "12本残ったとき")):
        y, e = err(R, key); ax.bar(k + dx, y, .38, yerr=e, error_kw=INKBAR, label=lab, **st)
        for p, q, u in zip(k + dx, y, e[1]): ax.text(p, q + u + .6, "0" if q == 0 else t(q, 1) if q >= .05 else t(q, 3), ha="center", fontsize=9.5)
    lab = ("直に写した\n写し1本", "2本", "3本\n（主な場）", "5本", "20本とも", "3本で、直前の\n3本からだけ写す"); ax.set_xticks(k, [f"{n}" for n in lab]); ax.set_ylim(0, 50); ax.set_ylabel("もとの文と違う語（語）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    for i, r in enumerate(R): ax.text(i, -9.6, f"減り {t(r['cut_pct'][0], 1)}%" if r["five"][0] > .05 else "ほとんど0", ha="center", fontsize=10)
    ax.set_title("何割減るかは、直に写した写しの本数と写し方で大きく変わる"); save(fig, "a2999_settings.png", SRC + "。棒の先の細い線は1,000回の平均の幅", y=-.08)

    # 図3：1回ごとの差
    d = c - a; q, n = np.unique(np.clip(d, -25, 20), return_counts=True); m = res["main"]; fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for s, st, lab in ((q < 0, {"color": BLUE}, f"12本の方が少ない {t(m['twelve_fewer_pct'][0], 1)}%"), (q == 0, {"color": "white", "edgecolor": INK}, f"同じ語数 {t(m['same_pct'][0], 1)}%"), (q > 0, {"color": "white", "edgecolor": BLUE, "hatch": "//"}, f"12本の方が多い {t(m['twelve_more_pct'][0], 1)}%")): ax.bar(q[s], n[s], .86, label=lab, **st)
    ax.axvline(float(d.mean()), color=INK, ls=":", lw=1.6, label=f"差の平均 −{t(-float(d.mean()), 3)}語"); ax.set_xlabel("12本の多数決の間違い−5本の多数決の間違い（語）"); ax.set_ylabel("回数（回）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("7本足しても、多数決の間違いがかえって増える回が約4分の1")
    save(fig, "a2999_runs.png", SRC + "。両端の棒は、25語以上減った回と20語以上増えた回をまとめた")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
