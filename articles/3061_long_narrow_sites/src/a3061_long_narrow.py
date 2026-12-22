"""3061 広さが同じでも長さが幅の4倍ある細長い場所は、円い場所より見つかる割合が何ポイント違い、広さが変わるとその差はどうなるのか？（試し掘りの間隔）

共通の場（場の種3057、5,000回）の円い場所を、広さが同じで長さが幅の4倍ある長円に置きかえる（向きは場所ごとにでたらめ）。
20mおきに四角く並べた穴で、見つかる割合の差（細長い−円）を、広さ・向き・細長さ・間隔ごとに数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3061
SRC = "出典：作成者が置いた架空のデータ（記事3061、乱数の種 3057）"
REMAKE = tuple(range(306101, 306106))      # 場を作り直す確かめの種
D_MAIN = (10., 15., 20., 25., 30., 40.)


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

def long_hits(xy, d, step, times, ang):
    """広さが径 d の円と同じで、長さが幅の times 倍ある長円に当たった穴の数。1,000回ずつ分けて数える"""
    a, c = d / 2 * np.sqrt(times), d / 2 / np.sqrt(times); out = []
    for s in range(0, len(xy), 1000):
        dx, dy, _, _ = holes_near(xy[s:s + 1000], step, a); co, si = np.cos(ang[s:s + 1000])[..., None], np.sin(ang[s:s + 1000])[..., None]
        out.append((((dx * co + dy * si) / a) ** 2 + ((dy * co - dx * si) / c) ** 2 < 1).sum(-1))
    return np.concatenate(out)


def long_share(d, step, times, ps, cells=100, angles=60):
    """比べる式：並びの1ますを100×100、向きを0〜45度で60に区切り（並びは90度回しても裏返しても同じ）、見つかる割合を平均する"""
    g = (np.arange(cells) + .5) / cells * step; x, y = np.meshgrid(g, g); xy = np.stack([x, y], -1).reshape(1, -1, 2)
    v = np.zeros(len(ps))
    for a in (np.arange(angles) + .5) / angles * np.pi / 4:
        n = long_hits(xy, d, step, times, np.full(xy.shape[:2], a)); v += [(1 - (1 - p) ** n).mean() for p in ps]
    return [float(100 * z / angles) for z in v]


def pair(F, d, step, times, ang, p):
    """同じ場所・同じ穴の値で、円い場所と細長い場所の見つかる割合と差"""
    n, m = hit_count(F["xy"], d, step), long_hits(F["xy"], d, step, times, ang)
    c, e = pct(found_by_count(n, F["u"], p)), pct(found_by_count(m, F["u"], p))
    return {"same_area_diam_m": d, "step_m": step, "times": times, "out_pct": 100 * p, "circle_pct": m3(c), "long_pct": m3(e), "diff_pt": m3(e - c)}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); A = rng(NO, 4).random((RUNS, SITES)) * np.pi; Z = np.zeros((RUNS, SITES))
    res["main"] = [pair(F, d, 20., 4, A, p) for p in (.5, 1.) for d in D_MAIN]
    fm = []
    for d in (10., 12., 14., 15., 16., 18., 20., 21., 22., 23., 24., 25., 26., 28., 30., 35., 40., 50.):
        L = long_share(d, 20., 4, (.5, 1.)); C = [100 * area_share(d, 20., p, cells=500) for p in (.5, 1.)]
        fm.append({"same_area_diam_m": d, "circle_50_pct": C[0], "long_50_pct": L[0], "diff_50_pt": L[0] - C[0], "circle_100_pct": C[1], "long_100_pct": L[1], "diff_100_pt": L[1] - C[1]})
    res["formula"] = fm
    res["holes_hit"] = []
    for d in (20., 30.):
        for nm, n in (("circle", hit_count(F["xy"], d, 20.)), ("long", long_hits(F["xy"], d, 20., 4, A))):
            res["holes_hit"].append({"same_area_diam_m": d, "shape": nm, "mean_holes": m3(n.mean(1)), **{f"hit{k}_pct": float(100 * (n == k).mean()) for k in range(4)}, "hit4up_pct": float(100 * (n >= 4).mean()), "max_holes": int(n.max())})
    res["by_times"] = [pair(F, 20., 20., k, A, p) for p in (.5, 1.) for k in (2, 3, 4, 8)]
    res["by_angle"] = [{"angle_deg": g, **pair(F, d, 20., 4, Z + np.radians(g), p)} for d in (20., 30.) for p in (.5, 1.) for g in (0., 5., 10., 15., 22.5, 30., 45.)]
    res["by_step"] = [pair(F, d, s, 4, A, .5) for s in (10., 20., 30.) for d in (10., 20., 30., 40.)]
    res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); B = rng(sd, 4).random((RUNS, SITES)) * np.pi; r = {"seed": sd}
        for p in (.5, 1.):
            for d in D_MAIN: r[f"diff_{int(100 * p)}_{int(d)}m"] = pair(G, d, 20., 4, B, p)["diff_pt"]
        r["diff_50_30m_angle45"] = pair(G, 30., 20., 4, Z + np.radians(45), .5)["diff_pt"]
        res["remake"].append(r)
    json.dump(res, open(RES / "a3061_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_area.csv", res["main"]); write_csv(RES / "by_angle.csv", res["by_angle"]); write_csv(RES / "by_times.csv", res["by_times"]); write_csv(RES / "by_step.csv", res["by_step"])
    write_csv(DATA / "formula_by_area.csv", fm); write_csv(DATA / "holes_hit.csv", res["holes_hit"])

    HB = {"color": LIGHT, "edgecolor": INK, "linewidth": .8, "hatch": "//"}; X = np.arange(len(D_MAIN))
    # 図1：広さごとの見つかる割合
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    for ax, p, tt in ((axes[0], 50., "物の出る割合50%"), (axes[1], 100., "必ず物が出る")):
        r = [z for z in res["main"] if z["out_pct"] == p]
        for dx, k, kw, lb in ((-.2, "circle_pct", {"color": BLUE}, "円い場所"), (.2, "long_pct", HB, "細長い場所（長さが幅の4倍）")):
            v, e = err(r, k); ax.bar(X + dx, v, .38, yerr=e, error_kw=EB, label=lb, **kw)
            for i, z in zip(X, v): ax.text(i + dx, z + 1.5, "100" if z == 100 else t(z, 2 if z > 99.9 else 1), ha="center", fontsize=8)
        ax.set_xticks(X); ax.set_xticklabels([f"{int(d)}m" for d in D_MAIN]); ax.set_xlabel("同じ広さの円の径"); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("見つかる割合（%）"); axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("20mおきの穴で見つかる割合：円い場所と細長い場所", fontsize=13); fig.tight_layout()
    save(fig, "a3061_found_by_area.png", SRC + "。細長い場所の向きはでたらめ。縦の細い線は5,000回の平均の幅")

    # 図2：差
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for p, ls, mk in ((50., "-", "o"), (100., "--", "s")):
        r = [z for z in res["main"] if z["out_pct"] == p]; v, e = err(r, "diff_pt"); nm = "物の出る割合50%" if p == 50 else "必ず物が出る"
        ax.plot([z["same_area_diam_m"] for z in fm], [z[f"diff_{int(p)}_pt"] for z in fm], color=GRAY, ls=ls, lw=1.6, label=nm + "（式）")
        ax.errorbar([z["same_area_diam_m"] for z in r], v, yerr=e, color=LIGHT, ls="none", marker=mk, ms=9, mec=INK, ecolor=INK, elinewidth=1, label=nm + "（数えた値）")
    ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xlim(8, 52); ax.set_ylim(-15, 2.5); ax.set_xlabel("同じ広さの円の径（m）"); ax.set_ylabel("見つかる割合の差（細長い−円、ポイント）")
    ax.set_title("20mおきのこの場では、差は径20〜25mほどの広さで開く"); ax.legend(frameon=False, loc="lower right")
    save(fig, "a3061_difference.png", SRC + "。20mおき、向きはでたらめ。縦の細い線は5,000回の平均の幅")

    # 図3：向き
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for d, ls, mk in ((20., "-", "o"), (30., "--", "s")):
        r = [z for z in res["by_angle"] if z["out_pct"] == 50 and z["same_area_diam_m"] == d]; v, e = err(r, "diff_pt")
        ax.errorbar([z["angle_deg"] for z in r], v, yerr=e, color=INK, lw=1, ls=ls, marker=mk, ms=9, mfc=LIGHT, mec=INK, ecolor=INK, elinewidth=1, label=f"径{int(d)}mの円と同じ広さ")
    ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks([0, 5, 10, 15, 22.5, 30, 45]); ax.set_xticklabels(["0", "5", "10", "15", "22.5", "30", "45"]); ax.set_ylim(-12.5, 2)
    ax.set_xlabel("場所の長い向きと穴の列の角度（度）。0度は列に平行"); ax.set_ylabel("見つかる割合の差（細長い−円、ポイント）"); ax.set_title("向きがそろうと、差は向きしだいで大きく変わる"); ax.legend(frameon=False, loc="lower right")
    save(fig, "a3061_angle.png", SRC + "。20mおき、物の出る割合50%。縦の細い線は5,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
