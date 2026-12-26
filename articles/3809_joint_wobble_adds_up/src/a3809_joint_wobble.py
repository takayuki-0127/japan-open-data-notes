"""3809 つなぎ目が1か所ごとに0.5度ほどばらついて曲がると、部品12本・20本・48本の細長い輪では、最後の端のずれは何倍ずつに広がるのか？（模型の線路）

細長い輪を曲線の側からつなぎ始め、つなぎ目ごとのばらつきを20,000回ずつ入れて、最後の端のずれを数える。
つなぎ始める場所・ばらつきの大きさ・直線の長さ・形を変えた値と、式の値も並べる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *
from common import L, R, S, H, EPS

NO = 3809
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の模型の線路、乱数の種 {NO}"
SD, RUNS = 0.5, 20_000
SIDES = (2, 6, 20)                                  # 片側の直線の本数。部品は12本・20本・48本


def nd(x, n=2):
    """図の字：四捨五入（いらない0は付けない）"""
    s = f"{round_half_up(x, n):.{n}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for x in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in x.values()])


def text(one):
    return "".join("LRSH"[k] for k in one)


def oval(n, start=0):
    """細長い輪：曲線4本・直線 n 本・曲線4本・直線 n 本。start 本目の次からつなぎ始める"""
    return np.roll(one_order("LLLL" + "S" * n + "LLLL" + "S" * n), -start)


def mid(n):
    """直線の途中から始める輪：最後の直線の並びの後ろ半分から"""
    return np.roll(oval(n), n // 2)


def summary(gap, turn):
    m, se = float(gap.mean()), float(gap.std(ddof=1) / len(gap) ** .5)
    return {"mean": m, "half_width95": 1.96 * se, "median": q_inv(gap, .5), "p90": q_inv(gap, .9), "rms": float(np.sqrt((gap ** 2).mean())), "turn_mean_deg": float(turn.mean())}


def three(seed, shape=oval, sd=SD, straight=STRAIGHT):
    """12本・20本・48本を、この順に同じ乱数の続きから引く"""
    rng = np.random.default_rng(seed)
    r = [summary(*wobble(shape(n), sd, RUNS, rng, straight=straight)) for n in SIDES]
    return {"by_length": r, "times_20": r[1]["mean"] / r[0]["mean"], "times_48": r[2]["mean"] / r[0]["mean"]}


def bent_path(one, z, cut=16):
    """つなぎ目を z（ラジアン。2本目の部品の前から順に）だけ曲げたときの、つなぎ目の場所・向きと線の点"""
    c = np.r_[0.0, np.cumsum(z)]; b = np.radians(CURVE_DEG); p = np.zeros(2); a = 0.0; pos, ang, line = [p], [a], []
    for i, k in enumerate(one):
        a = b * np.sum(one[:i] == L) + c[i]; t = np.linspace(0, 1, cut)
        f, g = (np.sin(b * t), 1 - np.cos(b * t)) if k == L else (t * STRAIGHT, 0 * t)
        e = p + np.c_[f * np.cos(a) - g * np.sin(a), f * np.sin(a) + g * np.cos(a)]; line.append(e); p = e[-1]; pos.append(p); ang.append(a + (b if k == L else 0))
    return np.array(pos), np.array(ang), line


def main():
    out = {"field_check": checked()}
    out["main"] = {"parts": [2 * n + 8 for n in SIDES], **three([NO, 1])}
    f = [wobble_formula(oval(n), SD) for n in SIDES]; out["formula"] = {"rms": f, "times_20": f[1] / f[0], "times_48": f[2] / f[0]}
    out["remake"] = [three([NO * 100 + k, 1]) for k in range(1, 6)]
    span = lambda v: [min(v), max(v)]
    out["remake_range"] = {"mean": [span([r["by_length"][i]["mean"] for r in out["remake"]]) for i in range(3)], "times_20": span([r["times_20"] for r in out["remake"]]), "times_48": span([r["times_48"] for r in out["remake"]])}

    # ---- つなぎ始める場所 ----
    f = [wobble_formula(mid(n), SD) for n in SIDES]
    out["start_mid_straight"] = {**three([NO, 2], mid), "formula_rms": f, "formula_times": [f[1] / f[0], f[2] / f[0]]}
    f = [float(np.mean([wobble_formula(oval(n, k), SD) for k in range(2 * n + 8)])) for n in SIDES]
    out["start_anywhere_formula"] = {"rms_mean": f, "times": [f[1] / f[0], f[2] / f[0]]}
    each = []
    for k in range(48):
        one = oval(20, k); g = summary(*wobble(one, SD, RUNS, np.random.default_rng([NO, 3])))
        each.append({"start_part": k + 1, "first_part": "曲線" if one[0] == L else "直線", "gap_mean": g["mean"], "gap_rms": g["rms"], "formula_rms": wobble_formula(one, SD)})
    m = [r["gap_mean"] for r in each]
    out["start_each_48"] = {"max": max(m), "min": min(m), "max_start": 1 + int(np.argmax(m)), "min_start": 1 + int(np.argmin(m)), "max_over_min": max(m) / min(m), "mean": float(np.mean(m)),
                            "rms_minus_formula_max_pct": float(max(100 * abs(r["gap_rms"] / r["formula_rms"] - 1) for r in each))}

    # ---- 決まりを変える ----
    ch = []
    for name, kw in (("主な場（0.5度・直線の長さ1）", {}), ("ばらつき0.25度", dict(sd=.25)), ("ばらつき1度", dict(sd=1.)), ("ばらつき2度", dict(sd=2.)), ("直線の長さ0.7", dict(straight=.7)), ("直線の長さ1.2", dict(straight=1.2))):
        r = three([NO, 1], **kw); ch.append({"rule": name, **{f"gap_mean_{2 * n + 8}": x["mean"] for n, x in zip(SIDES, r["by_length"])}, "times_20": r["times_20"], "times_48": r["times_48"]})
    out["changed"] = ch
    out["shapes_20"] = {n: summary(*wobble(one_order(t), SD, RUNS, np.random.default_rng([NO, 1]))) for n, t in (("四角ふう", "LLSSS" * 4), ("細長い", "LLLLSSSSSSLLLLSSSSSS"), ("八角ふう", "LSSLSLSSLS" * 2))}
    # 前の作りと別の数え方：向きの足し算でなく、部品を1本ずつ置いて端の場所を出す
    rng = np.random.default_rng([NO, 1]); zs, dif = [], []
    for n, r in zip(SIDES, out["main"]["by_length"]):
        z = np.radians(SD) * rng.standard_normal((RUNS, 2 * n + 7)); one = oval(n)
        g = np.array([np.hypot(*bent_path(one, v, 2)[0][-1]) for v in z[:1000]]); w = wobble(one, SD, RUNS, _Same(z))[0]
        dif.append(float(np.abs(g - w[:1000]).max())); i = int(np.argmin(np.abs(w - r["mean"]))); zs.append((one, z[i], float(w[i]), i + 1))
    out["other_way_max_diff"] = max(dif); out["picked_runs"] = [{"run": i, "gap": g} for _, _, g, i in zs]
    dump(out); wcsv(RES / "changed_rules.csv", ch); wcsv(RES / "start_each_48.csv", each)
    wcsv(DATA / "remake.csv", [{"remake": k, **{f"gap_mean_{2 * n + 8}": x["mean"] for n, x in zip(SIDES, r["by_length"])}, "times_20": r["times_20"], "times_48": r["times_48"]} for k, r in enumerate(out["remake"], 1)])

    # ---- 図1：線路の絵 ----
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 4.7), gridspec_kw=dict(height_ratios=[1, 2.2]))
    for j, (one, z, g, _) in enumerate(zs):
        p, a, line = bent_path(one, z)
        for ax, lw in ((axes[0, j], 3), (axes[1, j], 9)):
            for k, e in zip(one, line):
                ax.plot(e[:, 0], e[:, 1], color=BLUE if k == L else ORANGE, lw=lw, solid_capstyle="butt", zorder=2)
            w = np.c_[-np.sin(a), np.cos(a)] * (.3 if lw == 3 else .1)
            for u, v in zip(p - w, p + w):
                ax.plot([u[0], v[0]], [u[1], v[1]], color=INK, lw=.8, zorder=3)
            ax.set_aspect("equal")
        axes[0, j].axis("off"); x0 = p[:, 0].mean(); axes[0, j].set_xlim(x0 - 12, x0 + 12); axes[0, j].set_ylim(-.6, 2.7); axes[0, j].set_title(f"部品{len(one)}本", fontsize=13)
        ax = axes[1, j]; ax.plot([0, p[-1, 0]], [0, p[-1, 1]], color=INK, ls=":", lw=1.5, zorder=4); ax.plot(0, 0, "o", color="white", mec=INK, mew=1.5, ms=8, zorder=5); ax.plot(*p[-1], "o", color=INK, ms=6, zorder=6)
        ax.set_xlim(-.9, .9); ax.set_ylim(-.3, .85); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(GRAY)
        ax.set_xlabel(f"端のまわりを大きくした絵。ずれは半径の{nd(g, 3)}倍", fontsize=10)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=4, label="曲線"), Line2D([], [], color=ORANGE, lw=4, label="直線"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="始めの端"), Line2D([], [], marker="o", ls="", color=INK, label="最後の端")], loc="lower center", bbox_to_anchor=(.5, -.05), ncol=4, frameon=False)
    fig.suptitle("つなぎ目が0.5度ほどばらつく細長い輪（ずれが20,000回の平均にいちばん近い回）", fontsize=13, y=.99); fig.tight_layout(); save(fig, f"a{NO}_tracks.png", SRC, y=-.06)

    # ---- 図2：ずれの平均 ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); x = np.arange(3); a = [r["mean"] for r in out["main"]["by_length"]]; b = [r["mean"] for r in out["start_mid_straight"]["by_length"]]
    ax.bar(x - .2, a, .36, color=BLUE, label="曲線の側からつなぎ始める（主な場）"); ax.bar(x + .2, b, .36, color="white", edgecolor=BLUE, lw=1.6, label="直線の途中からつなぎ始める")
    for r in out["remake"]:
        ax.plot(x - .2 + .12, [v["mean"] for v in r["by_length"]], "o", color=GRAY, ms=4, label="作り直し5通り（主な場）" if r is out["remake"][0] else None)
    for v, d in ((a, -.2), (b, .2)):
        for i in range(3):
            ax.text(i + d, v[i] + .012, f"{nd(v[i], 4)}\n（{nd(v[i] / v[0], 2)}倍）" if i else nd(v[i], 4), ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"部品{n}本" for n in out["main"]["parts"]]); ax.set_ylim(0, .72); ax.set_ylabel("最後の端のずれの平均（曲線の半径＝1）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("ずれは部品の数の倍より速く広がるが、つなぎ始める場所でも変わる"); save(fig, f"a{NO}_mean_gap.png", SRC + "。（　）は12本の何倍か")

    # ---- 図3：つなぎ始める場所 ----
    fig, ax = plt.subplots(figsize=(10, 4.4)); k = np.arange(1, 49)
    for i in range(48):
        ax.bar(k[i], m[i], color=LIGHT, width=.75, label="20,000回の平均" if i == 0 else None)
    ax.plot(k, [r["formula_rms"] for r in each], color=INK, ls=":", lw=1.6, label="式の値（二乗の平均の平方根）")
    for s, e, c, n in ((1, 4, BLUE, "曲線"), (5, 24, ORANGE, "直線"), (25, 28, BLUE, None), (29, 48, ORANGE, None)):
        ax.plot([s - .4, e + .4], [-.02, -.02], color=c, lw=5, solid_capstyle="butt", label=f"始めの部品が{n}" if n else None)
    for i in (int(np.argmax(m)), int(np.argmin(m))):
        ax.text(k[i], m[i] / 2, nd(m[i], 3), ha="center", va="center", rotation=90, fontsize=10)
    ax.set_xlim(0, 49); ax.set_ylim(-.035, 1.0); ax.set_yticks(np.arange(0, .81, .2)); ax.set_xticks([1, 5, 10, 15, 20, 25, 29, 35, 40, 45, 48]); ax.set_xlabel("輪の何本目の部品からつなぎ始めるか"); ax.set_ylabel("最後の端のずれ（曲線の半径＝1）"); ax.legend(frameon=False, ncol=2, loc="upper center")
    ax.set_title("部品48本の細長い輪：同じ形でも、始める場所でずれが変わる"); save(fig, f"a{NO}_start_place.png", SRC)


class _Same:
    """もう引いてある乱数を、common の wobble にそのまま渡すためのもの"""
    def __init__(self, z):
        self.z = z / np.radians(SD)

    def standard_normal(self, size):
        assert self.z.shape == size
        return self.z


if __name__ == "__main__":
    main()
