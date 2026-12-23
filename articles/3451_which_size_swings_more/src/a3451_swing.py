"""3451 同じ500個で200枚の模様を作ると、いちばん遠い粒までの半径の振れは、全部の粒の真ん中からの距離の平均の振れの何倍なのか？（枝模様の育て方）

同じ200枚を2つの物差しで測り、標準偏差をマスのままと、平均に対する%とで比べる。
50枚ずつに分けた場合、粒の数、くっつく決まりを変えた場合、作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (grow, far, mean_away, field_check, rounded, round_half_up, save, FIELD_EXPECTED, RES, DATA,
                    BLUE, ORANGE, GREEN, INK)

SRC = "出典：作成者が置いた架空の枝模様（記事3451。乱数の種 3441）"
SRC2 = "出典：作成者が置いた架空の枝模様（記事3451。乱数の種 3441、くっつく決まりを変えた分は 3451）"
SEED = 3451
REMAKE = [344101, 344102, 344103, 344104, 344105]


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def check_field(f=None):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(v, nd=2):
    return f"{round_half_up(v, nd):,.{nd}f}"


def bars(ax, at, bands, faces, edges=None, hatches=None, width=0.6, nd=1, gap=0.02, unit=""):
    """棒と95%の幅と値"""
    high = max(b[2] for b in bands)
    for i, (p, b) in enumerate(zip(at, bands)):
        ax.bar(p, b[0], width, color=faces[i], edgecolor=(edges or faces)[i], linewidth=1.2, hatch=(hatches or [None] * len(bands))[i])
        ax.errorbar(p, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
        ax.text(p, b[2] + high * gap, show(b[0], nd) + unit, ha="center", va="bottom", fontsize=9)


def sd(a, b):
    """標準偏差どうしの倍率"""
    return a.std(ddof=1) / b.std(ddof=1)


def cv(a, b):
    """平均に対する%どうしの倍率"""
    return sd(a, b) * b.mean() / a.mean()


def pick_band(fn, *cols, reps=2000):
    """模様を選び直した幅（2.5〜97.5%、選び直しの種1）"""
    g = np.random.default_rng(1); n = len(cols[0]); r = np.empty(reps)
    for k in range(reps):
        i = g.integers(0, n, n); r[k] = fn(*[x[i] for x in cols])
    return float(fn(*cols)), float(np.quantile(r, .025)), float(np.quantile(r, .975))


def both(a, b):
    return {"times": pick_band(sd, a, b), "times_pct": pick_band(cv, a, b)}


def main():
    t0 = time.time()
    g = grow(grains=1000)                                      # 始めの500個は、500個で止めた場と同じ
    f = {k: v[:, :500] if v.ndim == 2 else np.minimum(v, 500) for k, v in g.items()}
    out = {"field_check": check_field(f)}
    a, b = far(f, 500), mean_away(f, 500); p = 100 * a.std(ddof=1) / a.mean(), 100 * b.std(ddof=1) / b.mean()
    nine = np.sort(np.hypot(f["x"], f["y"]), 1)[:, 449]        # 粒の9割が入る半径
    fours = [slice(i, i + 50) for i in range(0, 200, 50)]
    out["main"] = {"radius_mean": a.mean(), "away_mean": b.mean(), "mean_times": a.mean() / b.mean(), "radius_sd": a.std(ddof=1), "away_sd": b.std(ddof=1),
                   "radius_sd_pct": p[0], "away_sd_pct": p[1], **both(a, b), "correlation": np.corrcoef(a, b)[0, 1],
                   "radius_min_max": [a.min(), a.max()], "away_min_max": [b.min(), b.max()],
                   "nine_tenths": {"mean": nine.mean(), "sd": nine.std(ddof=1), "sd_pct": 100 * nine.std(ddof=1) / nine.mean(), **both(nine, b)}}
    fifty = [{"sheets": f"{s.start + 1}-{s.stop}", "times": sd(a[s], b[s]), "times_pct": cv(a[s], b[s])} for s in fours]
    out["fifty_sheets"] = fifty
    rows = [{"name": "main", **both(a, b)}]
    for n in (125, 250, 1000):
        rows.append({"name": f"grains{n}", **both(far(g, n), mean_away(g, n))})
    for name, k in (("stick10", {"stick": .1}), ("stick3", {"stick": .03}), ("slant", {"slant": True})):
        h = grow(SEED, **k); rows.append({"name": name, **both(far(h, 500), mean_away(h, 500))})
        print(name, round(time.time() - t0, 1), flush=True)
    out["variants"] = {r["name"]: r for r in rows}
    again = []
    for s in REMAKE:
        h = grow(s); u, v = far(h, 500), mean_away(h, 500); again.append({"seed": s, "times": sd(u, v), "times_pct": cv(u, v)})
    out["remake"] = {k: [min(r[k] for r in again), max(r[k] for r in again)] for k in ("times", "times_pct")}
    with open(RES / "a3451_main.json", "w", encoding="utf-8") as w:
        json.dump(r4(out), w, ensure_ascii=False, indent=1)
    write_csv(RES / "variants.csv", [{"name": r["name"], **{f"{k}{e}": r[k][i] for k in ("times", "times_pct") for i, e in enumerate(("", "_low", "_high"))}} for r in rows])
    write_csv(RES / "fifty_sheets.csv", fifty); write_csv(RES / "remake.csv", again)
    write_csv(DATA / "per_sheet.csv", [{"sheet": i + 1, "radius": x, "mean_away": y, "nine_tenths_radius": z} for i, (x, y, z) in enumerate(zip(a, b, nine))])
    two = [Patch(facecolor=BLUE, edgecolor=BLUE, label="いちばん遠い粒までの半径"), Patch(facecolor="white", edgecolor=BLUE, label="真ん中からの距離の平均")]

    # 図1：2つの振れ
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4))
    for ax, v, unit, key, name in ((axes[0], (a.std(ddof=1), b.std(ddof=1)), "マス", "times", "マスのまま"), (axes[1], p, "%", "times_pct", "平均に対する%")):
        ax.bar([0, 1], v, .55, color=[BLUE, "white"], edgecolor=BLUE, linewidth=1.4)
        for i, z in enumerate(v):
            ax.text(i, z + max(v) * .02, f"{show(z)}{unit}", ha="center", fontsize=10)
        ax.set_xticks([0, 1], ["いちばん遠い粒\nまでの半径", "真ん中からの\n距離の平均"]); ax.set_ylim(0, max(v) * 1.15)
        ax.set_ylabel(f"200枚の振れ（標準偏差、{unit}）"); ax.set_title(f"{name}：{show(out['main'][key][0])}倍", fontsize=12)
    fig.legend(handles=two, loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, .97))
    fig.suptitle("同じ200枚でも、測り方で振れの大きさが違う", y=1.01); fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "a3451_two_swings.png", SRC)

    # 図2：1枚ごとの2つの値
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, sharey=True); bins = np.arange(-9, 10.01, .5)
    for ax, v, c, name in ((axes[0], a, BLUE, "いちばん遠い粒までの半径"), (axes[1], b, "white", "真ん中からの距離の平均")):
        ax.hist(v - v.mean(), bins=bins, color=c, edgecolor="white" if c == BLUE else BLUE, label=name)
        ax.axvline(0, color=INK, ls=":", lw=1.2); ax.set_ylabel("枚数（200枚のうち）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    axes[1].set_xlabel("200枚の平均からのずれ（マス。点線は平均）"); axes[0].set_title("1枚ごとの、平均からのずれ"); fig.tight_layout()
    save(fig, "a3451_each_sheet.png", SRC)

    # 図3：倍率の動き
    v = out["variants"]; fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True, gridspec_kw={"width_ratios": [5, 4, 4]})
    sets = ((None, ["1〜50", "51〜100", "101〜150", "151〜200", "200枚\n全部"], "使った模様（枚目）", None),
            (["grains125", "grains250", "main", "grains1000"], ["125", "250", "500", "1,000"], "粒の数（個）", [BLUE] * 4),
            (["main", "stick10", "stick3", "slant"], ["100%\n上下左右", "10%\n上下左右", "3%\n上下左右", "100%\n斜めも"], "くっつく割合と隣", [BLUE, ORANGE, "white", GREEN]))
    for ax, (names, ticks, label, color) in zip(axes, sets):
        at = np.arange(len(ticks))
        for key, mark, dx in (("times", "o", -.12), ("times_pct", "s", .12)):
            if names is None:
                ax.plot(at[:4] + dx, [r[key] for r in fifty], mark, color=BLUE, mfc=BLUE if key == "times" else "white", ms=7); todo = [(4, "main", BLUE)]
            else:
                todo = [(i, n, c) for i, (n, c) in enumerate(zip(names, color))]
            for i, n, c in todo:
                z = v[n][key]; edge = ORANGE if c == "white" else c
                ax.errorbar(i + dx, z[0], yerr=[[z[0] - z[1]], [z[2] - z[0]]], fmt=mark, color=edge, mfc=edge if key == "times" else "white", ecolor=INK, elinewidth=1, capsize=3, ms=7)
        ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xticks(at, ticks); ax.set_xlabel(label); ax.set_ylim(0, 7); ax.set_xlim(-.5, len(ticks) - .5)
    axes[0].set_ylabel("半径の振れ÷距離の平均の振れ（倍）")
    fig.legend(handles=[Line2D([], [], color=INK, marker="o", ls="", label="マスのままの倍率（塗り）"), Line2D([], [], color=INK, marker="s", mfc="white", ls="", label="平均に対する%の倍率（白抜き）"),
                        Line2D([], [], color=INK, lw=1, label="95%の幅（50枚ずつの点には付けていない）"), Line2D([], [], color=INK, ls=":", label="1倍")],
               loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, .96))
    fig.suptitle("倍率は、枚数・粒の数・決まりで動く", y=1.0); fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, "a3451_by_setting.png", SRC2)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
