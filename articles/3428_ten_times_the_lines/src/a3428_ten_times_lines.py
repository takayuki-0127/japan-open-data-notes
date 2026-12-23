"""3428 音の線を400本から4,000本に10倍にすると、計算し直すたびの響きの長さの振れは何分の1に縮むのか？（響きの長さ）

共通の場（場の種3417）を使う。400本は種3417、4,000本は種1003417（同じ線が重ならないように分ける）。それぞれ400回計算し直す。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (trace, read_time, formula_add, mean_band, field_check, rounded, fast_lib, FIELD_EXPECTED, FIELD_SEED, ROOM, EVEN, FLOOR,
                    SMOOTH, DIFFUSE, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

SOURCE = "出典：作成者が置いた架空の部屋（乱数の種 3417・1003417）"
REMAKES = (341701, 341702, 341703, 341704, 341705)
RUNS, APART = 400, 10 ** 6                # 計算し直す回数、4,000本の種を分ける幅
CASES = {"floor_smooth": (FLOOR, SMOOTH), "floor_diffuse": (FLOOR, DIFFUSE), "even_smooth": (EVEN, SMOOTH), "even_diffuse": (EVEN, DIFFUSE)}
CUTS = ((5, 35), (0, 10), (5, 25), (20, 40))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def slow_check(**k):
    """numpy だけの版と C の版の答えの、いちばん大きい違い（400本・2回）"""
    a, b = (trace(seed=FIELD_SEED, lines=400, reps=2, slow=s, **k) for s in (False, True))
    return {"used_c": bool(fast_lib()), "largest_gap": float(np.abs(a - b).max())}


def sd(v):
    return float(v.std(ddof=1))


def shrink(a, b, reps=1000):
    """振れ（標準偏差）が何分の1か。a と b は別の線なので、別々に回を選び直す（種1）"""
    g = np.random.default_rng(1); r = [sd(a[g.integers(0, len(a), len(a))]) / sd(b[g.integers(0, len(b), len(b))]) for _ in range(reps)]
    return sd(a) / sd(b), float(np.quantile(r, .025)), float(np.quantile(r, .975))


def spread95(v):
    return float(np.quantile(v, .975) - np.quantile(v, .025))


def view(a, b):
    return {"sd_400": sd(a), "sd_4000": sd(b), "one_over": shrink(a, b), "mean_400": mean_band(a), "mean_4000": mean_band(b), "sd_4000_pct_of_mean": 100 * sd(b) / float(b.mean()), "range95_400": spread95(a), "range95_4000": spread95(b)}


def two(absorb, way, seed=FIELD_SEED):
    return [trace(ROOM, absorb, way, seed=seed + k, lines=n, reps=RUNS) for k, n in ((0, 400), (APART, 4000))]


def main():
    out = checked(); out["slow_check"] = slow_check(room=ROOM, absorb=FLOOR, scatter=SMOOTH); out["root10"] = math.sqrt(10); out["formula_add_floor_sec"] = formula_add(ROOM, FLOOR); out["rooms"] = {}
    for nm, (ab, way) in CASES.items():
        E = two(ab, way); T = [read_time(e) for e in E]; out["rooms"][nm] = view(*T)
        if nm == "floor_smooth":
            main_runs = T; out["by_cut"] = {"%d-%d" % c: view(*[read_time(e, *c) for e in E]) for c in CUTS}
        del E
    out["sd_4000_floor_smooth_over"] = {k: out["rooms"]["floor_smooth"]["sd_4000"] / v["sd_4000"] for k, v in out["rooms"].items()}
    out["sd_pct_floor_smooth_over"] = {k: out["rooms"]["floor_smooth"]["sd_4000_pct_of_mean"] / v["sd_4000_pct_of_mean"] for k, v in out["rooms"].items()}
    out["remake"] = [{"seed": s, **view(*[read_time(e) for e in two(FLOOR, SMOOTH, s)])} for s in REMAKES]
    more = {n: read_time(trace(ROOM, FLOOR, SMOOTH, seed=FIELD_SEED + k * APART, lines=n, reps=200)) for k, n in ((2, 1600), (3, 16000))}
    m = out["rooms"]["floor_smooth"]; lines = [{"lines": 400, "runs": RUNS, "sd": m["sd_400"], "mean": m["mean_400"][0]}, {"lines": 1600, "runs": 200, "sd": sd(more[1600]), "mean": float(more[1600].mean())},
                                               {"lines": 4000, "runs": RUNS, "sd": m["sd_4000"], "mean": m["mean_4000"][0]}, {"lines": 16000, "runs": 200, "sd": sd(more[16000]), "mean": float(more[16000].mean())}]
    out["by_lines"] = lines; dump(out, "a3428_main.json"); write(RES / "by_lines.csv", lines)
    write(RES / "by_room.csv", [{"room": k, "sd_400": v["sd_400"], "sd_4000": v["sd_4000"], "one_over": v["one_over"][0], "low": v["one_over"][1], "high": v["one_over"][2], "mean_4000": v["mean_4000"][0], "sd_4000_pct_of_mean": v["sd_4000_pct_of_mean"]} for k, v in out["rooms"].items()])
    write(DATA / "runs.csv", [{"run": i + 1, "lines_400": float(main_runs[0][i]), "lines_4000": float(main_runs[1][i])} for i in range(RUNS)])

    # 図
    fig, axs = plt.subplots(2, 1, figsize=(8.8, 5.6), sharex=True, sharey=True); w = np.arange(1.7, 3.71, .05); f = out["formula_add_floor_sec"]
    for ax, v, n, k, s in zip(axs, main_runs, ("400本", "4,000本"), ("mean_400", "mean_4000"), ("sd_400", "sd_4000")):
        ax.hist(v, w, color="white" if n == "400本" else BLUE, edgecolor=BLUE, lw=1, label=f"{n}：振れ{m[s]:.3f}秒"); ax.axvline(m[k][0], color=INK, ls=":", lw=1.3, label=f"400回の平均 {m[k][0]:.2f}秒"); ax.set_ylabel("回の数"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    out_of = [int(((v < w[0]) | (v > w[-1])).sum()) for v in main_runs]; axs[1].set_xlabel("響きの長さ（秒）"); axs[0].set_title(f"線を10倍にすると、振れは約{m['one_over'][0]:.0f}分の1に縮む")
    fig.tight_layout(); save(fig, "a3428_two_sizes.png", SOURCE + f"。8×6×3m、床だけ0.8・ほか0.05、なめらかな壁。図の外に出た回は、400本で{out_of[0]}回・4,000本で{out_of[1]}回")

    fig, ax = plt.subplots(figsize=(8.4, 4.4)); x = [r["lines"] for r in lines]; g = np.geomspace(330, 19500, 100); ax.plot(g, lines[0]["sd"] * np.sqrt(400 / g), color=INK, ls=":", lw=1.4, label="目安：400本の振れ÷√（本数の倍率）"); ax.plot(x, [r["sd"] for r in lines], "o", color=BLUE, ms=8, label="数えた振れ")
    for r in lines: ax.text(r["lines"] * 1.05, r["sd"] + .011, f"{r['sd']:.3f}秒", fontsize=9.5)
    ax.set_xscale("log"); ax.set_xticks(x, [f"{v:,}本" for v in x]); ax.minorticks_off(); ax.set(ylabel="計算し直すたびの振れ（標準偏差、秒）", ylim=(0, .34), xlim=(330, 24000), xlabel="1回に出す線の本数（目盛りは倍々）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("振れは、本数の平方根に近い割合で縮む"); save(fig, "a3428_by_lines.png", SOURCE + "。床だけ0.8・なめらかな壁。1,600本と16,000本は200回、ほかは400回")

    rows = [("床だけ0.8・なめらか", "floor_smooth", BLUE), ("床だけ0.8・いつも散る", "floor_diffuse", ORANGE), ("全部0.2・なめらか", "even_smooth", BLUE), ("全部0.2・いつも散る", "even_diffuse", ORANGE)]
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4), sharey=True); y = np.arange(4)[::-1]
    for c, lab in ((BLUE, "なめらかな壁"), (ORANGE, "いつも散る壁")): k = [i for i, r in enumerate(rows) if r[2] == c]; axs[0].barh(y[k], [out["rooms"][rows[i][1]]["sd_4000"] for i in k], .6, color=c, label=lab)
    for q, r in zip(y, rows):
        v = out["rooms"][r[1]]; axs[0].text(v["sd_4000"] + .002, q, f"{v['sd_4000']:.4f}秒", va="center", fontsize=9.5); axs[1].hlines(q, *v["one_over"][1:], color=INK, lw=1.4); axs[1].plot(v["one_over"][0], q, "o", color=r[2], ms=8); axs[1].text(v["one_over"][0], q + .17, f"{v['one_over'][0]:.2f}分の1", ha="center", fontsize=9.5, zorder=5, bbox=dict(fc="white", ec="none", pad=.8))
    axs[0].set_yticks(y, [r[0] for r in rows]); axs[0].set(xlabel="4,000本の振れ（秒）", xlim=(0, .118)); axs[0].legend(frameon=False, fontsize=9.5, loc="lower right"); axs[0].set_title("振れの大きさは部屋で大きく違う"); axs[1].axvline(math.sqrt(10), color=INK, ls=":", lw=1.3, label="目安（√10＝3.16）")
    axs[1].set(xlabel="400本から4,000本で、振れが何分の1か", xlim=(2.4, 4.2), ylim=(-.6, 3.6)); axs[1].legend(frameon=False, fontsize=9.5, loc="upper right"); axs[1].set_title("縮み方は、どの部屋も3〜3.5分の1ほど"); fig.tight_layout(); save(fig, "a3428_by_room.png", SOURCE + "。8×6×3m。それぞれ400回。横線は95%の幅")


if __name__ == "__main__":
    main()
