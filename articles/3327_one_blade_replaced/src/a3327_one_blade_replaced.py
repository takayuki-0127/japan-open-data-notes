"""3327 かたよりをほぼ0にした並びで1枚だけを新しい羽根に取りかえると、かたよりはいくつになり、2枚を1回入れかえるだけで何分の1まで戻せるのか？（羽根の並べ順）

共通の場（場の種3321）の24枚をほぼ0の並びにし、新しい羽根と取りかえる場所（場面の種 [3327, 場の種]）を決める。1回の入れかえは276通りを全部試す。
"""
import csv, itertools, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (mean_band, ratio_band, field_check, rounded, FIELD_EXPECTED, FIELD_SEED, BLADES, MEAN, SD, MOST, RES, DATA, save, INK, GRAY, ORANGE, BLUE, BROWN,
                    make_blades, offset, seats, swap_down, seat_by)

REMAKES = (332101, 332102, 332103, 332104, 332105)
SRC = "出典：作成者が置いた架空の羽根（乱数の種 3321・3327）"


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def points(v):
    return {k: float(q) for k, q in zip(("p10", "p50", "p90"), np.quantile(v, (.1, .5, .9)))}


def bins_of(cols, edges):
    """図のもと：かたよりの区切りごとの組の数"""
    c = {k: np.histogram(v, edges)[0] for k, v in cols.items()}
    return [{"from": float(edges[i]), "to": float(edges[i + 1]), **{k: int(c[k][i]) for k in c}} for i in range(len(edges) - 1)]


def band_lines(ax, x, v):
    ax.vlines(x, [z[1] for z in v], [z[2] for z in v], color=INK, lw=1.4)


def best_one_swap(P, only=None):
    """2枚を1回だけ入れかえる全部の組み合わせのうち、いちばん小さいかたより。only＝その場所を必ず含む。
    戻り値：入れかえる前、後、選んだ2か所（入れかえないときは −1）"""
    n = P.shape[1]; e = seats(n); R = P @ e; best = np.abs(R); start = best.copy(); two = np.full((len(P), 2), -1)
    for i, j in itertools.combinations(range(n), 2):
        q = np.abs(R + (P[:, j] - P[:, i]) * (e[i] - e[j]))
        if only is not None:
            q = np.where((only == i) | (only == j), q, np.inf)
        ok = q < best; best[ok] = q[ok]; two[ok] = (i, j)
    return start, best, two


def field(seed):
    """ほぼ0にした並びで、でたらめな1か所を新しい羽根に取りかえる"""
    A = make_blades(seed)[:, :BLADES]; who, left = swap_down(A, seed); P = seat_by(A, who).copy()
    g = np.random.default_rng([3327, seed]); new = g.normal(MEAN, SD, len(P)); k = g.integers(0, BLADES, len(P)); q = np.arange(len(P)); old = P[q, k]; P[q, k] = new
    return P, k, old, new, left, g


def main():
    out = checked(); P, k, old, new, left, g = field(FIELD_SEED); q = np.arange(len(P)); s, b, two = best_one_swap(P)
    _, c, _ = best_one_swap(P, k); i = g.integers(0, BLADES, len(P)); j = (i + g.integers(1, BLADES, len(P))) % BLADES; e = seats()
    rnd = np.abs(P @ e + (P[q, j] - P[q, i]) * (e[i] - e[j])); moved = two[:, 0] >= 0; has = (two == k[:, None]).any(1)
    out["main"] = {"formula_replaced": 2 * SD / math.sqrt(math.pi), "before": mean_band(left), "replaced": mean_band(s), "one_swap": mean_band(b), "one_part": ratio_band(s, b),
                   "replaced_points": points(s), "one_swap_points": points(b), "not_smaller_pct": mean_band(100. * ~moved), "best_has_new_pct": mean_band(100. * has[moved]),
                   "new_only": mean_band(c), "new_only_one_part": ratio_band(s, c), "random_swap": mean_band(rnd), "random_swap_times": ratio_band(rnd, s), "random_swap_smaller_pct": mean_band(100. * (rnd < s)),
                   "gap_minus_offset_max": float(np.abs(np.abs(new - old) - s).max()), "gap_mean": mean_band(np.abs(new - old))}
    out["remake"] = []
    for seed in REMAKES:
        Q, _, _, _, l, _ = field(seed); x, y, _ = best_one_swap(Q); out["remake"].append({"seed": seed, "before": mean_band(l), "replaced": mean_band(x), "one_swap": mean_band(y), "one_part": ratio_band(x, y)})
    out["by_gap"] = []
    for lo, hi in ((0, .5), (.5, 1), (1, 2), (2, 9)):
        t = (s >= lo) & (s < hi); out["by_gap"].append({"from": lo, "to": hi, "sets_pct": float(100 * t.mean()), "replaced": mean_band(s[t]), "one_swap": mean_band(b[t]), "one_part": ratio_band(s[t], b[t])})
    out["fixed_gap"] = []
    for d in (.5, 1., 2., 3., 4., 5.):
        Q = P.copy(); Q[q, k] = old + d; x, y, _ = best_one_swap(Q); out["fixed_gap"].append({"heavier_by": d, "replaced": mean_band(x), "one_swap": mean_band(y), "one_part": ratio_band(x, y)})
    out["by_count"] = []
    for n in (6, 12, 24, 48):
        if n == 24: x, y, z = s, b, left
        else:
            B = make_blades()[:, :n]; w, z = swap_down(B); Q = seat_by(B, w).copy(); Q[:, 0] = new; x, y, _ = best_one_swap(Q)
        out["by_count"].append({"blades": n, "ways": n * (n - 1) // 2, "before": mean_band(z), "replaced": mean_band(x), "one_swap": mean_band(y), "one_part": ratio_band(x, y)})
    json.dump(out, open(RES / "a3327_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "by_gap_count.csv", [{"changed": nm, "value": str(r[key]), **{f"{u}{t}": r[u][a] for u in ("replaced", "one_swap", "one_part") for a, t in enumerate(("", "_low", "_high"))}}
                                     for nm, rows, key in (("古い羽根より重い分", out["fixed_gap"], "heavier_by"), ("枚数", out["by_count"], "blades")) for r in rows])
    edges = np.round(np.arange(0, 7.01, .1), 1); h = bins_of({"replaced": s, "one_swap": b, "new_only": c}, edges); write(DATA / "offset_bins.csv", h)

    # 図
    m = out["main"]; fig, ax = plt.subplots(figsize=(9, 4.6))
    v = (m["before"], m["replaced"], m["one_swap"], m["new_only"], m["random_swap"])
    ax.bar(range(2), [z[0] for z in v[:2]], width=.6, color=BROWN, label="入れかえる前"); ax.bar(range(2, 5), [z[0] for z in v[2:]], width=.6, color="white", edgecolor=BROWN, hatch="//", label="2枚を1回入れかえた後"); band_lines(ax, range(5), v)
    for a, z in enumerate(v): ax.text(a, z[2] + .04, f"{z[0]:.3f}", ha="center")
    ax.set_xticks(range(5), ["ほぼ0にした\n並び", "1枚を\n取りかえた後", "276通りから\nいちばん良い2枚", "新しい羽根を\n必ず動かす", "でたらめな\n2枚"], fontsize=9.5)
    ax.set(ylabel="かたよりの平均", ylim=(0, 2.3)); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("選んだ1回なら大きく戻り、でたらめな1回では増える")
    save(fig, "a3327_one_swap.png", SRC + "。羽根24枚、20,000組の平均。細い線は95%の幅")

    fig, axs = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True); w = np.diff(edges)
    axs[0].bar(edges[:-1], [r["replaced"] for r in h], width=w, align="edge", color=BROWN); axs[1].bar(edges[:-1], [r["one_swap"] for r in h], width=w, align="edge", color="white", edgecolor=BROWN, hatch="//")
    for ax, t, u in zip(axs, ("1枚を取りかえた後", "いちばん良い2枚を1回入れかえた後"), (m["replaced_points"], m["one_swap_points"])):
        ax.axvline(u["p90"], color=INK, ls=":", lw=1.2); ax.text(u["p90"] + .03, ax.get_ylim()[1] * .9, "90%点", fontsize=9, va="top"); ax.text(.99, .9, t, transform=ax.transAxes, ha="right", va="top"); ax.set(ylabel="組の数", xlim=(0, 4))
    axs[1].set_xlabel("かたより（0.1ごと。4より大きい組は図の外）"); axs[0].set_title("1組ごとに見ても、入れかえた後は0の近くに集まる"); fig.tight_layout()
    save(fig, "a3327_each_set.png", SRC + "。羽根24枚、20,000組")

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, rows, key, xl, t in ((axs[0], out["by_count"], "blades", "羽根の枚数", "枚数が少ないと、あまり戻らない"), (axs[1], out["fixed_gap"], "heavier_by", "新しい羽根が古い羽根より重い分", "重さの差が大きすぎても、戻りは小さくなる")):
        v = [r["one_part"] for r in rows]; x = np.arange(len(v)); ax.bar(x, [z[0] for z in v], width=.6, color="white", edgecolor=BROWN, hatch="//"); band_lines(ax, x, v)
        for a, z in enumerate(v): ax.text(a, z[2] + .2, f"{z[0]:.1f}", ha="center", fontsize=10)
        ax.set_xticks(x, [f"{r[key]:g}" + ("枚" if key == "blades" else "") for r in rows]); ax.set(xlabel=xl, ylim=(0, 17.5)); ax.set_title(t, fontsize=12); ax.tick_params(labelleft=True)
    axs[0].set_ylabel("1回の入れかえで何分の1になるか（分母）"); fig.tight_layout(w_pad=2)
    save(fig, "a3327_by_count_gap.png", SRC + "。右は24枚。細い線は95%の幅")


if __name__ == "__main__":
    main()
