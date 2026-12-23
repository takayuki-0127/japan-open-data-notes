"""3325 羽根の重さの測りのぶれが0.2あると、測った重さの上でかたよりをほぼ0にした並びに、本当はどれだけのかたよりが残っているのか？（羽根の並べ順）

共通の場（場の種3321）の24枚に、測りのぶれ（場面の種 [3325, 場の種]）を足す。入れかえは測った重さで決め、かたよりは本当の重さで数える。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (mean_band, ratio_band, field_check, rounded, FIELD_EXPECTED, FIELD_SEED, BLADES, MEAN, SD, MOST, RES, DATA, save, INK, GRAY, ORANGE, BLUE, BROWN,
                    make_blades, offset, seats, alike_groups, swap_down, seat_by, mixed_formula)

REMAKES = (332101, 332102, 332103, 332104, 332105)
SRC = "出典：作成者が置いた架空の羽根（乱数の種 3321・3325）"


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


def true_left(A, M, seed):
    """測った重さ M の上で入れかえて並べたときの、測った重さの上のかたよりと、本当の重さ A のかたより"""
    who, seen = swap_down(M, seed)
    return seen, offset(seat_by(A, who))


def formula(blur, sd=SD):
    """式：でたらめの平均×（測りのぶれ÷測った重さの散らばり）"""
    return mixed_formula(sd=sd) * blur / math.sqrt(sd ** 2 + blur ** 2)


def field(seed):
    A = make_blades(seed)[:, :BLADES]
    return A, np.random.default_rng([3325, seed]).normal(0, 1, A.shape)


def main():
    out = checked(); A, Z = field(FIELD_SEED); mixed = offset(A); seen, true = true_left(A, A + .2 * Z, FIELD_SEED)
    order = np.argsort(seen, kind="stable"); k = len(seen) // 10
    out["main"] = {"formula_true": formula(.2), "formula_times_mixed": .2 / math.sqrt(1.04), "seen": mean_band(seen), "true": mean_band(true), "mixed": mean_band(mixed),
                   "true_times_mixed": ratio_band(true, mixed), "true_points": points(true), "seen_points": points(seen), "seen_max": float(seen.max()),
                   "true_over_1_pct": mean_band(100. * (true > 1)), "true_over_mixed_pct": mean_band(100. * (true > mixed)),
                   "correlation_seen_true": float(np.corrcoef(seen, true)[0, 1]), "true_in_smallest_seen_tenth": mean_band(true[order[:k]]), "true_in_largest_seen_tenth": mean_band(true[order[-k:]])}
    out["remake"] = []
    for s in REMAKES:
        B, Y = field(s); a, b = true_left(B, B + .2 * Y, s)
        out["remake"].append({"seed": s, "seen": mean_band(a), "true": mean_band(b), "true_times_mixed": ratio_band(b, offset(B))})

    # ぶれの大きさと、付け方
    plain = swap_down(A)[1]; by = []
    for b in (0., .1, .2, .5, 1.):
        t = true if b == .2 else plain if b == 0 else true_left(A, A + b * Z, FIELD_SEED)[1]
        p = offset(alike_groups(A, 2, by=A + b * Z)); r = ratio_band(p, t)
        by.append({"blur": b, "formula": formula(b), "true": mean_band(t), "alike": mean_band(p), "alike_times_true": r})
    out["by_blur"] = by

    # ぶれ方の種類
    Z2 = np.random.default_rng([3325, FIELD_SEED, 1]).normal(0, 1, A.shape); U = (np.random.default_rng([3325, FIELD_SEED, 2]).random(A.shape) - .5) * math.sqrt(12) * .2
    kinds = {"1枚ごとに違うぶれ（主な場）": true}
    for name, M in (("1枚ごとに違うぶれ（均しい形）", A + U), ("2回測って平均する", A + .1 * (Z + Z2)), ("どれも0.2重く読む", A + .2), ("100からの差を2割大きく読む", MEAN + (A - MEAN) * 1.2)):
        kinds[name] = true_left(A, M, FIELD_SEED)[1]
    kinds["ぶれなし"] = plain
    out["kinds"] = {k: mean_band(v) for k, v in kinds.items()}; out["formula_twice"] = formula(.2 / math.sqrt(2))
    out["by_blade_sd"] = []
    for sd in (.5, 2.):
        B = MEAN + (A - MEAN) * sd; out["by_blade_sd"].append({"blade_sd": sd, "formula": formula(.2, sd), "true": mean_band(true_left(B, B + .2 * Z, FIELD_SEED)[1])})
    json.dump(out, open(RES / "a3325_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "by_blur.csv", [{"blur": r["blur"], "formula": r["formula"], **{f"{k}{e}": r[k][i] for k in ("true", "alike") for i, e in enumerate(("", "_low", "_high"))}} for r in by])
    edges = np.round(np.arange(0, 13.01, .1), 1); h = bins_of({"seen": seen, "true": true, "mixed": mixed}, edges); write(DATA / "offset_bins.csv", h)

    # 図
    m = out["main"]; fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4)); ax = axs[0]
    v = (m["seen"], m["true"], m["mixed"]); ax.bar(range(3), [z[0] for z in v], width=.6, color=["white", BROWN, ORANGE], edgecolor=[BROWN, BROWN, ORANGE], lw=1.5); band_lines(ax, range(3), v)
    for i, (z, t) in enumerate(zip(v, ("0.015", "0.853", "4.346"))): ax.text(i, z[2] + .1, t, ha="center")
    ax.set_xticks(range(3), ["ほぼ0にした並び\n測った重さの上", "ほぼ0にした並び\n本当の重さ", "でたらめな並び\n本当の重さ"], fontsize=9.5); ax.set(ylabel="かたよりの平均", ylim=(0, 5)); ax.set_title("測った上では0に見えても残る")
    ax = axs[1]; w = np.diff(edges); ax.bar(edges[:-1], [r["true"] for r in h], width=w, align="edge", color=BROWN)
    for q, t in ((m["true_points"]["p10"], "10%点\n0.31"), (m["true_points"]["p90"], "90%点\n1.46")):
        ax.axvline(q, color=INK, ls=":", lw=1.2); ax.text(q + .04, 2120, t, fontsize=9, va="top")
    ax.set(xlabel="本当のかたより", ylabel="組の数（20,000組のうち、0.1ごと）", xlim=(0, 3), ylim=(0, 2150)); ax.set_title("ほぼ0にした並びの、1組ごとの本当の値")
    fig.tight_layout(w_pad=2.5); save(fig, "a3325_seen_and_true.png", SRC + "。羽根24枚、測りのぶれ0.2。細い線は95%の幅")

    fig, ax = plt.subplots(figsize=(8, 4.6)); x = [r["blur"] for r in by]; g = np.linspace(0, 1, 101)
    ax.axhline(m["mixed"][0], color=ORANGE, ls="--", lw=1.6, label="でたらめな並び（測らない）"); ax.plot(g, [formula(z) for z in g], color=GRAY, lw=2, label="式の値（ほぼ0にした並び）")
    ax.plot(x, [r["true"][0] for r in by], "o", color=BROWN, ms=7, label="測った上でほぼ0にした並び"); ax.plot(x, [r["alike"][0] for r in by], "-s", color=BLUE, ms=6, label="測った重さで似た2枚を向かい合わせ")
    ax.set(xlabel="測りのぶれ（標準偏差。羽根の散らばりは1）", ylabel="本当のかたよりの平均", ylim=(0, 5.6), xlim=(-.02, 1.04)); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    ax.set_title("ぶれが大きいと、2つの付け方の差がほとんどなくなる"); save(fig, "a3325_by_blur.png", SRC + "。羽根24枚、20,000組の平均")

    fig, ax = plt.subplots(figsize=(8.4, 4)); ks = list(out["kinds"]); v = [out["kinds"][k] for k in ks]; y = np.arange(len(ks))
    ax.barh(y, [z[0] for z in v], color=BROWN, height=.58); ax.hlines(y, [z[1] for z in v], [z[2] for z in v], color=INK, lw=1.4)
    for i, z in enumerate(v): ax.text(z[2] + .015, i, f"{z[0]:.3f}", va="center")
    ax.set_yticks(y, ks); ax.invert_yaxis(); ax.set(xlabel="本当のかたよりの平均", xlim=(0, 1)); ax.set_title("どの羽根も同じように読み違えるなら、残りは増えない")
    save(fig, "a3325_kinds.png", SRC + "。羽根24枚。測った重さの上でほぼ0にした並び", y=-.04)


if __name__ == "__main__":
    main()
