"""3326 かたよりをほぼ0にした並びでも、付ける角度が1枚ごとに標準偏差0.5度ぶれると、でたらめな並びのかたよりの何割まで戻ってしまうのか？（羽根の並べ順）

共通の場（場の種3321）の24枚をほぼ0の並びにし、付ける角度のぶれ（場面の種 [3326, 場の種]）を1枚ごとに足す。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (mean_band, ratio_band, field_check, rounded, FIELD_EXPECTED, FIELD_SEED, BLADES, MEAN, SD, MOST, RES, DATA, save, INK, GRAY, ORANGE, BLUE, BROWN,
                    make_blades, offset, seats, alike_groups, swap_down, seat_by, mixed_formula)

REMAKES = (332101, 332102, 332103, 332104, 332105)
SRC = "出典：作成者が置いた架空の羽根（乱数の種 3321・3326）"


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


def tilt(P, D):
    """付ける角度が D（度）ずつずれたときのかたより"""
    return np.abs((P * np.exp(1j * np.deg2rad(D)) * seats(P.shape[1])).sum(1))


def formula(deg, mean=MEAN, sd=SD):
    """式：重さの平均×角度のぶれ（ラジアン）÷羽根の散らばり＝でたらめな並びの何倍か（ぶれが小さいとき）"""
    return mean * math.radians(deg) / sd


def field(seed):
    A = make_blades(seed)[:, :BLADES]; who, left = swap_down(A, seed)
    return A, seat_by(A, who), who, left, np.random.default_rng([3326, seed]).normal(0, 1, A.shape)


def main():
    out = checked(); A, P, who, left, Z = field(FIELD_SEED); mixed = offset(A); t = tilt(P, .5 * Z)
    out["main"] = {"formula_ratio": formula(.5), "formula_size": mixed_formula(sd=MEAN * math.radians(.5)), "formula_even_deg": math.degrees(SD / MEAN), "before": mean_band(left), "after": mean_band(t), "mixed": mean_band(mixed),
                   "ratio": ratio_band(t, mixed), "after_points": points(t), "mixed_points": points(mixed), "after_larger_pct": mean_band(100. * (t > mixed))}
    out["remake"] = []
    for s in REMAKES:
        B, Q, _, l, Y = field(s); x = tilt(Q, .5 * Y); out["remake"].append({"seed": s, "before": mean_band(l), "after": mean_band(x), "ratio": ratio_band(x, offset(B))})
    by = []
    for d in (0., .1, .25, .5, .573, .75, 1.): x = tilt(P, d * Z); by.append({"deg": d, "formula": formula(d), "size": mean_band(x), "ratio": ratio_band(x, mixed)})
    out["by_deg"] = by

    # ぶれ方の種類
    U = np.random.default_rng([3326, FIELD_SEED, 1]).random(A.shape) - .5; same2 = np.concatenate([Z[:, :12], Z[:, :12]], 1); B = alike_groups(A, 2)
    kinds = {"1枚ごとに別々（標準偏差0.5度）": t, "1枚ごとに別々（±0.5度の間に均しく）": tilt(P, U), "向かい合わせの2枚が同じだけ（標準偏差0.5度）": tilt(P, .5 * same2), "24枚とも同じ0.5度": tilt(P, np.full(A.shape, .5))}
    out["kinds"] = {k: {"size": mean_band(v), "ratio": ratio_band(v, mixed)} for k, v in kinds.items()}; out["formula_flat_ratio"] = formula(1 / math.sqrt(12))
    at, a0 = tilt(A, .5 * Z), tilt(B, .5 * Z)
    out["other_orders"] = {"mixed_after": mean_band(at), "mixed_after_times": ratio_band(at, mixed), "formula_mixed_after": mixed_formula() * math.sqrt(1 + formula(.5) ** 2), "alike_before": mean_band(offset(B)), "alike_after": mean_band(a0),
                           "alike_after_times_near_zero_after": ratio_band(a0, t), "alike_same_two": mean_band(tilt(B, .5 * same2))}

    # 羽根の散らばり・重さの平均・枚数
    ch = []
    for sd in (.5, 2.): C = MEAN + (A - MEAN) * sd; ch.append({"changed": "羽根の散らばり", "value": sd, "formula": formula(.5, sd=sd), "ratio": ratio_band(tilt(seat_by(C, who), .5 * Z), offset(C))})
    ch.append({"changed": "重さの平均", "value": 50., "formula": formula(.5, mean=50.), "ratio": ratio_band(tilt(P - 50, .5 * Z), mixed)})
    for n in (6, 12, 48):
        C = make_blades()[:, :n]; w, z = swap_down(C); x = tilt(seat_by(C, w), .5 * np.random.default_rng([3326, FIELD_SEED, 2]).normal(0, 1, C.shape))
        ch.append({"changed": "枚数", "value": float(n), "formula": formula(.5), "ratio": ratio_band(x, offset(C)), "before": mean_band(z)})
    out["changed"] = ch
    json.dump(out, open(RES / "a3326_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "by_deg.csv", [{"deg": r["deg"], "formula_ratio": r["formula"], **{f"{k}{e}": r[k][i] for k in ("size", "ratio") for i, e in enumerate(("", "_low", "_high"))}} for r in by])
    edges = np.round(np.arange(0, 17.01, .5), 1); h = bins_of({"after": t, "mixed": mixed}, edges); write(DATA / "offset_bins.csv", h)

    # 図
    m = out["main"]; fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4)); ax = axs[0]
    v = (m["before"], m["after"], m["mixed"]); ax.bar(range(3), [z[0] for z in v], width=.6, color=[BROWN, BROWN, ORANGE]); band_lines(ax, range(3), v)
    for i, z in enumerate(v): ax.text(i, z[2] + .08, ("0.014", "3.779", "4.346")[i], ha="center")
    ax.set_xticks(range(3), ["ほぼ0にした並び\nぶれなし", "ほぼ0にした並び\n0.5度ぶれる", "でたらめな並び\nぶれなし"], fontsize=9.5); ax.set(ylabel="かたよりの平均", ylim=(0, 5)); ax.set_title("平均では、8.7割まで戻る")
    ax = axs[1]; c = edges[:-1] + .25
    ax.plot(c, [r["after"] for r in h], color=BROWN, lw=2, label="ほぼ0にした並び・0.5度ぶれる"); ax.plot(c, [r["mixed"] for r in h], color=ORANGE, lw=2, ls="--", label="でたらめな並び・ぶれなし")
    ax.set(xlabel="かたより", ylabel="組の数（20,000組のうち、0.5ごと）", xlim=(0, 13), ylim=(0, None)); ax.legend(frameon=False, fontsize=9); ax.set_title("1組ごとの値は大きく重なる")
    fig.tight_layout(w_pad=2.5); save(fig, "a3326_back_to.png", SRC + "。羽根24枚。0.5度は標準偏差。細い線は95%の幅")

    fig, ax = plt.subplots(figsize=(8, 4.6)); g = np.linspace(0, 1, 11); ax.plot(g, [formula(z) for z in g], color=GRAY, lw=2, label="式の値"); ax.plot([r["deg"] for r in by], [r["ratio"][0] for r in by], "o", color=BROWN, ms=7, label="数えた値")
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.text(.02, 1.03, "でたらめな並びと同じ", fontsize=9)
    ax.set(xlabel="付ける角度のぶれ（標準偏差、度）", ylabel="でたらめな並びの何倍か", xlim=(0, 1.04), ylim=(0, 1.9)); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("約0.57度を超えると、でたらめな並びより大きくなる")
    save(fig, "a3326_by_deg.png", SRC + "。羽根24枚、重さの平均100・散らばり1")

    fig, ax = plt.subplots(figsize=(8.6, 3.6)); ks = list(out["kinds"]); v = [out["kinds"][k]["size"] for k in ks]; y = np.arange(len(ks))
    ax.barh(y, [z[0] for z in v], color=BROWN, height=.55); ax.hlines(y, [z[1] for z in v], [z[2] for z in v], color=INK, lw=1.4)
    for i, z in enumerate(v): ax.text(z[2] + .06, i, f"{z[0]:.3f}", va="center")
    ax.axvline(m["mixed"][0], color=ORANGE, ls="--", lw=1.6); ax.text(m["mixed"][0] + .05, 3.4, "でたらめな並び\n（ぶれなし）", fontsize=8.5, va="bottom")
    ax.set_yticks(y, ks, fontsize=10); ax.invert_yaxis(); ax.set(xlabel="ほぼ0にした並びの、ぶれた後のかたよりの平均", xlim=(0, 5.4)); ax.set_title("そろってずれるなら、ほとんど戻らない")
    save(fig, "a3326_kinds.png", SRC + "。羽根24枚。細い線は95%の幅", y=-.05)


if __name__ == "__main__":
    main()
