"""3139 太りを1画素と見込んで点を小さく作っておいたのに、本当の太りが0.5〜1.5画素でばらつくと、濃さ40%の狙いは何%から何%まで外れるか（網点の重なり）

半径4.2819−1画素で作り、版ごとに1つの太り（0.5〜1.5画素のどこも同じ割合）を足す。端の値は式で出し、画素で数えて確かめる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_phase, make_gain, plate, plate_uneven, painted, density_of, radius_for, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, GAP, CELLS, DATA, RES, BLUE, GREEN, ORANGE, GRAY, INK)

NO = 3139
REMAKE = (312901, 312902, 312903, 312904, 312905)      # 場を作り直すときの種
AIMS = (10, 20, 40, 60, 70)                            # 狙いの濃さ（%）
GUESS = 1.0                                            # 見込んだ太り（画素）
PLATES = 100                                           # 画素で数える版の数
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [float(min(rows)), float(max(rows))]


def show(v, nd=2, plus=False):
    """図の数字（四捨五入。マイナスは全角の記号）"""
    x = round_half_up(v, nd)
    return ("+" if plus and x > 0 else "−" if x < 0 else "") + f"{abs(x):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3129）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def d(r):
    return float(density_of(r))


def within(v, c, w):
    """狙い c の±w ポイントに収まる版の割合（%）"""
    return float(100 * (np.abs(np.asarray(v) - c) <= w).mean())


def plan(gain, c=40):
    """狙い c% の版を太り1画素と見込んで作り、版ごとの太り gain を足した濃さ（式）"""
    r = radius_for(c) - GUESS; v = density_of(r + gain)
    return {"aim": c, "made_radius": float(r), "made_density": d(r), "formula_low": d(r + .5), "formula_high": d(r + 1.5), "off_low": d(r + .5) - c, "off_high": d(r + 1.5) - c,
            "formula_q10": d(r + .6), "formula_q90": d(r + 1.4), "mean": band(v), "q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9)), "sd": float(v.std(ddof=1)),
            "min": float(v.min()), "max": float(v.max()), "within2": within(v, c, 2), "within5": within(v, c, 5)}, v


def share_by_formula(w, c=40):
    """±w ポイントに収まる太りの範囲が、0.5〜1.5画素のうちに占める割合（%。式）"""
    lo, hi = [np.clip(radius_for(x) - (radius_for(c) - GUESS), .5, 1.5) for x in (c - w, c + w)]
    return float(100 * (hi - lo))


def main():
    P, G = make_phase(), make_gain(); out = {"field_check": check_field()}
    by, vals = {}, {}
    for c in AIMS: by[c], vals[c] = plan(G[:, 0], c)
    out["main"] = by[40]; out["by_aim"] = {str(c): v for c, v in by.items()}; r = radius_for() - GUESS
    # 式：太りが0.5〜1.5で均しく散るときの平均（半径の2乗の平均）と、±2・±5ポイントに収まる割合
    out["formula"] = {"mean": float(100 * np.pi * (radius_for() ** 2 + 1 / 12) / GAP ** 2), "within2": share_by_formula(2), "within5": share_by_formula(5)}
    out["no_guess"] = {"g05": d(radius_for() + .5), "g10": d(radius_for() + 1), "g15": d(radius_for() + 1.5)}
    v = np.array([painted(plate(0, P[k, 0], r + G[k, 0])) for k in range(PLATES)]); f = density_of(r + G[:PLATES, 0])
    out["counted"] = {"plates": PLATES, "max_gap_from_formula": float(np.abs(v - f).max()), "min": float(v.min()), "max": float(v.max()),
                      "low_end": band([painted(plate(0, p[0], r + .5)) for p in P]), "high_end": band([painted(plate(0, p[0], r + 1.5)) for p in P])}
    # 太りが点ごとに違う版（場面の種）
    g = np.random.default_rng([NO, 0]); x = np.array([painted(plate_uneven(g.random((CELLS, CELLS)) + .5, 1 / r, 0, P[k, 0], r)) for k in range(PLATES)])
    out["per_dot"] = {"plates": PLATES, "mean": band(x), "min": float(x.min()), "max": float(x.max()), "sd": float(x.std(ddof=1)), "within2": within(x, 40, 2)}
    # 2枚（15度）を重ねる：太りが別々か、2枚とも同じか
    A = [plate(0, P[k, 0], r + G[k, 0]) for k in range(PLATES)]
    two = {"separate": (1, [painted(A[k] | plate(15, P[k, 1], r + G[k, 1])) for k in range(PLATES)]), "same": (0, [painted(A[k] | plate(15, P[k, 1], r + G[k, 0])) for k in range(PLATES)])}
    out["two_plates"] = {"aim": 64.0}
    for nm, (i, u) in two.items():
        w = 100 - (100 - density_of(r + G[:, 0])) * (100 - density_of(r + G[:, i])) / 100
        out["two_plates"][nm] = {"formula_mean": band(w), "formula_sd": float(w.std(ddof=1)), "formula_q10": float(q_inv(w, .1)), "formula_q90": float(q_inv(w, .9)),
                                 "counted_mean": band(u), "counted_sd": float(np.std(u, ddof=1)), "max_gap_from_formula": float(np.abs(np.array(u) - w[:PLATES]).max())}
    re = [plan(make_gain(k)[:, 0])[0] for k in REMAKE]; keys = ("q10", "q90", "sd", "within2", "within5")
    out["remake"] = {"seeds": list(REMAKE), "mean": [z["mean"][0] for z in re], **{k: [z[k] for z in re] for k in keys}}
    out["remake_span"] = {k: span(z) for k, z in out["remake"].items() if k != "seeds"}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_aim.csv", [{k: (z[k][0] if k == "mean" else z[k]) for k in ("aim", "made_radius", "made_density", "formula_low", "formula_high", "mean", "q10", "q90", "sd", "within2", "within5")} for z in by.values()])
    write_csv(DATA / "counted_100_plates.csv", [{"plate": k + 1, "gain_px": float(G[k, 0]), "formula": float(f[k]), "counted": float(v[k]), "per_dot": float(x[k])} for k in range(PLATES)])
    bins = np.arange(31, 51, 1.); h1, h2 = [100 * np.histogram(z, bins)[0] / len(z) for z in (vals[40], x)]
    write_csv(DATA / "hist.csv", [{"from": float(b), "to": float(b + 1), "per_plate_pct": float(p), "per_dot_pct": float(q)} for b, p, q in zip(bins, h1, h2)])

    m = by[40]
    # 図1：太りと濃さ
    fig, ax = plt.subplots(figsize=(8, 4.8)); t = np.linspace(.5, 1.5, 200)
    ax.plot(t, density_of(r + t), color=GRAY, lw=2, label="式の値"); ax.plot(G[:PLATES, 0], v, "o", mfc="white", mec=BLUE, ms=5, label="画素で数えた100版")
    ax.axhline(40, color=INK, ls=":", lw=1.2, label="狙い40%")
    ax.annotate(f"太り0.5画素：{show(m['formula_low'])}%\n（{show(m['off_low'], 2, True)}ポイント）", (.5, m["formula_low"]), xytext=(.56, 28.2), fontsize=10, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.annotate(f"太り1.5画素：{show(m['formula_high'])}%\n（{show(m['off_high'], 2, True)}ポイント）", (1.5, m["formula_high"]), xytext=(1.38, 53), fontsize=10, ha="right", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xlabel("本当の太り（画素。見込みは1画素）"); ax.set_ylabel("太ったあとの濃さ（%）"); ax.set_ylim(25, 56); ax.set_title("同じ0.5画素の見込み違いでも、濃い側の外れの方が少し大きい"); ax.legend(fontsize=9.5, frameon=False, loc="center left", bbox_to_anchor=(0, .72))
    save(fig, f"a{NO}_gain_and_density.png", SRC + "太り1画素と見込んで半径3.28画素で作った版。縦の軸は25%から")

    # 図2：版ごとの太りと点ごとの太り
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True)
    for ax, h, col, nm in ((axes[0], h1, BLUE, "太りが版ごとに1つ（1,000版、式）"), (axes[1], h2, GREEN, "太りが点ごとに違う（100版、画素で数えた）")):
        ax.bar(bins[:-1] + .5, h, width=.92, color=col, label=nm); ax.axvline(40, color=INK, ls=":", lw=1.4, label="狙い40%"); ax.set_ylabel("版の割合（%）", fontsize=10); ax.set_ylim(0, max(h) * 1.35); ax.legend(fontsize=9.5, frameon=False, loc="upper right")
    axes[1].set_xticks(range(30, 52, 2)); axes[1].set_ylim(0, 100); axes[1].set_xlabel("太ったあとの版の濃さ（%）"); fig.suptitle("太りが版ごとに違えば広く外れ、点ごとに違えば版の中でならされる", fontsize=12.5); fig.tight_layout()
    save(fig, f"a{NO}_per_plate_per_dot.png", SRC + "太りはどちらも0.5〜1.5画素。2つの段で縦の軸の目盛りが違う", y=-.005)

    # 図3：狙いの濃さごと
    fig, ax = plt.subplots(figsize=(8, 4.6)); x_ = np.arange(len(AIMS))
    ax.bar(x_, [by[c]["q90"] - by[c]["q10"] for c in AIMS], bottom=[by[c]["q10"] - c for c in AIMS], width=.5, color=BLUE, label="1,000版の10%点〜90%点")
    for s, k in ((-1, "off_low"), (1, "off_high")): ax.plot(x_, [by[c][k] for c in AIMS], "_", color=GRAY, ms=26, mew=3, label="太り0.5・1.5画素の端（式）" if s < 0 else None)
    for i, c in enumerate(AIMS):
        ax.text(i, by[c]["off_high"] + .5, show(by[c]["off_high"], 2, True), ha="center", fontsize=9.5); ax.text(i, by[c]["off_low"] - .5, show(by[c]["off_low"], 2, True), ha="center", va="top", fontsize=9.5)
    ax.axhline(0, color=INK, ls=":", lw=1.2, label="狙いどおり"); ax.set_xticks(x_); ax.set_xticklabels([f"{c}%" for c in AIMS]); ax.set_xlabel("狙いの濃さ"); ax.set_ylabel("狙いからの外れ（ポイント）"); ax.set_ylim(-16, 20)
    ax.set_title("外れの幅は、狙いの濃さで変わる"); ax.legend(fontsize=9, frameon=False, loc="upper left", ncol=3, columnspacing=1)
    save(fig, f"a{NO}_by_aim.png", SRC + "太りは版ごとに1つ。数字は端の値")


if __name__ == "__main__":
    main()
