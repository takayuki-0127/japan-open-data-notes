"""3131 角度をそろえた濃さ40%の2枚の版が0〜1間隔のあいだでずれると、2枚で塗られる面積は何%から何%まで振れるのか（網点の重なり）

2枚目の版だけを縦横144通りにずらし、塗られる面積を20組で数える。円どうしの重なりの式と照らし、掛け算の見込みに当たるずれの割合も出す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from common import (radius_for, overlap_at, plate, shifts, make_phase, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    _grid, FIELD_EXPECTED, SIZE, GAP, SHIFT_RUNS, STEPS, RES, DATA, ORANGE, GRAY, INK)

FINE = 240                                             # 式で細かく見るときの、1間隔の分け方
REMAKE = (312901, 312902, 312903, 312904, 312905)      # 場を作り直すときの種
SRC = "出典：作成者が置いた架空の場（乱数の種 3129）。"


def f4(x, nd=4):
    """図や表の数字（四捨五入。後ろの0は書かない）"""
    return f"{round_half_up(x, nd):g}" if abs(x) < 1000 else str(round_half_up(x, nd))


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def tidy(o):
    """json に書く前に、小数を四捨五入で6桁にそろえる"""
    if isinstance(o, dict): return {k: tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tidy(v) for v in o]
    return round_half_up(float(o), 6) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o


def write_csv(path, rows):
    """行の並びを csv に書く。［平均, 下, 上］は3列に広げる"""
    flat = []
    for r in rows:
        q = {}
        for k, v in tidy(r).items():
            q.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]} if isinstance(v, list) else {k: "" if v is None else v})
        flat.append(q)
    ks = list(flat[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for q in flat: h.write(",".join(str(q[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def write_json(name, out):
    fc = out["field_check"]; o = tidy({k: v for k, v in out.items() if k != "field_check"})
    with open(RES / name, "w", encoding="utf-8") as h: json.dump({"field_check": fc, **o}, h, ensure_ascii=False, indent=1)


def shifted(a, turn, base, r, gap=GAP, size=SIZE):
    """a（塗られた画素か）に、base からずれの144通りだけ動かした版を重ねたときの塗られる面積［144］。a が塗っていない画素だけを調べる（plate と同じ判定）"""
    u0, v0 = (z[~a] for z in _grid(turn, (0, 0), gap, size)); done = np.count_nonzero(a); lim = np.float32((r / gap) ** 2); out = np.empty(STEPS ** 2)
    for i, s in enumerate(shifts()):
        u, v = u0 - np.float32(base[0] + s[0]), v0 - np.float32(base[1] + s[1]); u -= np.rint(u); v -= np.rint(v); u *= u; v *= v; u += v
        out[i] = 100.0 * (done + np.count_nonzero(u <= lim)) / a.size
    return out


def swing_of(P, turn, r=None, size=SIZE, runs=SHIFT_RUNS, gap=GAP):
    """2枚目の版だけを144通りずらしたときの塗られる面積［組×144］。角度の差が0度のときは、ぴったり重なった所から始める"""
    r = radius_for() if r is None else r
    return np.array([shifted(plate(0, P[k, 0], r, gap, size), turn, P[k, 0] if turn == 0 else P[k, 1], r, gap, size) for k in range(runs)])


def formula(s, c=40):
    """式：濃さ c% の2枚が s（間隔を1とした縦横のずれ）だけずれたときの塗られる面積（%）"""
    return 2 * c - overlap_at(s, radius_for(c))


def ends(U):
    """組ごとの最小・最大・振れ・144通りの平均"""
    return {"low": band(U.min(1)), "high": band(U.max(1)), "swing": band(np.ptp(U, 1)), "mean": band(U.mean(1))}


def main():
    P = make_phase(); out = {"field_check": check_field()}; S = shifts(); U = swing_of(P, 0); F = formula(S); g = np.arange(FINE) / FINE; fine = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    dens, Q = [], {}
    for c in (20, 40, 60, 70):
        q = formula(fine, c); Q[c] = q; m = 100 - (100 - c) ** 2 / 100; V = U if c == 40 else swing_of(P, 0, radius_for(c), runs=5)
        dens.append({"density": c, "sets": len(V), "low_formula": float(formula((0, 0), c)), "high_formula": float(formula((.5, .5), c)), **{k + "_counted": v for k, v in ends(V).items()}, "product": m, "mean_formula": float(q.mean()),
                     "within2_pct": float(100 * (abs(q - m) <= 2).mean()), "within5_pct": float(100 * (abs(q - m) <= 5).mean()), "above_product_pct": float(100 * (q > m).mean()), "p10": float(q_inv(q, .1)), "p50": float(q_inv(q, .5)), "p90": float(q_inv(q, .9))})
    steps = [{"shift_px": k, "side_formula": float(formula((k / 12, 0))), "side_counted": band(U[:, 12 * k]), "diagonal_formula": float(formula((k / 12, k / 12))), "diagonal_counted": band(U[:, 13 * k])} for k in range(12)]
    out.update(main={**ends(U), "low_formula": float(F.min()), "high_formula": float(F.max()), "swing_formula": float(np.ptp(F)), "mean_formula_144": float(F.mean()), "side_half_formula": float(formula((.5, 0))), "side_half_counted": band(U[:, 72]), "both_half_counted": band(U[:, 78]), "dot_diameter": 2 * radius_for(40), "diagonal_half_distance": GAP / 2 ** .5},
               max_gap_counted_vs_formula=float(np.abs(U.mean(0) - F).max()), max_gap_one_set_vs_formula=float(np.abs(U - F).max()), by_density=dens, by_step=steps, remake=[{"seed": s, **ends(swing_of(make_phase(s), 0))} for s in REMAKE])
    write_json("a3131_main.json", out); write_csv(RES / "by_step.csv", steps); write_csv(RES / "by_density.csv", dens); write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "shift_144.csv", [{"shift_side": float(s[0]), "shift_up": float(s[1]), "formula": float(f), "counted": band(U[:, i])} for i, (s, f) in enumerate(zip(S, F))])

    # ---- 図1：横だけと斜め ----
    fig, ax = plt.subplots(figsize=(9, 4.9)); t = np.linspace(0, 1, 241); x = np.arange(12)
    for d, key, ls, mk, s in (((1, 1), "diagonal", "-", "o", "縦と横に同じだけ"), ((1, 0), "side", "--", "s", "横だけ")):
        ax.plot(12 * t, formula(np.outer(t, d)), color=GRAY, ls=ls, lw=2, label=f"{s}（式）"); ax.plot(x, [r[key + "_counted"][0] for r in steps], mk, color=ORANGE, ms=6.5, label=f"{s}（画素で数えた値）")
    ax.axhline(64, color=GRAY, ls=":", lw=1.8, label="掛け算の見込み 64%")
    ax.text(6, 82, f4(steps[6]["diagonal_formula"], 2) + "%", ha="center", fontsize=10); ax.text(6, 59.5, f4(steps[6]["side_formula"]) + "%", ha="center", fontsize=10); ax.text(.35, 38.2, "40%", fontsize=10, va="center")
    ax.set_xlim(-.2, 12.2); ax.set_ylim(0, 90); ax.set_xticks(range(0, 13, 2)); ax.set_xlabel("ずれ（画素。12画素で1間隔）"); ax.set_ylabel("2枚で塗られる面積（%）"); ax.set_title("同じ半分のずれでも、横だけか斜めかで塗られる面積が違う"); ax.legend(frameon=False, fontsize=9.5, loc="lower center", ncol=2)
    save(fig, "a3131_side_and_diagonal.png", SRC + "濃さ40%の2枚、角度の差0度。印は20組の平均")

    # ---- 図2：ずれの144通り ----
    fig, ax = plt.subplots(figsize=(7.4, 6)); M = U.mean(0).reshape(STEPS, STEPS).T
    im = ax.imshow(M, origin="lower", cmap=LinearSegmentedColormap.from_list("o", ["white", ORANGE]), vmin=35, vmax=85)
    for i in range(STEPS):
        for j in range(STEPS): ax.text(j, i, str(int(round_half_up(M[i, j], 0))), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(12)); ax.set_yticks(range(12)); ax.set_xlabel("横のずれ（画素）"); ax.set_ylabel("縦のずれ（画素）"); ax.set_title("ずれの144通りの塗られる面積（%）"); fig.colorbar(im, ax=ax, shrink=.85, label="塗られる面積（%）")
    save(fig, "a3131_shift_map.png", SRC + "20組の平均。数字は1%に四捨五入")

    # ---- 図3：細かいずれでの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); b = np.arange(40, 81, 2); h = np.histogram(Q[40], b)[0] * 100 / FINE ** 2; ax.bar(b[:-1] + 1, h, 1.8, color=ORANGE, label="ずれの割合（式で57,600通り）"); ax.axvline(64, color=GRAY, ls=":", lw=2.2, label="平均＝掛け算の見込み 64%")
    ax.set_xticks(range(40, 81, 4)); ax.set_xlabel("2枚で塗られる面積（%、2ポイントごと）"); ax.set_ylabel("ずれの割合（%）"); ax.set_ylim(0, h.max() * 1.25); ax.set_title(f"64%から±2ポイントに入るずれは{f4(dens[1]['within2_pct'], 2)}%"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3131_distribution.png", SRC + "濃さ40%の2枚、角度の差0度。ずれは縦240×横240")

    # ---- 図4：塗った画素の見本 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.2)); w = slice(264, 336); a = plate(0, P[0, 0])
    for ax, d, s in zip(axes, ((0, 0), (.5, 0), (.5, .5)), ("ぴったり重なる", "横だけ半分ずれる", "縦横とも半分ずれる")):
        b = plate(0, P[0, 0] + np.array(d)); ax.imshow((a.astype(int) + b)[w, w], cmap=ListedColormap(["white", ORANGE, INK]), vmin=0, vmax=2, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{s}：{f4(formula(d))}%", fontsize=11.5)
        for z in ax.spines.values(): z.set_visible(True); z.set_color(GRAY)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=INK)], labels=["どちらか1枚で塗られた所", "重なった所"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .01), fontsize=10)
    fig.subplots_adjust(left=.01, right=.99, top=.9, wspace=.06, bottom=.12); save(fig, "a3131_sample.png", SRC + "画像の真ん中の72画素四方。1組目の版。%は式の値")


if __name__ == "__main__":
    main()
