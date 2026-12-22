"""3058 同じ数の穴を、四角い並び・1列ごとに半分ずらした並び・でたらめで掘ると、径24mの場所を何%見落とすか（試し掘りの間隔）

穴はどれも324個。見落とす割合は3つとも式で決まる。場所を置いて数えた値と並べ、径と物の出る割合を変えると差がどう動くかを見る。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hit_count, hit_count_free, found_by_count, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, LAND, RUNS, DATA, RES, BLUE, GREEN, ORANGE, GRAY, INK)

NO = 3058
SRC = "出典：作成者が置いた架空のデータ（記事3058）。"
REMAKE = tuple(NO * 100 + k for k in range(1, 6))       # 場を作り直すときの種
STEP, HOLES = 20.0, 324
NAMES = {"square": "四角い並び", "offset": "1列ごとに半分ずらす", "random": "でたらめ"}
COLOR = {"square": BLUE, "offset": GREEN, "random": ORANGE}


def pct(f):
    """1回ごとの割合（%）"""
    return 100.0 * f.mean(-1)


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3057）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def spread(v, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    return {"low": min(v), "high": max(v), "main": now, "main_inside": bool(min(v) <= now <= max(v))}


def bands(ax, xs, bs, **kw):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2, **kw)


def free_holes(seed):
    """回ごとに324個を土地に均しく"""
    return np.random.default_rng([seed, 4]).random((RUNS, HOLES, 2)) * LAND


def cell_holes(seed):
    """20m四方の1ますに1つずつ、ますの中ではでたらめに"""
    c = np.stack(np.meshgrid(np.arange(18), np.arange(18)), -1).reshape(-1, 2)
    return (c + np.random.default_rng([seed, 5]).random((RUNS, HOLES, 2))) * STEP


def counts(xy, d, H):
    return {"square": hit_count(xy, d, STEP), "offset": hit_count(xy, d, STEP, stagger=True), "random": hit_count_free(xy, d, H)}


def cell_share(d, stagger=False, step=STEP, row=STEP, ps=(1.0, .5), cells=1000):
    """1ますを細かく区切り、場所の真ん中がそこに来たときに見落とす割合 (1−p)^当たる数 を平均する（%）。物の出る割合 ps ごと"""
    g = (np.arange(cells) + .5) / cells; c = np.zeros(33)
    for part in np.array_split(g, 10):
        x, y = np.meshgrid(g * step, part * row * (2 if stagger else 1)); c += np.bincount(hit_count(np.stack([x, y], -1), d, step, row=row, stagger=stagger).ravel(), minlength=33)
    return [float(100 * (c * (1 - p) ** np.arange(33.)).sum() / cells ** 2) for p in ps]


def formula(d):
    """見落とす割合の式（%）。四角・ずらしは1ますを細かく区切って平均、でたらめは1個で見つからない割合の324乗。必ず出るときと50%のとき"""
    a, b = cell_share(d), cell_share(d, stagger=True)
    return [{"square": a[i], "offset": b[i], "random": float(100 * (1 - p * np.pi * d * d / 4 / LAND ** 2) ** HOLES)} for i, p in enumerate((1.0, .5))]


def slow_hits(xy, d, holes):
    """別の作り：土地の穴を全部並べ、1か所ずつ距離を測って数える"""
    out = np.zeros(xy.shape[:-1], int)
    for r in range(xy.shape[0]):
        for k in range(xy.shape[1]):
            for a, b in holes[r]:
                dx, dy = abs(xy[r, k, 0] - a), abs(xy[r, k, 1] - b); dx, dy = min(dx, LAND - dx), min(dy, LAND - dy)
                out[r, k] += dx * dx + dy * dy < d * d / 4
    return out


def main():
    out = {"field_check": check_field()}; F = make_field(); xy, u = F["xy"], F["u"]; H, J = free_holes(NO), cell_holes(NO)
    row_t, step_t = STEP * (np.sqrt(3) / 2) ** .5, STEP * (2 / np.sqrt(3)) ** .5                 # 正三角の並び（同じ数の穴）
    rows, runs = [], {}
    for d in (10., 16., 20., 22., 24., 26., 28., 30., 40.):
        n = counts(xy, d, H); fm, f5 = formula(d); m = {k: pct(v == 0) for k, v in n.items()}
        r = {"diam": d, **{a: b for k in NAMES for a, b in {**flat(k, mean_band(m[k])), k + "_formula": fm[k]}.items()}, **flat("square_minus_offset", mean_band(m["square"] - m["offset"])),
             **flat("cell", mean_band(pct(hit_count_free(xy, d, J) == 0))), "triangle_formula": cell_share(d, True, step_t, row_t, (1.0,))[0]}
        rows.append(r)
        # 物の出る割合50%
        q = {k: pct(~found_by_count(v, u)) for k, v in n.items()}
        r5 = {"diam": d, **{a: b for k in NAMES for a, b in {**flat(k, mean_band(q[k])), k + "_formula": f5[k]}.items()}, **flat("square_minus_offset", mean_band(q["square"] - q["offset"])), "square_minus_offset_formula": f5["square"] - f5["offset"]}
        out.setdefault("half_by_diameter", []).append(r5)
        if d == 24:
            runs = {k: v / 5 for k, v in m.items()}; h = d / 2; r2 = h * h; e = STEP / 2
            out["main"] = {**{k: mean_band(m[k]) for k in NAMES}, "formula": fm, "square_formula_closed": float(100 * (1 - (np.pi * r2 - 4 * (r2 * np.arccos(e / h) - e * np.sqrt(r2 - e * e))) / STEP ** 2)),
                           "square_minus_offset": mean_band(m["square"] - m["offset"]), "random_minus_square": mean_band(m["random"] - m["square"]), "cell": r["cell"], "cell_band": [r["cell"], r["cell_lo"], r["cell_hi"]], "triangle_formula": r["triangle_formula"]}
            out["half"] = {**{k: mean_band(q[k]) for k in NAMES}, "square_minus_offset": mean_band(q["square"] - q["offset"]), "random_minus_square": mean_band(q["random"] - q["square"])}
            out["one_run_missed_sites"] = {k: {"mean": float(v.mean()), "q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9)), "runs_with_none_missed_pct": float(100 * (v == 0).mean())} for k, v in runs.items()}
            out["hole_counts_pct"] = {k: [float(100 * (np.minimum(v, 3) == j).mean()) for j in range(4)] for k, v in n.items()}      # 0・1・2・3つ以上
    out["by_diameter"] = rows
    out["remake"] = []
    for sd in REMAKE:
        z = make_field(sd); n = counts(z["xy"], 24., free_holes(sd)); m = {k: pct(v == 0) for k, v in n.items()}; q = {k: pct(~found_by_count(n[k], z["u"])) for k in ("square", "offset")}
        w = {e: {k: pct(~found_by_count(v, z["u"])) for k, v in (("square", hit_count(z["xy"], e, STEP)), ("offset", hit_count(z["xy"], e, STEP, stagger=True)))} for e in (28., 30.)}      # 向きが逆になる径
        out["remake"].append({"seed": sd, **{a: b for k in NAMES for a, b in flat(k, mean_band(m[k])).items()}, **flat("square_minus_offset", mean_band(m["square"] - m["offset"])), **flat("half_square_minus_offset", mean_band(q["square"] - q["offset"])),
                              **{a: b for e in w for a, b in flat(f"half{int(e)}_square_minus_offset", mean_band(w[e]["square"] - w[e]["offset"])).items()}})
    M = out["main"]; out["remake_range"] = {k: spread([r[k] for r in out["remake"]], M[k][0]) for k in (*NAMES, "square_minus_offset")}
    out["remake_range"]["half_square_minus_offset"] = spread([r["half_square_minus_offset"] for r in out["remake"]], out["half"]["square_minus_offset"][0])
    for e in (28, 30): out["remake_range"][f"half{e}_square_minus_offset"] = spread([r[f"half{e}_square_minus_offset"] for r in out["remake"]], [r["square_minus_offset"] for r in out["half_by_diameter"] if r["diam"] == e][0])
    g = np.arange(18); lay = {"square": [((i + .5) * STEP, (j + .5) * STEP) for j in g for i in g], "offset": [((i + .5 + .5 * (j % 2)) * STEP % LAND, (j + .5) * STEP) for j in g for i in g]}
    s = xy[:5]; n = counts(xy, 24., H); out["other_way"] = {"sites": 300, "different": sum(int((slow_hits(s, 24., h) != n[k][:5]).sum()) for k, h in (("square", [lay["square"]] * 5), ("offset", [lay["offset"]] * 5), ("random", H[:5])))}
    (RES / "a3058_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_diameter.csv", rows); write_csv(RES / "by_diameter_half.csv", out["half_by_diameter"]); write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, **{"missed_" + k: int(round(runs[k][i])) for k in NAMES}} for i in range(RUNS)])

    # ---- 図1：径24m ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True); fig.subplots_adjust(wspace=.08); short = ["四角い\n並び", "1列ごとに\n半分ずらす", "でたらめ"]
    for ax, S, fm, t in ((axs[0], M, M["formula"], "当たれば必ず物が出る"), (axs[1], out["half"], {k: r[k + "_formula"] for r in out["half_by_diameter"] if r["diam"] == 24 for k in NAMES}, "当たった穴の50%で物が出る")):
        for i, k in enumerate(NAMES):
            ax.bar(i, S[k][0], width=.56, color=COLOR[k], label=NAMES[k]); bands(ax, [i], [S[k]]); ax.plot(i + .38, fm[k], "D", color=GRAY, ms=6, label="式の値" if i == 2 else None); ax.text(i, S[k][0] + 1.4, num(S[k][0], 2) + "%", ha="center", fontsize=10.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(short, fontsize=10); ax.set_title(t, fontsize=12); ax.set_ylim(0, 66)
    axs[0].set_ylabel("見落とす割合（%）"); axs[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.suptitle("径24mでは、並べ方の差は物の出方でも変わる", fontsize=13, y=1.0)
    save(fig, "a3058_main.png", SRC + "穴はどれも324個。細い縦線は95%の幅")

    # ---- 図2：径を変える ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7)); fig.subplots_adjust(wspace=.24); ax = axs[0]; x = [r["diam"] for r in rows if r["diam"] <= 30]
    for k, mk, ls in (("random", "^", "-"), ("square", "o", "-"), ("offset", "s", "--")):
        ax.plot(x, [r[k] for r in rows if r["diam"] <= 30], color=COLOR[k], marker=mk, ls=ls, lw=2, ms=6, label=NAMES[k])
    ax.axvline(20, color=INK, ls=":", lw=1.1); ax.text(19.6, 91, "20m以下：四角と\nずらしは同じ", ha="right", va="top", fontsize=9.5)
    r = rows[4]; ax.annotate(f"径24m\n四角 {num(r['square'], 2)}%\nずらし {num(r['offset'], 2)}%", (24, r["square"]), (24.4, 60), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_ylim(0, 96); ax.set_xticks(x); ax.set_xlabel("場所の径（m）"); ax.set_ylabel("見落とす割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("当たれば必ず物が出るときの見落とし", fontsize=12)
    ax = axs[1]
    for q, nm, ls, mk, mf in ((rows, "必ず出る", "-", "o", GREEN), (out["half_by_diameter"], "50%で出る", "--", "s", "white")):
        ax.plot([r["diam"] for r in q], [-r["square_minus_offset"] for r in q], color=GREEN, ls=ls, marker=mk, mfc=mf, ms=7, lw=2, label="半分ずらす・" + nm); bands(ax, [r["diam"] for r in q], [[0, -r["square_minus_offset_lo"], -r["square_minus_offset_hi"]] for r in q], zorder=4)
    ax.axhline(0, color=BLUE, lw=2, zorder=1, label="四角い並び（基準）"); ax.set_xticks((10, 16, 20, 24, 28, 30, 40)); ax.set_ylim(-6.2, 2.4); ax.set_xlabel("場所の径（m）"); ax.set_ylabel("四角い並びとの差（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.text(31.2, 1.75, "0より上：ずらすと\n見落としが増える", fontsize=9.5, va="center"); ax.set_title("ずらしたときの見落としの増減", fontsize=12); fig.suptitle("ずらす効き目が見える径は狭く、物が出にくいと逆になる所もある", fontsize=13, y=1.01)
    save(fig, "a3058_by_diameter.png", SRC + "穴はどれも324個。左の95%の幅は印より小さい。右の細い縦線は95%の幅")

    # ---- 図3：見落とす所の図 ----
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 4.1)); t = (np.arange(600) + .5) / 600 * 120
    P = {"square": np.array(lay["square"]), "offset": np.array(lay["offset"]), "random": H[0]}
    for ax, k in zip(axs, NAMES):
        px, py = np.meshgrid(t, t); q = np.stack([px, py], -1); near = np.full(px.shape, np.inf)
        for a, b in P[k]:
            dx, dy = np.abs(px - a), np.abs(py - b); near = np.minimum(near, np.minimum(dx, LAND - dx) ** 2 + np.minimum(dy, LAND - dy) ** 2)
        ax.contourf(px, py, (near >= 144).astype(float), levels=[.5, 1.5], colors=[COLOR[k]], alpha=.75); ax.plot(P[k][:, 0], P[k][:, 1], "o", color=INK, ms=2.8)
        ax.set_xlim(0, 120); ax.set_ylim(0, 120); ax.set_aspect("equal"); ax.set_xticks(range(0, 121, 40)); ax.set_yticks(range(0, 121, 40)); ax.set_xlabel("横（m）"); ax.set_title(NAMES[k], fontsize=12)
    axs[0].set_ylabel("縦（m）"); fig.suptitle("色の所に真ん中が来た径24mの場所は、見落とす", fontsize=13, y=.96)
    save(fig, "a3058_map.png", SRC + "360m四方の土地の角の120m四方。黒い点が穴。でたらめは1回目の並び", y=-.01)
    print("all_equal", out["field_check"]["all_equal"], out["other_way"])


if __name__ == "__main__":
    main()
