"""2950 解ける割合が急に下がるのは印の密度が何%から何%の間で、盤を30×16に広げるとその所はどう動くのか？（マスを開けるパズル）

共通の場（場の種2949）の9×9と30×16の盤10,000枚ずつで、印の密度を5〜30%まで2.5ポイントごとに変える。
急に下がる所は、5ポイント幅でいちばん大きく下がる区間と、90%・50%・10%を切る密度（印の数÷マスの数）の2つで見る。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (SMALL, LARGE, N_BOARDS, make_field, n_marks, place, solve, field_check, FIELD_EXPECTED, se_pct,
                    se_mean, round_half_up, save, COL, INK, RES, DATA)

NO = 2950
SRC = "出典：作成者が置いた架空の盤（記事2950、乱数の種 2949）"
DENS = [x / 1000 for x in range(50, 301, 25)]
LEVELS = (90, 50, 10)
NAME = {SMALL: "9×9", LARGE: "30×16"}
Z95 = 1.96


def rate(x):
    """割合（%）と標準誤差・95%の幅"""
    x = np.asarray(x, dtype=bool)
    p = 100 * float(x.mean()); s = se_pct(p, len(x))
    return {"n": len(x), "count": int(x.sum()), "pct": p, "se": s, "lo": p - Z95 * s, "hi": p + Z95 * s}


def gap(a, b):
    """同じ盤どうしの差（a−b、ポイント）と標準誤差・95%の幅"""
    d = 100 * (np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    m, s = float(d.mean()), se_mean(d)
    return {"diff": m, "se": s, "lo": m - Z95 * s, "hi": m + Z95 * s}


def tidy(o):
    """小数6桁にそろえて書き出す"""
    if isinstance(o, dict):
        return {k: tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tidy(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return round_half_up(o, 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")


def keep(fig, name, source, y=-0.06):
    """軸の題と重ならない高さに出典の行を置いて保存する"""
    save(fig, name, source, y)


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)


def check_field():
    got = field_check()
    ok = got == FIELD_EXPECTED
    print("共通の場の確かめ", ok, flush=True)
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}


def solved_table(field, around=True):
    """盤×密度の表（True＝手がかりだけで最後まで解けた）"""
    return np.stack([solve(place(field, d, around=around), field, guess=None)["solved"] for d in DENS], axis=1)


def true_density(size):
    return [100 * n_marks(d, size) / (size[0] * size[1]) for d in DENS]


def crossing(pct, dens, level):
    """割合が level% を初めて下回る密度（隣の点を直線でつなぐ）。なければ None"""
    for i in range(1, len(pct)):
        if pct[i] < level <= pct[i - 1]:
            return float(dens[i - 1] + (dens[i] - dens[i - 1]) * (pct[i - 1] - level) / (pct[i - 1] - pct[i]))
    return None


def steepest(pct, step=2):
    """step 点先（2＝5ポイント幅、1＝2.5ポイント幅）までの下がりがいちばん大きい区間の始まり"""
    return int(np.argmax([pct[i] - pct[i + step] for i in range(len(pct) - step)]))


def span(i, step=2):
    return f"{100 * DENS[i]:g}→{100 * DENS[i + step]:g}%"


def summary(table, size):
    pct = [100 * float(x) for x in table.mean(0)]
    dens = true_density(size)
    i = steepest(pct); j = steepest(pct, 1)
    return pct, {"steepest_5pt": span(i), "steepest_5pt_drop": pct[i] - pct[i + 2], "steepest_2_5pt": span(j, 1),
                 **{f"cross_{lv}": crossing(pct, dens, lv) for lv in LEVELS}}


def redraw(table, size, rng, times=1000):
    """盤を選び直して数え直し、境の密度の2.5〜97.5%点と、いちばん下がる5ポイント幅の区間の回数を出す"""
    n = len(table); y = table.astype(np.int64); dens = true_density(size)
    cr, st = [], {}
    for _ in range(times):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        p = 100 * (w @ y) / n
        c = [crossing(p, dens, lv) for lv in LEVELS]
        cr.append(c + [c[2] - c[0]])
        k = span(steepest(p)); st[k] = st.get(k, 0) + 1
    cr = np.array(cr)
    return cr, dict(sorted(st.items()))


def main():
    out = {"field_check": check_field()}
    rng = np.random.default_rng(NO)
    rows, drops, tables, boot = [], [], {}, {}
    out["main"], out["first_only"] = {}, {}
    for size in (SMALL, LARGE):
        fd = make_field(size); dens = true_density(size); nm = NAME[size]
        for rule, ar in (("周りも", True), ("1マスだけ", False)):
            t = solved_table(fd, ar); tables[nm, rule] = t
            pct, s = summary(t, size)
            for k, d in enumerate(DENS):
                rows.append({"board": nm, "rule": rule, "density_pct": 100 * d, "marks": n_marks(d, size), "true_density_pct": dens[k], **rate(t[:, k])})
            for step in (1, 2):
                for k in range(len(DENS) - step):
                    drops.append({"board": nm, "rule": rule, "width_pt": 2.5 * step, "from_pct": 100 * DENS[k], "to_pct": 100 * DENS[k + step],
                                  "true_width_pt": dens[k + step] - dens[k], **gap(t[:, k], t[:, k + step])})
            if ar:
                boot[nm], s["steepest_5pt_in_1000_redraws"] = redraw(t, size, rng)
                for i, lv in enumerate(LEVELS):
                    s[f"cross_{lv}_range"] = [float(q) for q in np.percentile(boot[nm][:, i], [2.5, 97.5])]
                s["width_90_to_10"] = s["cross_10"] - s["cross_90"]
                s["width_90_to_10_range"] = [float(q) for q in np.percentile(boot[nm][:, 3], [2.5, 97.5])]
                k = DENS.index(0.15)                     # いちばん下がる区間と、次に下がる区間の差
                s["15to20_minus_17.5to22.5"] = gap(t[:, k].astype(float) - t[:, k + 2], t[:, k + 1].astype(float) - t[:, k + 3])
                s["15to20_minus_12.5to17.5"] = gap(t[:, k].astype(float) - t[:, k + 2], t[:, k - 1].astype(float) - t[:, k + 1])
                s["17.5to20_minus_15to17.5"] = gap(t[:, k + 1].astype(float) - t[:, k + 2], t[:, k].astype(float) - t[:, k + 1])
                s["per_true_point_15to20"] = s["steepest_5pt_drop"] / (dens[k + 2] - dens[k])
            out["main" if ar else "first_only"][nm] = s
            print(nm, rule, s, flush=True)
    d = boot["30×16"] - boot["9×9"]
    out["moved_30x16_minus_9x9"] = {}
    for i, key in enumerate(["cross_90", "cross_50", "cross_10", "width_90_to_10"]):
        out["moved_30x16_minus_9x9"][key] = {"diff": out["main"]["30×16"][key] - out["main"]["9×9"][key],
                                              "range": [float(q) for q in np.percentile(d[:, i], [2.5, 97.5])]}

    remade = []
    for size, n, times in ((SMALL, N_BOARDS, 5), (LARGE, 3000, 3)):
        for k in range(1, times + 1):
            pct, s = summary(solved_table(make_field(size, n, NO * 100 + k)), size)
            remade.append({"board": NAME[size], "boards": n, "seed": NO * 100 + k, **s})
            print(remade[-1], flush=True)
    out["remade"] = remade

    write_json("a2950_main.json", out)
    write_csv(RES / "by_density.csv", rows)
    write_csv(RES / "drops.csv", drops)
    write_csv(RES / "remade_fields.csv", remade)
    cross = [{"board": nm, "level_pct": lv, "density_pct": out["main"][nm][f"cross_{lv}"], "lo": out["main"][nm][f"cross_{lv}_range"][0],
              "hi": out["main"][nm][f"cross_{lv}_range"][1]} for nm in ("9×9", "30×16") for lv in LEVELS]
    write_csv(DATA / "crossing.csv", cross)

    cols = {"9×9": COL["small"], "30×16": COL["large"]}
    pick = lambda nm, rule: [r for r in rows if r["board"] == nm and r["rule"] == rule]

    # ---- 図1：密度と解ける割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for lv in LEVELS:
        ax.axhline(lv, color=INK, lw=0.8, ls=":", zorder=0, label="90%・50%・10%の線" if lv == 90 else None)
    for nm, mk in (("9×9", "o"), ("30×16", "s")):
        q = pick(nm, "周りも")
        ax.errorbar([r["true_density_pct"] for r in q], [r["pct"] for r in q], yerr=[Z95 * r["se"] for r in q], color=cols[nm], marker=mk,
                    ms=5, lw=2, ecolor=INK, elinewidth=1, capsize=2, label=f"{nm}の盤（黒い棒は95%の幅）")
    c1, c2 = out["main"]["9×9"]["cross_50"], out["main"]["30×16"]["cross_50"]
    ax.annotate(f"9×9 は {c1:.2f}%\nで50%を切る", (c1, 50), (21, 62), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.annotate(f"30×16 は {c2:.2f}%\nで50%を切る", (c2, 50), (7.2, 32), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.set_xlim(4, 31); ax.set_ylim(-2, 122); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("印の密度（印の数÷マスの数、%）"); ax.set_ylabel("手がかりだけで最後まで解けた盤（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("広い盤のほうが、低い密度で50%を切る")
    keep(fig, "a2950_curve_two_sizes.png", SRC + "。10,000枚ずつ、最初の1マスとその周りは印でない")

    # ---- 図2：5ポイント幅の下がり ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for k, nm in enumerate(("9×9", "30×16")):
        q = [r for r in drops if r["board"] == nm and r["rule"] == "周りも" and r["width_pt"] == 5.0]
        x = np.arange(len(q)) + (k - 0.5) * 0.4
        ax.bar(x, [r["diff"] for r in q], width=0.38, color=cols[nm], label=f"{nm}の盤")
        ax.errorbar(x, [r["diff"] for r in q], yerr=[Z95 * r["se"] for r in q], fmt="none", ecolor=INK, elinewidth=1, capsize=2, label="95%の幅" if k else None)
        i = int(np.argmax([r["diff"] for r in q]))
        ax.text(x[i] + (-0.12 if k == 0 else 0.05), q[i]["diff"] + 1.4, f"{q[i]['diff']:.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(len(q))); ax.set_xticklabels([f"{r['from_pct']:g}\n→{r['to_pct']:g}" for r in q])
    ax.set_xlabel("密度の区間（置いた密度、%。5ポイント幅を2.5ポイントずつずらす）"); ax.set_ylabel("解ける割合の下がり（ポイント）")
    ax.set_ylim(0, 52); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("いちばん下がる区間はどちらも15→20%で、広い盤のほうが深く下がる")
    keep(fig, "a2950_drop_5pt.png", SRC + "。同じ盤番号の盤どうしの差")

    # ---- 図3：90・50・10%を切る密度 ----
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for k, nm in enumerate(("9×9", "30×16")):
        y0 = 1 - k; q = [r for r in cross if r["board"] == nm]
        ax.plot([q[0]["density_pct"], q[2]["density_pct"]], [y0, y0], color=cols[nm], lw=2, zorder=1)
        ax.errorbar([r["density_pct"] for r in q], [y0] * 3, xerr=[[r["density_pct"] - r["lo"] for r in q], [r["hi"] - r["density_pct"] for r in q]],
                    fmt="o" if k == 0 else "s", ms=7, color=cols[nm], ecolor=INK, elinewidth=1.2, capsize=5, label=f"{nm}の盤（黒い棒は95%の幅）", zorder=3)
        for r in q:
            ax.text(r["density_pct"], y0 + 0.17, f"{r['level_pct']}%を切る\n{r['density_pct']:.2f}%", ha="center", va="bottom", fontsize=9.5)
        re = [r for r in remade if r["board"] == nm]
        for i, lv in enumerate(LEVELS):
            ax.plot([r[f"cross_{lv}"] for r in re], [y0 - 0.17] * len(re), "|", color=INK, ms=9, mew=1, label="作り直した場の値" if (k, i) == (1, 0) else None)
    ax.set_ylim(-0.95, 1.75); ax.set_xlim(8, 26); ax.set_yticks([1, 0]); ax.set_yticklabels(["9×9", "30×16"])
    ax.set_xlabel("印の密度（印の数÷マスの数、%）"); ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=3, columnspacing=1.2)
    ax.set_title("盤を広げると、切る密度は3つとも低い側へ動き、幅も狭まる")
    keep(fig, "a2950_crossing.png", SRC + "。隣の密度の点を直線でつないで読んだ値")

    # ---- 図4：最初の1マスだけが印でない決まり ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, nm in zip(axes, ("9×9", "30×16")):
        for rule, col, mk, lab in (("周りも", cols[nm], "o", "最初の1マスとその周りが印でない"), ("1マスだけ", COL["first_only"], "s", "最初の1マスだけが印でない")):
            q = pick(nm, rule)
            ax.errorbar([r["true_density_pct"] for r in q], [r["pct"] for r in q], yerr=[Z95 * r["se"] for r in q], color=col, marker=mk, ms=5, lw=2,
                        ecolor=INK, elinewidth=1, capsize=2, label=lab)
        ax.set_title(f"{nm}の盤", fontsize=12); ax.set_xlabel("印の密度（印の数÷マスの数、%）"); ax.set_ylim(-2, 112); ax.set_yticks(range(0, 101, 20))
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("手がかりだけで最後まで解けた盤（%）")
    fig.suptitle("最初の決まりを変えると、急に下がる所そのものが見えにくくなる", y=1.0, fontsize=13)
    keep(fig, "a2950_first_rule.png", SRC + "。10,000枚ずつ、黒い棒は95%の幅")


if __name__ == "__main__":
    main()
