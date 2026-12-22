"""2949 9×9の盤で印の密度を10%から20%に上げると、手がかりだけで最後まで解ける盤の割合はどれだけ下がるのか？（マスを開けるパズル）

共通の場（場の種2949）の9×9の盤10,000枚。同じ盤番号の盤どうしで、印を8個置いたときと16個置いたときを比べる。
運に頼らず、確実に決まるマスがなくなったら止まる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (SMALL, N_BOARDS, make_field, n_marks, place, solve, field_check, FIELD_EXPECTED, se_pct, se_mean,
                    round_half_up, save, COL, INK, RES, DATA)

NO = 2949
SRC = "出典：作成者が置いた架空の盤（記事2949、乱数の種 2949）"
DENS = (0.10, 0.15, 0.20)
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


def solved_at(field, around=True):
    return {d: solve(place(field, d, around=around), field, guess=None)["solved"] for d in DENS}


def main():
    out = {"field_check": check_field()}
    fd = make_field(SMALL)
    cells = SMALL[0] * SMALL[1]
    res = {"周りも": solved_at(fd), "1マスだけ": solved_at(fd, around=False)}

    rows = []
    for rule, r in res.items():
        for d in DENS:
            rows.append({"rule": rule, "density_pct": 100 * d, "marks": n_marks(d, SMALL),
                         "true_density_pct": 100 * n_marks(d, SMALL) / cells, **rate(r[d])})
    out["by_density"] = rows
    a, b, c = (res["周りも"][d] for d in DENS)
    out["main"] = {"density_10": rate(a), "density_20": rate(c), "drop": gap(a, c),
                   "ratio_20_over_10": float(c.mean() / a.mean()), "drop_10_to_15": gap(a, b), "drop_15_to_20": gap(b, c),
                   "second_minus_first_half": gap(b.astype(float) - c, a.astype(float) - b),
                   "unsolved_10": rate(~a), "unsolved_20": rate(~c), "unsolved_ratio": float((~c).mean() / (~a).mean())}
    # 同じ盤番号の盤が、10%と20%でどうなったか（20%の印は、10%の印に8個足したもの）
    pair = [("10%でも20%でも解けた", a & c), ("10%では解け、20%では解けない", a & ~c),
            ("10%では解けず、20%では解けた", ~a & c), ("どちらも解けない", ~a & ~c)]
    out["same_board"] = [{"group": k, **rate(v)} for k, v in pair]
    out["same_board_check_nested"] = bool((place(fd, 0.10) <= place(fd, 0.20)).all())
    x, _, z = (res["1マスだけ"][d] for d in DENS)
    out["first_only"] = {"density_10": rate(x), "density_20": rate(z), "drop": gap(x, z), "ratio_20_over_10": float(z.mean() / x.mean())}

    remade = []
    for k in range(1, 6):
        f = make_field(SMALL, N_BOARDS, NO * 100 + k)
        r = solved_at(f)
        g = gap(r[0.10], r[0.20])
        remade.append({"seed": NO * 100 + k, "pct_10": 100 * float(r[0.10].mean()), "pct_15": 100 * float(r[0.15].mean()),
                       "pct_20": 100 * float(r[0.20].mean()), "drop": g["diff"], "drop_se": g["se"]})
    out["remade"] = remade

    write_json("a2949_main.json", out)
    write_csv(RES / "by_density.csv", rows)
    write_csv(RES / "remade_fields.csv", remade)
    write_csv(DATA / "same_board.csv", out["same_board"])

    # ---- 図1：密度ごとの解ける割合 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    q = [r for r in rows if r["rule"] == "周りも"]
    ax.bar(range(3), [r["pct"] for r in q], color=COL["small"], width=0.55, label="9×9の盤")
    ax.errorbar(range(3), [r["pct"] for r in q], yerr=[Z95 * r["se"] for r in q], fmt="none", ecolor=INK, elinewidth=1, capsize=4, label="95%の幅")
    for i, r in enumerate(q):
        ax.text(i, r["pct"] + 2.5, f"{r['pct']:.2f}%", ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"密度{r['density_pct']:.0f}%\n（印{r['marks']}個）" for r in q])
    ax.set_ylim(0, 108); ax.set_ylabel("手がかりだけで最後まで解けた盤（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("印が2倍になると、解ける割合は約3分の1になる")
    keep(fig, "a2949_solved_by_density.png", SRC + "。10,000枚ずつ、最初の1マスとその周りは印でない")

    # ---- 図2：同じ盤番号の盤の行き先 ----
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    g = out["same_board"][::-1]
    ax.barh(range(4), [r["pct"] for r in g], color=COL["small"], height=0.55, label="9×9の盤")
    ax.errorbar([r["pct"] for r in g], range(4), xerr=[Z95 * r["se"] for r in g], fmt="none", ecolor=INK, elinewidth=1, capsize=4, label="95%の幅")
    for i, r in enumerate(g):
        ax.text(r["pct"] + 1.8, i, f"{r['pct']:.2f}%", va="center", fontsize=10.5)
    ax.set_yticks(range(4)); ax.set_yticklabels([r["group"] for r in g])
    ax.set_xlim(0, 75); ax.set_xlabel("10,000枚のうちの割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("同じ盤に印を8個足すと、6割あまりが解けなくなる")
    keep(fig, "a2949_same_board.png", SRC + "。密度10%の印8個をそのまま残し、8個足して20%にした")

    # ---- 図3：最初の決まりを変えても下がるか ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for rule, col, lab, mk in (("周りも", COL["small"], "最初の1マスとその周りが印でない", "o"), ("1マスだけ", COL["first_only"], "最初の1マスだけが印でない", "s")):
        q = [r for r in rows if r["rule"] == rule]
        xx = [r["true_density_pct"] for r in q]
        ax.errorbar(xx, [r["pct"] for r in q], yerr=[Z95 * r["se"] for r in q], color=col, marker=mk, ms=6, lw=2, ecolor=INK, elinewidth=1, capsize=3, label=lab)
        for u, r in zip(xx, q):
            ax.text(u + 0.2, r["pct"] + 2.5, f"{r['pct']:.2f}%", fontsize=9.5)
    ax.set_xlim(9, 21.5); ax.set_ylim(0, 105)
    ax.set_xticks([r["true_density_pct"] for r in q]); ax.set_xticklabels([f"{r['true_density_pct']:.2f}\n（印{r['marks']}個）" for r in q])
    ax.set_xlabel("本当の密度（印の数÷81マス、%）"); ax.set_ylabel("解けた盤（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", title="9×9の盤（黒い棒は95%の幅）", title_fontsize=9.5)
    ax.set_title("どちらの最初の決まりでも、密度を上げると下がる")
    keep(fig, "a2949_first_rule.png", SRC + "。10,000枚ずつ")


if __name__ == "__main__":
    main()
