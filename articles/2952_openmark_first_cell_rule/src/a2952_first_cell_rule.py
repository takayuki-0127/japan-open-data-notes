"""2952 最初の1マスの周りも印でない決まりにすると、最初の1マスだけ印でない決まりより、解ける割合は何ポイント上がるのか？（マスを開けるパズル）

共通の場（場の種2949）の盤10,000枚ずつ。同じ盤番号・同じ最初の1マスで、2つの最初の決まりを比べる。
運に頼らず、確実に決まるマスがなくなったら止まる。上がった分が、最初の1マスの数が0でなかった盤から来ることも数える。
"""
import json
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (SMALL, LARGE, N_BOARDS, make_field, n_marks, place, solve, first_open, place_kind, field_check,
                    FIELD_EXPECTED, se_pct, se_mean, round_half_up, save, COL, INK, RES, DATA)

NO = 2952
SRC = "出典：作成者が置いた架空の盤（記事2952、乱数の種 2949）"
DENS = (0.10, 0.15, 0.20)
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


def zero_formula(size, marks):
    """最初の1マスだけに印を置かないとき、最初の数が0になる割合（式、%）"""
    cells = size[0] * size[1]; kind = place_kind(size)
    return 100 * sum(float((kind == i).mean()) * comb(cells - 1 - k, marks) / comb(cells - 1, marks) for i, k in enumerate((8, 5, 3)))


def one(size, d, n=N_BOARDS, seed=2949, detail=True):
    fd = make_field(size, n, seed)
    m_only, m_around = place(fd, d, around=False), place(fd, d)
    ro = solve(m_only, fd, guess=None)
    only, around = ro["solved"], solve(m_around, fd, guess=None)["solved"]
    g = gap(around, only)
    row = {"board": NAME[size], "density_pct": 100 * d, "marks": n_marks(d, size), "boards": n, "seed": seed,
           "only_pct": 100 * float(only.mean()), "only_se": se_pct(100 * float(only.mean()), n),
           "around_pct": 100 * float(around.mean()), "around_se": se_pct(100 * float(around.mean()), n), **g,
           "ratio": float(around.mean() / only.mean())}
    if not detail:
        return row, None
    z = first_open(m_only, fd)[0] == 0
    kind = place_kind(size)[fd["first"]]
    cut = {"board": NAME[size], "density_pct": 100 * d, "first_zero_pct": 100 * float(z.mean()), "first_zero_formula_pct": zero_formula(size, n_marks(d, size)),
           "zero_boards": int(z.sum()), "zero_solved": rate(only[z]), "nonzero_boards": int((~z).sum()), "nonzero_solved": int(only[~z].sum()),
           "nonzero_opened_one": int((ro["opened"][~z] == 1).sum()), "around_solved": rate(around),
           "zero_boards_same_marks": int((m_only[z] == m_around[z]).all(1).sum()),
           "nonzero_solved_if_around": rate(around[~z]), "solved_only_rule_but_not_around": int((only & ~around).sum()),
           "stuck_at_first_pct": 100 * float((~z).mean()), "stuck_later_pct": 100 * float((z & ~only).mean()),
           "by_place": [{"place": p, "boards": int((kind == i).sum()), "first_zero_pct": 100 * float(z[kind == i].mean()),
                         "zero_solved": rate(only[z & (kind == i)]), "around_solved": rate(around[kind == i])} for i, p in enumerate(("真ん中", "端", "角"))]}
    return row, cut


def main():
    out = {"field_check": check_field()}
    rows, cuts = [], []
    for size in (SMALL, LARGE):
        for d in DENS:
            r, c = one(size, d); rows.append(r); cuts.append(c)
            print(r, c, flush=True)
    out["main"] = rows[1]; out["by_condition"] = rows; out["first_number"] = cuts
    out["remade"] = [one(SMALL, 0.15, N_BOARDS, NO * 100 + k, False)[0] for k in range(1, 6)]
    write_json("a2952_main.json", out)
    write_csv(RES / "by_condition.csv", rows)
    write_csv(RES / "remade_fields.csv", out["remade"])
    flat = [{"board": c["board"], "density_pct": c["density_pct"], "first_zero_pct": c["first_zero_pct"], "first_zero_formula_pct": c["first_zero_formula_pct"],
             "zero_boards": c["zero_boards"], "zero_solved_pct": c["zero_solved"]["pct"], "zero_solved_se": c["zero_solved"]["se"],
             "around_solved_pct": c["around_solved"]["pct"], "around_solved_se": c["around_solved"]["se"],
             "nonzero_solved": c["nonzero_solved"], "stuck_at_first_pct": c["stuck_at_first_pct"], "stuck_later_pct": c["stuck_later_pct"]} for c in cuts]
    write_csv(DATA / "first_number.csv", flat)

    cols = {"9×9": COL["small"], "30×16": COL["large"]}

    # ---- 図1：2つの決まりの解ける割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, nm in zip(axes, ("9×9", "30×16")):
        q = [r for r in rows if r["board"] == nm]; x = np.arange(3)
        for k, (key, col, lab) in enumerate((("only", COL["first_only"], "最初の1マスだけが印でない"), ("around", cols[nm], "最初の1マスとその周りが印でない"))):
            v = [r[f"{key}_pct"] for r in q]
            ax.bar(x + (k - 0.5) * 0.4, v, width=0.38, color=col, label=lab)
            ax.errorbar(x + (k - 0.5) * 0.4, v, yerr=[Z95 * r[f"{key}_se"] for r in q], fmt="none", ecolor=INK, elinewidth=1, capsize=3, label="95%の幅" if k else None)
            for u, w in zip(x, v):
                ax.text(u + (k - 0.5) * 0.4, w + 2.2, f"{w:.2f}", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels([f"密度{r['density_pct']:.0f}%\n（印{r['marks']}個）" for r in q])
        ax.set_title(f"{nm}の盤", fontsize=12); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("手がかりだけで最後まで解けた盤（%）")
    keep(fig, "a2952_two_rules.png", SRC + "。10,000枚ずつ、同じ盤番号・同じ最初の1マス")

    # ---- 図2：9×9・15%の1万枚の行き先 ----
    c = cuts[1]; ar = c["around_solved"]["pct"]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    parts = [("解けた", [c["zero_solved"]["count"] / N_BOARDS * 100, ar], None), ("途中で止まった", [c["stuck_later_pct"], 100 - ar], "//"),
             ("最初の1マスだけ開いて止まった", [c["stuck_at_first_pct"], 0.0], "xx")]
    left = np.zeros(2); base = [COL["first_only"], COL["small"]]
    for i, (lab, v, h) in enumerate(parts):
        ax.barh([1, 0], v, left=left, height=0.5, color=base if h is None else "white", edgecolor=base, hatch=h, lw=1.2)
        for y, w, l0 in zip([1, 0], v, left):
            if w > 0:
                ax.text(l0 + w / 2, y, f"{w:.2f}%", ha="center", va="center", fontsize=10, color=INK if h or y else "white",
                        bbox=dict(fc="white", ec="none", pad=1.5) if h else None)
        left = left + np.array(v)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=("#dddddd" if h is None else "white"), ec=INK, hatch=h, label=lab) for lab, _, h in parts], frameon=False, fontsize=9.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["最初の1マスだけが\n印でない", "その周りも\n印でない"]); ax.set_xlim(0, 100); ax.set_ylim(-0.4, 1.4)
    ax.set_xlabel("10,000枚のうちの割合（%）"); ax.set_title("上がった分は、最初の1マスで止まる盤がなくなった分")
    keep(fig, "a2952_where_boards_go.png", SRC + "。9×9の盤、密度15%（印12個）、10,000枚ずつ。解けた割合の95%の幅は、上が±0.82、下が±0.90ポイント", y=-0.2)

    # ---- 図3：最初の数が0だった盤だけで比べる ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, nm in zip(axes, ("9×9", "30×16")):
        q = [c for c in cuts if c["board"] == nm]; x = np.arange(3)
        for k, (key, col, mk, lab) in enumerate((("zero_solved", COL["first_only"], "s", "最初の1マスだけが印でない盤のうち、\n最初の数が0だった盤"), ("around_solved", cols[nm], "o", "その周りも印でない盤（全部）"))):
            v = [c[key]["pct"] for c in q]
            ax.errorbar(x + (k - 0.5) * 0.24, v, yerr=[Z95 * c[key]["se"] for c in q], fmt=mk, ms=4, color=col, ecolor=INK, elinewidth=1, capsize=6, label=lab)
            for u, w in zip(x, v):
                ax.text(u + (k - 0.5) * 0.24 + (0.09 if k else -0.09), w, f"{w:.2f}", ha="left" if k else "right", va="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels([f"密度{c['density_pct']:.0f}%" for c in q]); ax.set_xlim(-0.6, 2.6)
        ax.set_title(f"{nm}の盤", fontsize=12); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("解けた盤（%）")
    fig.suptitle("最初の数が0の盤だけで見ると、2つの決まりの解ける割合は近い", y=1.0, fontsize=13)
    keep(fig, "a2952_first_zero_only.png", SRC + "。黒い棒は95%の幅")


if __name__ == "__main__":
    main()
