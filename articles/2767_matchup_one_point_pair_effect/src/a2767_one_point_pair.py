"""2767 1つの組の勝つ割合を1ポイントだけ変えたとき、落ち着く割合が何ポイント動くかは、どの組を変えたかで何倍違うのか？（相性表）

企画164の共通の場の5つの型の表 TABLE5。10組それぞれで勝つ側の割合を＋1ポイント（逆向きは−1）にする。
動き＝落ち着く割合の型ごとの変わりの絶対値の最大。
落ち着く値は3つに分ける：式で出す値（相性表だけで決まる）、割合のくり返し（乱数なし、3,000日）、
シミュレーション（10,000人・1,000回、101〜200日の平均、種2767）。
「何倍」は式で動いた組どうしだけで出す（動かない0の組では割らない）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, iterate, eq_iter, equilibrium, field_check, FIELD_EXPECTED, TABLE3_ADJ, TABLE5, TYPES3, TYPES5,
                    random_tables, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO, REPS, ITER_DAYS, N_TABLES = 2767, 1000, 3000, 200
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画164の共通の場、乱数 seed {NO}"
R = lambda x, nd=4: round_half_up(x, nd)
P = lambda v: [R(a * 100) for a in np.ravel(v)]
sim_runs = lambda V: simulate(V, reps=REPS, seed=NO)["X"][:, 100:].mean(1)      # 回×型


def pairs(W):
    """勝つ側の割合が50%を超える向きの組（行 i が列 j に勝ち越す）"""
    K = len(W); return [(i, j) for i in range(K) for j in range(K) if W[i, j] > 0.5 + 1e-12]


def nudge(W, i, j, d=0.01):
    V = W.copy(); V[i, j] += d; V[j, i] -= d
    return np.round(V, 10)


def table_rows(W, types, d=0.01):
    e0, q0 = equilibrium(W), eq_iter(W, days=ITER_DAYS); rows = []
    for i, j in pairs(W):
        V = nudge(W, i, j, d); fe = equilibrium(V) - e0; qe = eq_iter(V, days=ITER_DAYS) - q0
        top = lambda v: types[int(np.abs(v).argmax())]
        mf, mq = np.abs(fe).max(), np.abs(qe).max()
        rows.append({"pair": f"{types[i]}→{types[j]}", "win_pct": R(W[i, j] * 100, 1), "change_pt": R(d * 100, 1),
                     "formula_max_pt": R(mf * 100) if mf > 1e-9 else 0.0, "formula_top": top(fe) if mf > 1e-9 else "",
                     "iter_max_pt": R(mq * 100), "iter_top": top(qe), "_f": mf, "_q": mq,
                     **{f"formula_{t}": R(a * 100) if abs(a) > 1e-9 else 0.0 for t, a in zip(types, fe)},
                     **{f"iter_{t}": R(a * 100) for t, a in zip(types, qe)}})
    return rows


def summary(rows):
    f = [r["_f"] for r in rows if r["formula_max_pt"] > 0]; q = [r["_q"] for r in rows]      # 倍率は丸める前の値で出す
    fr = [r for r in rows if r["formula_max_pt"] > 0]
    qi = [r["_q"] for r in fr]
    return {"formula_moved": len(f), "formula_zero": len(rows) - len(f), "formula_max": R(max(f) * 100), "formula_min": R(min(f) * 100), "formula_ratio": R(max(f) / min(f)),
            "iter_max": R(max(q) * 100), "iter_min": R(min(q) * 100, 6), "iter_ratio_all": R(max(q) / min(q), 1),
            "iter_ratio_moved_pairs": R(max(qi) / min(qi)),
            "iter_max_zero_pairs": max([r["iter_max_pt"] for r in rows if r["formula_max_pt"] == 0], default=None)}


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    got = field_check()
    t5, t5m, t3 = table_rows(TABLE5, TYPES5), table_rows(TABLE5, TYPES5, -0.01), table_rows(TABLE3_ADJ, TYPES3)
    s5, s5m, s3 = summary(t5), summary(t5m), summary(t3)
    for r in t5 + t5m + t3:
        del r["_f"], r["_q"]
    # シミュレーション：式で動く3組と、式で動かない組のうち、くり返しでいちばん動いた1組
    zero = max([r for r in t5 if r["formula_max_pt"] == 0], key=lambda r: r["iter_max_pt"])["pair"]
    ix = {f"{TYPES5[i]}→{TYPES5[j]}": (i, j) for i, j in pairs(TABLE5)}
    s0 = sim_runs(TABLE5); sim = []
    for nm in [r["pair"] for r in t5 if r["formula_max_pt"] > 0] + [zero]:
        s1 = sim_runs(nudge(TABLE5, *ix[nm])); d = s1.mean(0) - s0.mean(0); k = int(np.abs(d).argmax())
        se = np.sqrt(s1.var(0, ddof=1) / REPS + s0.var(0, ddof=1) / REPS)
        it = next(r for r in t5 if r["pair"] == nm)
        sim.append({"pair": nm, "sim_max_pt": R(abs(d[k]) * 100), "sim_top": TYPES5[k], "se_pt": R(se[k] * 100),
                    "formula_max_pt": it["formula_max_pt"], "iter_max_pt": it["iter_max_pt"],
                    **{f"sim_{t}": R(a * 100) for t, a in zip(TYPES5, d)}, "run_sd_pt": R(s0[:, k].std(ddof=1) * 100)})
    # でたらめな表：全部に勝ち越す型がなく、式で使われる型が3つの表
    ratios, kinds, third = [], [], 0; nn = 0; other = []
    for W in random_tables(NO, N_TABLES):
        if (W > 0.5).sum(1).max() >= 4: continue
        nn += 1; e = equilibrium(W); used = np.nonzero(e > 1e-9)[0]
        if len(used) != 3: other.append(len(used)); continue
        mv = []
        for i, j in pairs(W):
            fe = equilibrium(nudge(W, i, j)) - e; mv.append((np.abs(fe).max(), int(np.abs(fe).argmax()), i, j))
        on = [v for v in mv if v[0] > 1e-9]
        kinds.append(len(on)); inside = [v for v in on if v[2] in used and v[3] in used]
        third += all(v[1] not in (v[2], v[3]) for v in inside)
        ratios.append(max(v[0] for v in inside) / min(v[0] for v in inside))
    ratios = np.array(ratios); q = lambda p: R(np.quantile(ratios, p, method="inverted_cdf"))
    e5 = equilibrium(TABLE5)
    out = {
        "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
        "settled5": {"formula": P(e5), "iter_3000": P(eq_iter(TABLE5, days=ITER_DAYS)), "sim_101_200": P(s0.mean(0)),
                     "formula_winrate_unused": {t: R((TABLE5 @ e5)[k] * 100) for k, t in enumerate(TYPES5) if e5[k] < 1e-9},
                     "iter_2000_vs_3000_maxdiff_pt": R(np.abs(eq_iter(TABLE5, days=2000) - eq_iter(TABLE5, days=3000)).max() * 100, 6)},
        "table5_plus1": t5, "summary5_plus1": s5, "table5_minus1": t5m, "summary5_minus1": s5m,
        "formula_after_top_pair": P(equilibrium(nudge(TABLE5, *ix["D→E"]))),
        "table3_plus1": t3, "summary3_plus1": s3, "sim": sim,
        "random_tables": {"n": N_TABLES, "nodominant": nn, "three_used": len(ratios), "other_used_dist": {str(k): other.count(k) for k in sorted(set(other))},
                          "pairs_moved_dist": {str(k): kinds.count(k) for k in sorted(set(kinds))}, "top_is_third_type": third,
                          "ratio_median": q(.5), "ratio_q10": q(.1), "ratio_q90": q(.9), "ratio_min": R(ratios.min()), "ratio_max": R(ratios.max())},
    }
    (RES / "a2767_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write(RES / "table5_pairs.csv", t5 + t5m); write(RES / "table3_pairs.csv", t3); write(RES / "sim_pairs.csv", sim)
    write(DATA / "random_table_ratios.csv", [{"table": i + 1, "ratio": R(v)} for i, v in enumerate(ratios)])

    # 図1：10組の動き
    od = sorted(t5, key=lambda r: (r["formula_max_pt"], r["iter_max_pt"])); y = np.arange(len(od))
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.barh(y + .19, [r["formula_max_pt"] for r in od], height=.36, color=BLUE, label="式で出す値")
    ax.barh(y - .19, [r["iter_max_pt"] for r in od], height=.36, color=LIGHT, label="割合のくり返しの値")
    for yy, r in zip(y, od):
        ax.text(r["formula_max_pt"] + .03, yy + .19, f"{round_half_up(r['formula_max_pt'], 2):.2f}" if r["formula_max_pt"] else "0", va="center", fontsize=8.5)
        ax.text(r["iter_max_pt"] + .03, yy - .19, f"{r['iter_max_pt']:.4f}" if r["iter_max_pt"] < .01 else f"{round_half_up(r['iter_max_pt'], 2):.2f}", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([r["pair"] for r in od]); ax.set_xlim(0, 3.2)
    ax.set_xlabel("いちばん動いた型の、落ち着く割合の動き（ポイント）"); ax.set_ylabel("1ポイント上げた組（勝つ側→負ける側）")
    ax.set_title("式で動くのは、使われる3つの型（B・D・E）どうしの3組だけ", loc="left"); ax.legend(frameon=False, loc="lower right")
    save(fig, "a2767_pair_moves.png", SRC)

    # 図2：動いた3組で、どの型がどちらへ動いたか
    mvd = sorted([r for r in t5 if r["formula_max_pt"] > 0], key=lambda r: -r["formula_max_pt"])
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); x = np.arange(3)
    for k, (t, c) in enumerate(zip("BDE", (ORANGE, BLUE, GREEN))):
        v = [r["formula_" + t] for r in mvd]; b = ax.bar(x + (k - 1) * .26, v, width=.24, color=c, label=f"型{t}")
        for xx, a in zip(x + (k - 1) * .26, v):
            ax.text(xx, a + (.06 if a > 0 else -.06), f"{round_half_up(a, 2):+.2f}", ha="center", va="bottom" if a > 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(x); ax.set_xticklabels([f"{r['pair']} を＋1ポイント" for r in mvd]); ax.set_ylim(-2.3, 3.4)
    ax.set_ylabel("式で出す落ち着く割合の動き（ポイント）"); ax.set_title("増えるのは、変えた組に入っていない3つ目の型", loc="left"); ax.legend(frameon=False, ncol=3, loc="upper right")
    save(fig, "a2767_who_moves.png", SRC)

    # 図3：でたらめな表での倍率
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); hi = 6.0
    ax.hist(np.minimum(ratios, hi - 1e-9), bins=np.arange(1, hi + .01, .25), color=BLUE, edgecolor="white")
    ax.axvline(out["summary5_plus1"]["formula_ratio"], color=ORANGE, lw=2); ax.text(out["summary5_plus1"]["formula_ratio"] + .06, ax.get_ylim()[1] * .93, "主な5つの型の表 2.14倍", fontsize=9.5)
    ax.set_xlabel("いちばん動いた組÷いちばん動かなかった組（倍、式の値。6倍以上は右端にまとめた）"); ax.set_ylabel("表の数")
    ax.set_title(f"作り直した表（使われる型が3つの{len(ratios)}枚）での違い", loc="left")
    save(fig, "a2767_random_ratio.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
