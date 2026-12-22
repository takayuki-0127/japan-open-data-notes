"""2864 並べ直しで物を1つずらす手間を1回と数えると、前へ戻す並べ方と使った回数の順の並べ方とで、探す回数と手間の合計はどちらが何割少ないのか？（前に戻す並べ方）

始めから100,000回の1回あたりの平均。使った回数の順で、回数を数えて覚えておく手間は入れていない。場の種2853。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import (RES, DATA, RUNS, USES, SETTLED, save, make_field, run_rule, Shelf, shares, shares_two_level, mean_band,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NAME = {"front": "前へ戻す", "swap": "1つ前と入れかえる", "count": "使った回数の順"}
SRC = "出典：作成者が置いた架空の場（物100・使う回数100,000回を100回。乱数の種 2853）"


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi}


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n")


COSTS = (0, .1, .5, 1, 2)


def shift_field(m=10, to=50, at=SETTLED):
    """at 回目までは場のまま、その後は多い順の1〜m番目と to+1〜to+m 番目の物の使われ方を入れかえる"""
    F = make_field(); mp = np.arange(100, dtype=np.int16); mp[:m] = np.arange(to, to + m); mp[to:to + m] = np.arange(m)
    F["x"][at:] = mp[F["x"][at:]]
    return F


def less(a, b):
    """a が b より何%少ないか（回ごとの値の平均と幅）"""
    return band((1 - a / b) * 100)


def main():
    t0 = time.time(); out = start(); F = make_field(); S, M, win = {}, {}, {}
    out["main"] = {}
    for r in NAME:
        k, m = run_rule(F, r, moves=True); S[r], M[r] = k.sum(0, dtype=np.int64) / USES, m.sum(0, dtype=np.int64) / USES
        win[r] = (k.astype(np.int32) + m).reshape(100, 1000, RUNS).mean((1, 2))
        out["main"][r] = {"search": band(S[r]), "moves": band(M[r]), "sum": band(S[r] + M[r]), "settled_moves": float(m[SETTLED:].mean()),
                          "settled_sum": float(k[SETTLED:].mean() + m[SETTLED:].mean()), "moved_uses_pct": float((m > 0).mean() * 100)}
    T = {r: S[r] + M[r] for r in NAME}; f = c.front_mean(F["p"])
    out["count_less_pct"] = less(T["count"], T["front"]); out["swap_less_pct"] = less(T["swap"], T["front"])
    out["formula_front_sum"] = 2 * f - 1; out["formula_front_search"] = f
    out["front_moves_equals_search_minus_1"] = bool(np.array_equal(np.round(M["front"] * USES), np.round(S["front"] * USES) - USES))
    out["gap_front_minus_count"] = band(T["front"] - T["count"])        # ③の回数を覚える手間が1回あたりこれを超えると向きが変わる
    print("main", round(time.time() - t0, 1))

    # ---- 1つずらす手間の大きさを変える ----
    out["by_cost"] = {}; rows = []
    for w in COSTS:
        v = {r: S[r] + w * M[r] for r in NAME}
        out["by_cost"][w] = {**{r: float(v[r].mean()) for r in NAME}, "count_less_pct": less(v["count"], v["front"]), "swap_less_pct": less(v["swap"], v["front"])}
        q = out["by_cost"][w]["count_less_pct"]; rows.append((f"1つずらす手間{w}回", *(out["by_cost"][w][r] for r in NAME), q["mean"], q["lo"], q["hi"]))

    # ---- 偏りを変える ----
    out["by_skew"] = {}
    for sh in (.3, .9):
        H = make_field(share=sh); v = {}
        for r in NAME:
            k, m = run_rule(H, r, moves=True); v[r] = k.mean(0) + m.mean(0)
        out["by_skew"][sh] = {**{r: float(v[r].mean()) for r in NAME}, "count_less_pct": less(v["count"], v["front"]), "swap_less_pct": less(v["swap"], v["front"])}
        q = out["by_skew"][sh]["count_less_pct"]; rows.append((f"上位1割が{round(sh * 10)}割", *(out["by_skew"][sh][r] for r in NAME), q["mean"], q["lo"], q["hi"])); print("skew", sh, round(time.time() - t0, 1))

    # ---- よく使う物が入れかわった後 ----
    G = shift_field(); U = {}
    for r in NAME:
        k, m = run_rule(G, r, moves=True)
        U[r] = {n: (k[SETTLED:SETTLED + n].mean(0), m[SETTLED:SETTLED + n].mean(0)) for n in (1000, 5000, 50000)}
    out["after_change"] = {}
    for n in (1000, 5000, 50000):
        a, b = U["count"][n], U["front"][n]
        out["after_change"][n] = {**{r: {"search": band(U[r][n][0]), "moves": band(U[r][n][1]), "sum": band(U[r][n][0] + U[r][n][1])} for r in NAME},
                                  "count_less_pct_sum": less(a[0] + a[1], b[0] + b[1]), "count_less_pct_search_only": less(a[0], b[0])}
        q = out["after_change"][n]["count_less_pct_sum"]; rows.append((f"入れかわった後の{n:,}回".replace(",", ""), *(out["after_change"][n][r]["sum"]["mean"] for r in NAME), q["mean"], q["lo"], q["hi"]))
    wcsv(RES / "variants.csv", ["variant", "front_sum", "swap_sum", "count_sum", "count_less_pct", "lo", "hi"], rows)
    wcsv(DATA / "sum_by_1000_uses.csv", ["uses_to", *NAME], [((j + 1) * 1000, *(float(win[r][j]) for r in NAME)) for j in range(100)])
    dump("a2864_main.json", out); print("after_change", round(time.time() - t0, 1))

    # ---- 図 ----
    lab = ["前へ戻す", "1つ前と入れかえる", "使った回数の順"]; P = out["main"]
    fig, ax = plt.subplots(figsize=(8, 4.3)); a = [P[r]["search"]["mean"] for r in NAME]; b = [P[r]["moves"]["mean"] for r in NAME]
    ax.bar(range(3), a, color=BLUE, width=.55, label="探す回数"); ax.bar(range(3), b, bottom=a, color=ORANGE, width=.55, label="ずらす手間（1つ＝1回）")
    for i in range(3):
        ax.text(i, a[i] + b[i] + .8, f"合計 {c.round_half_up(P[list(NAME)[i]]['sum']['mean'], 4):.4f}", ha="center", fontsize=10); ax.text(i, a[i] / 2, f"{c.round_half_up(a[i], 4):.4f}", ha="center", va="center", color="white", fontsize=9.5)
    ax.text(0, a[0] + b[0] / 2, f"{c.round_half_up(b[0], 4):.4f}", ha="center", va="center", color="white", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_ylim(0, 54); ax.set_ylabel("1回使うあたりの平均（回）"); ax.legend(frameon=False)
    ax.set_title("前へ戻す並べ方は、探す回数とほぼ同じだけずらす手間がかかる"); save(fig, "a2864_stacked.png", SRC + "。回数を覚えておく手間は入れていない")

    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(1, 101) * 1000
    for r, col in zip(NAME, (BLUE, ORANGE, GREEN)):
        ax.plot(x, win[r], color=col, lw=2, label=NAME[r])
    ax.set_xlim(0, 100_000); ax.set_ylim(0, 54); ax.set_xticks(range(0, 100_001, 20_000)); ax.set_xticklabels([f"{v:,}" for v in range(0, 100_001, 20_000)])
    ax.set_xlabel("始めから使った回数"); ax.set_ylabel("探す回数＋ずらす手間（1回あたり）"); ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .62)); ax.set_title("合計の差は、始めの1,000回から最後まで続く")
    save(fig, "a2864_by_time.png", SRC + "。1,000回ごとの平均")

    fig, ax = plt.subplots(figsize=(8, 4.2)); n3 = (1000, 5000, 50000); w = .36
    for off, key, col, l in ((-w / 2, "count_less_pct_search_only", GRAY, "探す回数だけ"), (w / 2, "count_less_pct_sum", ORANGE, "探す回数＋ずらす手間")):
        for j, n in enumerate(n3):
            v = out["after_change"][n][key]; ax.bar(j + off, v["mean"], w, color=col, label=l if j == 0 else None); ax.errorbar(j + off, v["mean"], yerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]], color=INK, capsize=3, lw=1)
            ax.text(j + off, v["mean"] + (2 if v["mean"] > 0 else -2), f"{c.round_half_up(v['mean'], 1):.1f}%".replace("-", "−"), ha="center", va="bottom" if v["mean"] > 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=.8); ax.set_ylim(-85, 65); ax.set_xticks(range(3)); ax.set_xticklabels([f"入れかわった後の\n{n:,}回" for n in n3])
    ax.set_ylabel("「使った回数の順」が少ない割合（%）\n負なら「前へ戻す」の方が少ない", fontsize=9.5, linespacing=1.6); ax.legend(frameon=False, loc="lower right"); ax.set_title("よく使う物が入れかわった直後は、手間を足すと向きが変わる")
    save(fig, "a2864_after_change.png", SRC + "。50,001回目から上位10個の使われ方を入れかえた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
