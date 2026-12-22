"""3054 親子の記録が9割残る2人の系図を照らすと、共通の先祖が見つかる代は本当より何代さかのぼるか（先祖の数）

同じ系図で、本当に共通の先祖が初めて現れる代と、残った記録だけでたどって初めて見つかる代を、組ごとに比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (parents, kept, trace_focus, count_ancestors, shared, mean_band, boot_band, round_half_up, rounded, field_check, save,
                    FIELD_EXPECTED, FIELD_SEED, DATA, RES, ORANGE, PURPLE, INK)

NO = 3054
SRC = "出典：作成者が置いた架空のデータ（記事3054）。"
REMAKE = (304501, 304502, 304503, 305401, 305402)      # 場を作り直すときの種（系図も記録もこの種）
GENS = 10


def band(v):
    """回ごとの値の平均と95%の幅"""
    return list(mean_band(np.asarray(v, float)))


def ratio(fn, *cols):
    """回ごとの列の平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def write_json(path, d):
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def bands(ax, xs, bs):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2, zorder=4)


def remade(rows, key, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    v = [r[key][0] for r in rows]
    return {"low": min(v), "high": max(v), "main": now, "main_inside": min(v) <= now <= max(v)}


def cut_formula(q, gens=GENS):
    """1人の記録が gens 代までに全部途切れる割合（枝の広がりだけを見た式）と、2人のどちらかが途切れる割合（%）"""
    x = 0.0
    for _ in range(gens):
        x = (1 - q + q * x) ** 2
    return 100 * x, 100 * (1 - (1 - x) ** 2)


def look(n, q, seed=FIELD_SEED, rec=NO):
    """組ごとの、本当に現れる代 A・記録で見つかる代 B（どちらも0は10代までにない）・どちらかの記録が10代前まで届かない組"""
    A = B = None
    for t, C, R in trace_focus(n, GENS, seed, q=q, rec_seed=rec):
        x, y = shared(C) > 0, shared(R) > 0
        if A is None:
            A = np.zeros(x.shape, int); B = A.copy()
        A[(A == 0) & x] = t; B[(B == 0) & y] = t
    z = count_ancestors(R) == 0
    return A, B, z[:, 0::2] | z[:, 1::2]


def summary(n, q, A, B, cut):
    ok, miss = B > 0, B == 0; s = lambda m: m.sum(1); d = B - A; div = lambda x, y: x / y; pct = lambda x, y: 100 * x / y
    return {"n": n, "kept": q, "pairs": int(A.size), "found": int(ok.sum()), "missed": int(miss.sum()), "true_absent": int((A == 0).sum()),
            "back": ratio(div, s(d * ok), s(ok)), "true_gen_found": ratio(div, s(A * ok), s(ok)), "found_gen": ratio(div, s(B * ok), s(ok)),
            "missed_pct": band(100 * miss.mean(1)), "cut_pct": band(100 * cut.mean(1)), "cut": int(cut.sum()), "missed_and_cut": int((miss & cut).sum()), "found_and_cut": int((ok & cut).sum()),
            "missed_cut_pct": float(100 * (miss & cut).sum() / max(1, miss.sum())), "same_gen_pct": ratio(pct, s((d == 0) & ok), s(ok)),
            "back_pct": {str(k): float(100 * ((d == k) & ok).sum() / ok.sum()) for k in range(0, 10)},
            "cut_formula_one": cut_formula(q)[0], "cut_formula_either": cut_formula(q)[1]}


def walk_check(runs=40, n=1000, q=.9):
    """別の作り：1人ずつ番号の集まりでたどり、本当の代と見つかる代を出して、合わない組の数を返す"""
    P = [parents(t, n, n)[:runs] for t in range(1, GENS + 1)]; K = [kept(t, n, q, NO)[:runs] for t in range(1, GENS + 1)]; A, B, _ = look(n, q); bad = 0
    for k in range(runs):
        for i in range(5):
            S, T, a, b = [{2 * i}, {2 * i + 1}], [{2 * i}, {2 * i + 1}], 0, 0
            for t in range(1, GENS + 1):
                S = [{int(z) for h in s for z in P[t - 1][k, h]} for s in S]
                T = [{int(P[t - 1][k, h, j]) for h in s for j in (0, 1) if K[t - 1][k, h, j]} for s in T]
                a = a or (t if S[0] & S[1] else 0); b = b or (t if T[0] & T[1] else 0)
            bad += (a, b) != (A[k, i], B[k, i])
    return {"pairs": runs * 5, "mismatch": int(bad)}


def main():
    out = {"field_check": check_field()}; A, B, cut = look(1000, .9); m = out["main"] = summary(1000, .9, A, B, cut); out["true_gen_all"] = band(A.mean(1))
    cases = [summary(n, q, *look(n, q)) for n, q in ((1000, .95), (1000, .8), (1000, .7), (200, .9))]; cases.insert(1, m); out["cases"] = cases
    re = [{"seed": s, **{k: v for k, v in summary(1000, .9, *look(1000, .9, s, s)).items() if k in ("back", "missed_pct", "missed", "missed_and_cut", "cut", "found_and_cut", "same_gen_pct")}} for s in REMAKE]
    out["remake"] = re; out["remake_range"] = {k: remade(re, k, m[k][0]) for k in ("back", "missed_pct", "same_gen_pct")}
    out["walk_check"] = walk_check()
    gens = [{"gen": t, "true_pct": float(100 * (A == t).mean()), "found_pct": float(100 * (B == t).mean()), "true_cum_pct": float(100 * ((A > 0) & (A <= t)).mean()), "found_cum_pct": float(100 * ((B > 0) & (B <= t)).mean())} for t in range(1, GENS + 1)]
    out["by_gen"] = gens; write_json(RES / "a3054_main.json", out); write_csv(RES / "by_gen.csv", gens)
    keep = lambda r: {**flat("back", r["back"]), **flat("missed_pct", r["missed_pct"])}
    write_csv(RES / "by_case.csv", [{"n": r["n"], "kept": r["kept"], **keep(r), **flat("same_gen_pct", r["same_gen_pct"]), "missed": r["missed"], "missed_and_cut": r["missed_and_cut"], "cut": r["cut"], "cut_formula_either": r["cut_formula_either"]} for r in cases])
    write_csv(RES / "remake.csv", [{"seed": r["seed"], **keep(r), "missed": r["missed"], "missed_and_cut": r["missed_and_cut"], "cut": r["cut"]} for r in re])
    write_csv(DATA / "pairs.csv", [{"run": i + 1, "pair": j + 1, "true_gen": int(A[i, j]), "found_gen": int(B[i, j]), "record_cut": int(cut[i, j])} for i in range(A.shape[0]) for j in range(A.shape[1])])

    # 図1：本当の代と見つかる代
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); x = np.arange(1, GENS + 1); p, q = [r["true_pct"] for r in gens], [r["found_pct"] for r in gens]
    ax.bar(x - .2, p, .4, color=ORANGE, label="本当に共通の先祖が初めて現れる代"); ax.bar(x + .2, q, .4, color=PURPLE, label="残った記録で初めて見つかる代"); ax.bar(11.2, m["missed_pct"][0], .4, color="white", edgecolor=PURPLE, lw=1.4, label="10代までに見つからない組")
    for i in range(GENS):
        for v, dx in ((p[i], -.2), (q[i], .2)):
            if v > 0:
                ax.text(x[i] + dx, v + .6, num(v), ha="center", fontsize=7.5)
    ax.text(11.2, m["missed_pct"][0] + .6, num(m["missed_pct"][0]), ha="center", fontsize=7.5)
    ax.set_xticks(list(x) + [11.2], [str(t) for t in x] + ["なし"]); ax.set_xlabel("何代前か"); ax.set_ylabel("5,000組のうちの割合（%）"); ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("記録が9割残る2人では、共通の先祖が見つかる代は本当よりさかのぼる", loc="left"); save(fig, "a3054_generations.png", SRC)

    # 図2：何代さかのぼって見つかるか
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = [m["back_pct"][str(k)] for k in range(5)]; v.append(100 - sum(v))
    ax.bar(range(6), v, .65, color=PURPLE, label="見つかった組")
    for i, z in enumerate(v):
        ax.text(i, z + 1, num(z) + "%", ha="center", fontsize=10)
    ax.set_xticks(range(6), ["0代\n（同じ代）", "1代", "2代", "3代", "4代", "5代以上"]); ax.set_xlabel("本当の代からさらにさかのぼった代の数"); ax.set_ylabel(f"見つかった{m['found']:,}組のうちの割合（%）"); ax.set_ylim(0, 62); ax.legend(frameon=False)
    ax.set_title("半分あまりは本当と同じ代で見つかる（記録が9割残るとき）", loc="left"); save(fig, "a3054_delay.png", SRC, y=-.07)

    # 図3：残る割合ごと
    c = [r for r in cases if r["n"] == 1000]; k = np.arange(4); fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3)); fig.subplots_adjust(wspace=.28)
    ax[0].bar(k, [r["back"][0] for r in c], .6, color=PURPLE, label="見つかった組"); ax[1].bar(k, [r["missed_pct"][0] for r in c], .6, color="white", edgecolor=PURPLE, lw=1.6, label="見つからない組")
    for a, key, nd, unit, up in ((ax[0], "back", 2, "代", .08), (ax[1], "missed_pct", 1, "%", 1.4)):
        bands(a, k, [r[key] for r in c]); a.set_xticks(k, [f"{round(100 * r['kept'])}%" for r in c]); a.set_xlabel("1つのつながりの記録が残る割合")
        for i, r in enumerate(c):
            a.text(i, r[key][2] + up, num(r[key][0], nd) + unit, ha="center", fontsize=10)
        a.legend(frameon=False, loc="upper left")
    ax[0].set_ylim(0, 3.6); ax[1].set_ylim(0, 60); ax[0].set_ylabel("本当よりさかのぼる代（平均）"); ax[1].set_ylabel("5,000組のうちの割合（%）")
    ax[0].set_title("見つかった組が、さらにさかのぼる代", loc="left"); ax[1].set_title("10代までに見つからない組", loc="left"); save(fig, "a3054_by_kept.png", SRC)


if __name__ == "__main__":
    main()
