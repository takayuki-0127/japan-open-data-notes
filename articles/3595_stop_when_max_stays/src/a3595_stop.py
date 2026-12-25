"""3595 最大の番号が3枚・5枚・10枚続けて変わらなかったら見るのをやめる決まりだと、やめたときの最大の番号は本当の枚数の何%で、8割に届かないままやめる回は何%あるのか？（通し番号）

札を1枚ずつ見て、それまでの最大が変わらない札が決めた枚数だけ続いたらやめる。
やめたときの最大の番号と、見た枚数を数え、はじめから枚数を決めて見る場と、札の順だけで出る計算と比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (mean_band, q_inv, chance_max_at_most, field_check, rounded, round_half_up, pick_cards, save,
                    FIELD_EXPECTED, RUNS, TOTAL, RES, DATA, BROWN, GRAY, INK, LIGHT)

NO = 3595
RULES = (3, 5, 10)          # 最大が変わらない札が何枚続いたらやめるか
LONG = 80                   # 用意する札の枚数
SRC = "出典：作成者が置いた架空のデータ（記事3595。乱数の種 3595）"


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (bool, np.bool_)):
        return bool(z)
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def pct(v):
    """割合・外れを%にして、平均・幅の下・幅の上"""
    return [100 * t for t in mean_band(v)]


def flat(name, b):
    """3つ並んだ値を、csv の3つの列にする"""
    return {name: b[0], name + "_low": b[1], name + "_high": b[2]}


def wide(v):
    """作り直し5通りの値の、いちばん小さいものと大きいもの"""
    return [min(v), max(v)]


def show(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def draw(k=0, total=TOTAL):
    return pick_cards(np.random.default_rng([NO, k]).random((RUNS, LONG)), total)


def draw_low_first(k=0, first=10, half=TOTAL // 2):
    """はじめの first 枚は1〜half 番の中からだけ見え、そのあとは残った全部の札から見える場（主な場と同じ乱数）"""
    u = np.random.default_rng([NO, k]).random((RUNS, LONG)); out = np.empty(u.shape, np.int64); past = np.empty((RUNS, 0), np.int64)
    for j in range(LONG):
        left = (half if j < first else TOTAL) - j; x = np.minimum(np.floor(u[:, j] * left).astype(np.int64), left - 1) + 1
        for i in range(j):
            x += x >= past[:, i]
        out[:, j] = x; past = np.sort(np.concatenate([past, x[:, None]], 1), 1)
    return out


def stop(x, need):
    """やめたときの見た枚数［回］（やめなかった回は0）と、そのときの最大［回］"""
    top = np.maximum.accumulate(x, 1); new = np.concatenate([np.ones((len(x), 1), bool), x[:, 1:] > top[:, :-1]], 1)
    run = np.zeros(len(x), int); at = np.zeros(len(x), int)
    for j in range(x.shape[1]):
        run = np.where(new[:, j], 0, run + 1); at[(at == 0) & (run >= need)] = j + 1
    return at, top[np.arange(len(x)), at - 1], top


def stop_formula(need, long=4000):
    """計算：t 枚目でやめる割合。札の順がでたらめなら、t 枚目がそれまでの最大を超える割合は 1÷t で、枚ごとに関わりがない"""
    p = np.zeros(need); p[0] = 1.; at = np.zeros(long + 1)      # p[r]：最大が r 枚続けて変わっていない割合（1枚目を見た所から始める）
    for t in range(2, long + 1):
        q = np.zeros(need); q[0] = p.sum() / t; q[1:] = p[:-1] * (1 - 1 / t); at[t] = p[-1] * (1 - 1 / t); p = q
    return at


def answer(need, total=TOTAL):
    """計算：やめたときの最大の平均、8割に届かない割合、見た枚数の平均。t 枚の最大の平均は（枚数＋1）×t÷（t＋1）"""
    at = stop_formula(need); t = np.arange(len(at)); m = int(np.ceil(.8 * total)) - 1; n = min(400, len(at) - 1)
    return {"top_share": float(100 * (at * (total + 1) * t / (t + 1)).sum() / total), "below_80": float(100 * sum(at[i] * chance_max_at_most(m, i, total) for i in range(1, n))),
            "cards": float((at * t).sum()), "earliest_pct": float(100 * at[need + 1]), "after_80_cards_pct": float(100 * at[LONG + 1:].sum())}


def rule(x, need, total=TOTAL):
    at, m, top = stop(x, need); n = int(np.floor(at.mean() + .5)); f = top[:, n - 1]; low = m < .8 * total; e = at == need + 1
    # 同じ枚数の割合で、続いたかどうかを見ずに数えた値：t 枚見た最大の全部の回の平均を、t 枚でやめた回の割合で混ぜる
    w = np.bincount(at, minlength=LONG + 1)[1:] / len(at)
    return {"top_share": pct(m / total), "below_80": pct(low), "cards": mean_band(at), "cards_q50_q90_q99": [int(q_inv(at, q)) for q in (.5, .9, .99)], "not_stopped": int((at == 0).sum()),
            "same_cards_mixed_share": float(100 * (w * (top / total).mean(0)).sum()), "same_cards_mixed_below_80": float(100 * (w * (top < .8 * total).mean(0)).sum()),
            "fixed_cards": n, "fixed_share": pct(f / total), "fixed_below_80": pct(f < .8 * total), "earliest_runs": pct(e), "earliest_below_80": pct(low[e]), "below_half": pct(m < .5 * total)}


def main():
    out = {"field_check": check_field()}; x = draw()
    out["main"] = {q: rule(x, q) for q in RULES}; out["formula"] = {q: answer(q) for q in RULES}
    y = draw_low_first(); out["low_numbers_first"] = {q: rule(y, q) for q in RULES}
    out["total_500"] = {q: rule(draw(total=500), q, 500) for q in RULES}; out["total_10000"] = {q: rule(draw(total=10000), q, 10000) for q in RULES}
    out["formula_total_500"] = {q: answer(q, 500) for q in RULES}; out["formula_total_10000"] = {q: answer(q, 10000) for q in RULES}
    sweep = [dict(need=q, **answer(q)) for q in range(1, 31)]; write_csv(RES / "by_need_formula.csv", sweep)
    out["need_for_below_80"] = {str(g): next(r["need"] for r in sweep if r["below_80"] <= g) for g in (10, 5, 1)}
    re = []
    for k in range(101, 106):
        z = draw(k); r = {"column": k}
        for q in RULES:
            c = rule(z, q); r.update({"top_share_%d" % q: c["top_share"][0], "below_80_%d" % q: c["below_80"][0], "cards_%d" % q: c["cards"][0]})
        z = draw_low_first(k)                                # 逆の例も同じ5通りで作り直す
        for q in RULES:
            c = rule(z, q); r.update({"low_first_top_share_%d" % q: c["top_share"][0], "low_first_below_80_%d" % q: c["below_80"][0], "low_first_mixed_below_80_%d" % q: c["same_cards_mixed_below_80"]})
        re.append(r)
    write_csv(RES / "remake.csv", re); out["remake"] = {q: wide([r[q] for r in re]) for q in re[0] if q != "column"}
    rows = []
    for name, key in (("main", "main"), ("low_numbers_first", "low_numbers_first"), ("total_500", "total_500"), ("total_10000", "total_10000")):
        for q in RULES:
            c = out[key][q]; r = {"case": name, "need": q}
            for w in ("top_share", "below_80", "cards", "fixed_share", "fixed_below_80", "earliest_runs", "earliest_below_80"):
                r.update(flat(w, c[w]))
            r["fixed_cards"] = c["fixed_cards"]; rows.append(r)
    write_csv(RES / "rules.csv", rows)
    st = {q: stop(x, q) for q in RULES}; F = {q: stop_formula(q) for q in RULES}
    write_csv(DATA / "stop_counts.csv", [dict(cards=t, **{k: v for q in RULES for k, v in (("need%d_pct" % q, 100 * (st[q][0] == t).mean()), ("need%d_formula_pct" % q, 100 * F[q][t]))}) for t in range(1, LONG + 1)])
    write_csv(DATA / "run1_cards.csv", [{"card": j + 1, "number": x[0, j], "largest": x[0, :j + 1].max()} for j in range(30)])
    out["run1"] = {q: {"cards": st[q][0][0], "largest": st[q][1][0]} for q in RULES}
    with open(RES / "a3595_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)

    # 図1：1回目の札と、やめる所
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); j = np.arange(1, 31)
    ax.plot(j, x[0, :30], "o", color=GRAY, ms=5, label="見えた番号"); ax.step(j, np.maximum.accumulate(x[0, :30]), where="post", color=BROWN, lw=2.2, label="それまでの最大の番号")
    ax.axhline(TOTAL, color=INK, lw=1.1, label="本当の枚数"); ax.axhline(.8 * TOTAL, color=INK, lw=1, ls="--", label="本当の8割")
    for q in RULES:
        a, m = st[q][0][0], st[q][1][0]; ax.plot(a, m, "v", color=BROWN, ms=11, mec=INK); ax.annotate("%d枚の決まり：\n%d枚目でやめる" % (q, a), (a, m), {3: (4.2, 2130), 5: (10.6, 2130), 10: (21, 2130)}[q], ha="center", fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xlim(0, 31); ax.set_ylim(0, 2950); ax.set_yticks(range(0, 2001, 500)); ax.set_xlabel("見た札の枚数"); ax.set_ylabel("番号"); ax.legend(ncol=2, frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("1回目の札：最大が変わらなくなった所でやめる")
    save(fig, "a3595_first_run.png", SRC)

    # 図2：8割に届かない回と、いちばん早くやめた回
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5)); lab = ["3枚続けて", "5枚続けて", "10枚続けて"]
    for i, q in enumerate(RULES):
        c = out["main"][q]
        for ax, a, b in ((axes[0], "top_share", "fixed_share"), (axes[1], "below_80", "fixed_below_80")):
            for dx, k, face in ((-.2, a, BROWN), (.2, b, "white")):
                v = c[k]; ax.bar(i + dx, v[0], .37, facecolor=face, edgecolor=BROWN, linewidth=1.5); ax.text(i + dx, v[2] + (1.5 if ax is axes[0] else .5), show(v[0], 1), ha="center", fontsize=9.5)
    for ax in axes:
        ax.set_xticks(range(3)); ax.set_xticklabels(["%s\n（決めて%d枚）" % (l, out["main"][q]["fixed_cards"]) for l, q in zip(lab, RULES)])
    axes[0].set_ylim(0, 125); axes[0].set_yticks(range(0, 101, 20)); axes[1].set_ylim(0, 35); axes[0].set_ylabel("最大の番号÷本当の枚数（%）"); axes[1].set_ylabel("8割に届かない回（%）"); axes[0].set_title("やめたときの最大の番号"); axes[1].set_title("本当の8割に届かないままの回")
    axes[1].legend(handles=[Patch(color=BROWN, label="変わらなくなったらやめる"), Patch(facecolor="white", edgecolor=BROWN, label="はじめから枚数を決めて見る")], frameon=False, fontsize=10)
    fig.tight_layout(); save(fig, "a3595_rule_or_fixed.png", SRC + "。決めた枚数は、やめる決まりで見た枚数の平均を整数に丸めたもの")

    # 図3：やめたときの枚数の散らばり
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4), sharey=True); t = np.arange(1, 46)
    for ax, q, l in zip(axes, RULES, lab):
        ax.bar(t, [100 * (st[q][0] == a).mean() for a in t], .8, color=LIGHT); ax.plot(t[q:], 100 * F[q][q + 1:46], ":", color=INK, lw=1.6); mean = out["main"][q]["cards"][0]
        ax.axvline(mean, color=BROWN, lw=1.6); ax.text(mean + .8, 25.6, "平均%s枚" % show(mean, 1), color=BROWN, fontsize=10); ax.set_title(l + "変わらない"); ax.set_xlabel("やめたときの見た枚数"); ax.set_xlim(0, 46)
    axes[0].set_ylim(0, 28); axes[0].set_ylabel("回の割合（%）"); axes[2].legend(handles=[Patch(color=LIGHT, label="数えた回"), Line2D([], [], color=INK, ls=":", lw=1.6, label="計算の値")], frameon=False, loc="center right", fontsize=9.5)
    fig.tight_layout(); save(fig, "a3595_when_it_stops.png", SRC)


if __name__ == "__main__":
    main()
