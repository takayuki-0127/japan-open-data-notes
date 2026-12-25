"""3593 番号の1文字を読み違える札が2%まざると、最大の番号から直した見込みと平均の2倍とで、外れの平均はそれぞれ何倍になるのか？（通し番号）

共通の場の札に、1枚ごとに2%の割合で、4けたの番号のどれか1文字が別の数字に変わる読み違いを入れる。
同じ回どうしで、読み違いのある・なしの外れを比べる。枚数・けた・札の全体の枚数・読み違える割合も替える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (draw_field, from_max, from_mean, from_second, miss, mean_band, ratio_band, q_inv, field_check, rounded,
                    round_half_up, save, FIELD_EXPECTED, FIELD_SEED, RES, DATA, BLUE, ORANGE, PURPLE, GRAY, INK)

NO = 3593
SRC = "出典：作成者が置いた架空のデータ（記事3593。乱数の種 3585・3593）"
WAYS = (("max", from_max, "最大から直した見込み", BLUE), ("mean", from_mean, "平均の2倍", ORANGE), ("second", from_second, "2番目から直した見込み", PURPLE))
SETS = [(FIELD_SEED, 0)] + [(358500 + i, 100 + i) for i in range(1, 6)]      # 主な場と、作り直し5通り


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


def misread(x, k, p=.02, digits=4, where=None):
    """p の割合の札で、digits けた（0を補う）のどれか1文字を、別の数字に読み違える。where は読み違えるけた（0が1の位）"""
    r = np.random.default_rng([NO, k]); hit = r.random(x.shape) < p
    pos = np.floor(r.random(x.shape) * digits).astype(int); add = np.floor(r.random(x.shape) * 9).astype(int) + 1
    if where is not None:
        pos[:] = where
    ten = 10 ** pos; old = x // ten % 10; new = (old + add) % 10
    return np.where(hit, x + (new - old) * ten, x), hit


def compare(x, k, total=2000, **kw):
    """3つの見込みの、読み違いのない外れ・ある外れ・何倍か"""
    y, hit = misread(x, k, **kw); out = {}
    for name, est, _, _ in WAYS:
        a, b = miss(est(y), total), miss(est(x), total)
        out[name] = {"before": pct(b), "after": pct(a), "times": ratio_band(a, b), "over_after": pct(est(y) / total - 1),
                     "middle_before": 100 * float(q_inv(b, .5)), "middle_after": 100 * float(q_inv(a, .5))}
    out["any_misread"] = pct(hit.any(1)); out["max_above_total"] = pct(y.max(1) > total)
    return out


def main():
    out = {"field_check": check_field()}
    f = draw_field(); x = f[:, :10]; y, hit = misread(x, 0)
    out["main"] = compare(x, 0)
    out["misread_card_pct"] = pct(hit.ravel())
    out["mean_minus_max_after"] = pct(miss(from_mean(y)) - miss(from_max(y)))

    # 回を3つに分ける：読み違いなし・あるが最大は2,000以下・最大が2,000を超えた
    over = y.max(1) > 2000; some = hit.any(1); grp = []
    for name, i in (("no_misread", ~some), ("misread_max_within_2000", some & ~over), ("max_above_2000", over), ("max_not_above_2000", ~over)):
        g = {"group": name, "runs_pct": 100 * i.mean()}
        for w, est, _, _ in WAYS:
            g.update(flat(w + "_after", pct(miss(est(y[i]))))); g[w + "_before"] = pct(miss(est(x[i])))[0]
        g["share_of_added_miss_max_pct"] = 100 * (miss(from_max(y)) - miss(from_max(x)))[i].sum() / (miss(from_max(y)) - miss(from_max(x))).sum()
        grp.append(g)
    write_csv(RES / "by_run_group.csv", grp); out["by_run_group"] = grp

    # 枚数・割合・けた・全体の枚数
    def table(name, items):
        rows = []
        for tag, xx, total, kw in items:
            c = compare(xx, 0, total, **kw); r = {"case": tag}
            for w, *_ in WAYS:
                r.update({w + "_before": c[w]["before"][0]}); r.update(flat(w + "_after", c[w]["after"])); r.update(flat(w + "_times", c[w]["times"]))
            r["any_misread_pct"] = c["any_misread"][0]; r["max_above_total_pct"] = c["max_above_total"][0]; rows.append(r)
        write_csv(RES / name, rows); return rows
    bn = table("by_cards.csv", [(n, f[:, :n], 2000, {}) for n in (5, 10, 20, 40)])
    br = table("by_rate.csv", [(p, x, 2000, {"p": p}) for p in (.005, .01, .02, .05)])
    bd = table("by_digit.csv", [(t, x, 2000, {"where": w}) for t, w in (("ones", 0), ("tens", 1), ("hundreds", 2), ("thousands", 3))])
    bt = table("by_total.csv", [("%d_%ddigits" % (N, d), draw_field(total=N)[:, :10], N, {"digits": d}) for N, d in ((500, 3), (500, 4), (2000, 4), (5000, 4), (9000, 4), (10000, 5))])
    out.update(by_cards=bn, by_rate=br, by_digit=bd, by_total=bt)

    # 作り直し5通り
    re = []
    for seed, k in SETS[1:]:
        h = draw_field(seed); c = compare(h[:, :10], k); c40 = compare(h, k); r = {"seed": seed}
        for w, *_ in WAYS:
            r[w + "_times"] = c[w]["times"][0]; r[w + "_after"] = c[w]["after"][0]
        r["max_above_total_pct"] = c["max_above_total"][0]; r["max_after_40"] = c40["max"]["after"][0]; r["max_times_40"] = c40["max"]["times"][0]; re.append(r)
    write_csv(RES / "remake.csv", re); out["remake"] = {q: wide([r[q] for r in re]) for q in re[0] if q != "seed"}

    rows = []
    for i in range(200):
        rows.append({"run": i + 1, "misread_cards": int(hit[i].sum()), "max_before": int(x[i].max()), "max_after": int(y[i].max()),
                     "from_max_before": from_max(x[i:i + 1])[0], "from_max_after": from_max(y[i:i + 1])[0], "from_mean_before": from_mean(x[i:i + 1])[0], "from_mean_after": from_mean(y[i:i + 1])[0]})
    write_csv(DATA / "first_runs.csv", rows)
    with open(RES / "a3593_main.json", "w", encoding="utf-8") as g:
        json.dump(r4(out), g, ensure_ascii=False, indent=1)

    # 図1：10枚のときの、読み違いのある・なしの外れ
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for i, (w, _, name, col) in enumerate(WAYS):
        c = out["main"][w]
        for j, (b, face) in enumerate(((c["before"], "white"), (c["after"], col))):
            xx = i * 2.6 + j; ax.bar(xx, b[0], .88, color=face, edgecolor=col, linewidth=1.6)
            ax.errorbar(xx, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3); ax.text(xx, b[2] + .35, show(b[0]), ha="center", fontsize=10)
        ax.text(i * 2.6 + .5, 20.3, show(c["times"][0]) + "倍", ha="center", fontsize=12, fontweight="bold")
    ax.set_xticks([i * 2.6 + .5 for i in range(3)]); ax.set_xticklabels([w[2] for w in WAYS]); ax.set_ylim(0, 25); ax.set_ylabel("外れの平均（%）")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, label="読み違いなし"), Patch(facecolor=INK, edgecolor=INK, label="2%の札を読み違える")], loc="upper center", ncol=2, frameon=False, fontsize=10)
    ax.set_title("2,000枚のうち10枚を見る：最大からの外れだけが大きく増える")
    save(fig, "a3593_before_after.png", SRC + "。細い線は平均の確かさの幅")

    # 図2：見る枚数と外れ
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.5), sharey=True); ns = [r["case"] for r in bn]
    for ax, end, tt in ((axes[0], "_before", "読み違いなし"), (axes[1], "_after", "2%の札を読み違える")):
        for w, _, name, col in WAYS:
            v = [r[w + end] for r in bn]; ax.plot(ns, v, "-o", color=col, mfc="white" if end == "_before" else col, lw=2, label=name)
            put = {("max", "_before", 10): (0, -15), ("max", "_before", 40): (17, -5), ("mean", "_after", 10): (12, -21), ("mean", "_before", 10): (17, 5)}
            if w != "second":
                for a, b in zip(ns, v):
                    if a in (10, 40):
                        ax.annotate(show(b, 1), (a, b), put.get((w, end, a), (0, 8)), textcoords="offset points", ha="center", fontsize=9.5, color=col)
        ax.set_title(tt); ax.set_xticks(ns); ax.set_xlabel("見る札の枚数"); ax.set_xlim(2, 45)
    axes[0].set_ylim(0, 42); axes[0].set_ylabel("外れの平均（%）"); axes[0].legend(frameon=False, fontsize=10, loc="upper right")
    fig.suptitle("2%の読み違いがまざると、最大からの外れは10枚より多く見るほど増える", y=1.0); fig.tight_layout()
    save(fig, "a3593_more_cards.png", SRC + "。札は2,000枚、4けた")

    # 図3：けたと、札の全体の枚数
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6)); wd = .38
    for ax, rows, lab in ((axes[0], bd, ["1の位", "10の位", "100の位", "1,000の位"]), (axes[1], [bt[i] for i in (1, 2, 3, 4, 5)], ["500枚\n4けた", "2,000枚\n4けた", "5,000枚\n4けた", "9,000枚\n4けた", "10,000枚\n5けた"])):
        for i, r in enumerate(rows):
            for j, (w, _, _, col) in enumerate(WAYS[:2]):
                ax.bar(i + (j - .5) * wd, r[w + "_times"], wd * .94, color=col); ax.text(i + (j - .5) * wd, r[w + "_times"] + .08, show(r[w + "_times"]), ha="center", fontsize=8.5)
        ax.axhline(1, color=INK, lw=1, ls=":"); ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab); ax.set_ylim(0, 10)
    axes[0].set_ylabel("外れの平均は、読み違いのないときの何倍か"); axes[0].set_title("読み違えるけた（2,000枚）"); axes[1].set_title("札の全体の枚数（どのけたも同じ割合）")
    axes[1].legend(handles=[Patch(color=c, label=n) for _, _, n, c in WAYS[:2]] + [Line2D([], [], color=INK, ls=":", lw=1, label="1倍（変わらない）")], frameon=False, fontsize=9.5, loc="upper right")
    fig.tight_layout(); save(fig, "a3593_digit_and_total.png", SRC + "。10枚を見て、2%の札を読み違える")


if __name__ == "__main__":
    main()
