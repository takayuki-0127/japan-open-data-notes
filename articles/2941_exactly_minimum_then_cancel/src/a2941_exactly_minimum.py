"""2941 締めの後に1割が取り消すと、締めの日に下限ちょうどだった回のうち何%が当日に下限を下回るのか？（開く人数の下限）

共通の場（場の種2937、200回×2,000期）。締めの日の人数と、締めのあとに1割が取り消した当日の人数を回ごとに比べる。
下限ちょうどの回の割合は式で決まる（1−0.9の8乗）。開くと決めた回全部での割合と、その内わけを数える。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2941、乱数の種 2937）"
REMAKE = (293701, 293702, 293703)          # 場を作り直す確かめの種


def ratio(a, b, k=1.0):
    """期ごとの合計どうしの割り算と、期を束にした引き直しの幅。k=100 なら%"""
    return [k * x for x in boot_band(lambda x, y: x / y, a, b)]


def mean3(v, k=1.0):
    return [k * x for x in mean_band(v)]


def swing(v):
    """1期ごとの値の10%点・真ん中・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(row):
    """幅つきの値（平均・下・上）を3列に広げる"""
    out = {}
    for k, v in row.items():
        if isinstance(v, list):
            out[k], out[k + "_low"], out[k + "_high"] = v
        else:
            out[k] = v
    return out



def below_prob(n, m, cancel):
    """締めの日に n 人受けた回が、当日 m 人を下回る割合（式）"""
    keep = 1 - cancel
    return float(sum(math.comb(n, j) * keep ** j * cancel ** (n - j) for j in range(min(m, n + 1))))


def formula(m, mean, spread, cancel):
    """開くと決めた回全部で下回る割合と、下回る回のうち締めの日にちょうどだった割合（場の置き方から足し上げる）"""
    p = exact_counts(mean, spread); q = p[:CAPACITY + 1].copy(); q[CAPACITY] = p[CAPACITY:].sum()
    low = {n: q[n] * below_prob(n, m, cancel) for n in range(m, CAPACITY + 1)}
    return 100 * sum(low.values()) / q[m:].sum(), 100 * low[m] / sum(low.values())


def count(m=MINIMUM, mean=MEAN, spread=SPREAD, cancel=CANCEL, seed=FIELD_SEED):
    n = np.minimum(make_field(mean, spread, seed=seed)["apply"], CAPACITY); c = come_count(n, cancel, seed=seed)
    x, h, low = n == m, n >= m, c < m
    ex, op, exl, opl = x.sum(1), h.sum(1), (x & low).sum(1), (h & low).sum(1)
    fo, fe = formula(m, mean, spread, cancel)
    r = {"minimum": m, "mean": float(mean), "spread": float(spread), "cancel": float(cancel),
         "exact_below_pct": ratio(exl, ex, 100), "exact_below_formula_pct": 100 * (1 - (1 - cancel) ** m),
         "exact_of_all_pct": mean3(ex / PER_TERM, 100), "exact_of_open_pct": ratio(ex, op, 100),
         "open_below_pct": ratio(opl, op, 100), "open_below_formula_pct": fo,
         "below_was_exact_pct": ratio(exl, opl, 100), "below_was_exact_formula_pct": fe}
    return r, n, c, (ex, op, exl, opl)


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    base, n, c, (ex, op, exl, opl) = count()
    base["per_term"] = {"exact": mean3(ex), "exact_swing": swing(ex), "open": mean3(op), "open_swing": swing(op),
                        "exact_below": mean3(exl), "exact_below_swing": swing(exl),
                        "open_below": mean3(opl), "open_below_swing": swing(opl)}
    out["main"] = base

    # 締めの日の人数ごと
    by = []
    for k in range(MINIMUM, CAPACITY + 1):
        x = n == k; low = x & (c < MINIMUM)
        by.append({"close_people": k, "rounds_per_term": mean3(x.sum(1)), "below_per_term": mean3(low.sum(1)),
                   "below_pct": ratio(low.sum(1), x.sum(1), 100), "below_formula_pct": 100 * below_prob(k, MINIMUM, CANCEL)})
    out["by_close_people"] = by

    # ちょうどの回の当日の人数
    x = n == MINIMUM; day = []
    for k in range(MINIMUM + 1):
        day.append({"day_people": k, "rounds": int((c[x] == k).sum()), "pct": ratio((x & (c == k)).sum(1), ex, 100),
                    "formula_pct": 100 * math.comb(8, k) * .9 ** k * .1 ** (8 - k)})
    out["exact_day_people"] = day
    out["exact_day_mean"] = ratio((c * x).sum(1), ex)
    out["exact_day_6_or_less_pct"] = ratio((x & (c <= 6)).sum(1), ex, 100)
    # 開くと決めた回で下回ったとき、何人足りないか
    h = (n >= MINIMUM) & (c < MINIMUM)
    out["short_by_one_pct"] = ratio((h & (c == MINIMUM - 1)).sum(1), h.sum(1), 100)

    # 置き方を変える
    st = [("主な置き方", base)]
    for name, kw in [("下限5人", {"m": 5}), ("下限10人", {"m": 10}), ("下限12人", {"m": 12}),
                     ("取り消し5%", {"cancel": .05}), ("取り消し20%", {"cancel": .2}),
                     ("平均8人", {"mean": 8}), ("平均16人", {"mean": 16}), ("ばらつき0.1", {"spread": .1}), ("ばらつき0.5", {"spread": .5})]:
        st.append((name, count(**kw)[0]))
    out["settings"] = [{"name": a, **{k: v for k, v in b.items() if k != "per_term"}} for a, b in st]
    out["pairs_cancel_formula_pct"] = 100 * (1 - .9 ** 4)
    out["remake"] = [{"seed": s, **{k: v for k, v in count(seed=s)[0].items() if k in ("exact_below_pct", "open_below_pct", "below_was_exact_pct")}} for s in REMAKE]

    json.dump(out, open(RES / "a2941_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", [flat(r) for r in out["settings"]])
    write_csv(RES / "by_close_people.csv", [flat(r) for r in by])
    write_csv(DATA / "exact_day_people.csv", [flat(r) for r in day])

    src = SRC
    # 図1：ちょうどの回の当日の人数
    fig, ax = plt.subplots(figsize=(8, 4.2)); ks = list(range(4, 9)); v = [day[k]["pct"][0] for k in ks]
    ax.bar(ks[:-1], v[:-1], color=GRAY, width=.65, label="当日は下限を下回った"); ax.bar(ks[-1:], v[-1:], color=BLUE, width=.65, label="当日も下限のまま")
    for k, y in zip(ks, v): ax.text(k, y + .8, f"{round_half_up(y, 1)}%", ha="center", fontsize=9.5)
    ax.axvline(7.5, color=INK, ls=":", lw=1.3, label="下限（8人）の境")
    ax.set_ylim(0, 52); ax.set_xticks(ks); ax.set_xticklabels([f"{k}人" for k in ks]); ax.set_xlabel("当日に来た人の数（締めの日はどれも8人）"); ax.set_ylabel("下限ちょうどだった回のうちの割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("8人ちょうどで開くと決めた回は、半分より多くが当日7人以下")
    save(fig, "a2941_exact_day_people.png", src + "。3人以下はごくわずかなので省いた")

    # 図2：締めの日の人数ごとの、1期の回数
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); xs = [b["close_people"] for b in by]; al = np.array([b["rounds_per_term"][0] for b in by]); lo = np.array([b["below_per_term"][0] for b in by])
    ax.bar(xs, lo, color=GRAY, width=.7, label="当日に下限（8人）を下回った回"); ax.bar(xs, al - lo, bottom=lo, color=BLUE, width=.7, label="当日も下限以上だった回")
    for k in range(4): ax.text(xs[k], al[k] + .35, f"下回る\n{round_half_up(lo[k], 1)}回", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([str(k) for k in xs[:-1]] + ["20\n（満席）"]); ax.set_ylim(0, 24); ax.set_xlabel("締めの日に受けていた人の数（人）"); ax.set_ylabel("1期（200回）あたりの回数")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("下回る回の6割あまりは、締めの日にちょうど8人だった回")
    save(fig, "a2941_by_close_people.png", src + "。2,000期の平均。満席は申し込みが20人以上の回", y=-.07)

    # 図3：置き方を変える
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True); nm = [r["name"] for r in out["settings"]]; y = np.arange(len(nm))[::-1]
    for ax, key, tt, top in [(axes[0], "exact_below_pct", "下限ちょうどだった回のうち", 105), (axes[1], "open_below_pct", "開くと決めた回全部のうち", 105)]:
        v = [r[key][0] for r in out["settings"]]
        ax.barh(y[:1], v[:1], color=BLUE, height=.6, label="主な置き方"); ax.barh(y[1:], v[1:], color=ORANGE, height=.6, label="1つだけ変えた置き方")
        for yi, vv in zip(y, v): ax.text(vv + 1.2, yi, f"{round_half_up(vv, 1)}%", va="center", fontsize=9)
        ax.set_xlim(0, top); ax.set_title(tt, fontsize=12); ax.set_xlabel("当日に下限を下回った割合（%）")
    axes[0].set_yticks(y); axes[0].set_yticklabels(nm); axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a2941_settings.png", src + "。主な置き方は平均10人・ばらつき0.3・下限8人・取り消し1割")
    print("秒 %.1f" % (time.time() - t0))


if __name__ == "__main__":
    main()
