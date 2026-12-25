"""3594 「日付＋その日の1番から」の番号で、30日分の札のうち20枚が見えたとき、見えた日ごとの最大の番号を足すと、30日の合計の何%にしかならないのか？（通し番号）

毎日1番から振り直す番号札を30日分置き、全部の札から20枚を同じ見えやすさで見る。
見えた日ごとの最大の番号の合計を、30日の合計の枚数と比べ、足りない分を「見えた日の中」と「見えなかった日」に分ける。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (pick_cards, mean_band, ratio_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED, RUNS, RES, DATA,
                    BLUE, BROWN, GRAY, INK)

NO = 3594
SRC = "出典：作成者が置いた架空のデータ（記事3594。乱数の種 3594）"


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


def days_and_cards(k=0, lo=40, hi=100, n=20, days=30):
    """1日の枚数［回×日］、日ごとの最大の番号［回×日］、日ごとの見えた枚数［回×日］"""
    r = np.random.default_rng([NO, k]); size = np.floor(r.random((RUNS, days)) * (hi - lo + 1)).astype(np.int64) + lo
    edge = np.concatenate([np.zeros((RUNS, 1), np.int64), np.cumsum(size, 1)], 1); x = pick_cards(r.random((RUNS, n)), edge[:, -1])
    top = np.zeros(size.shape, np.int64); cnt = np.zeros(size.shape, np.int64); rows = np.arange(RUNS)
    for j in range(n):
        d = (edge[:, 1:] < x[:, j:j + 1]).sum(1); v = x[:, j] - edge[rows, d]
        top[rows, d] = np.maximum(top[rows, d], v); cnt[rows, d] += 1
    return size, top, cnt


def shares(size, top, cnt):
    """30日の合計に対する割合を回ごとに出して、平均と幅にする（%）"""
    T = size.sum(1); days = size.shape[1]; seen = cnt > 0; s = seen.sum(1)
    fix = np.where(seen, top * (1 + 1 / np.maximum(cnt, 1)) - 1, 0).sum(1); per = fix / s * days / T
    a, b = top.sum(1), (size * seen).sum(1)
    return {"sum_of_tops": pct(a / T), "short_within_seen_days": pct((b - a) / T), "unseen_days": pct(1 - b / T), "sum_of_fixed": pct(fix / T),
            "per_day_times_days": pct(per), "per_day_miss": pct(np.abs(per - 1)), "largest_times_days": pct(top.max(1) * days / T),
            "days_seen": mean_band(s), "tops_in_seen_days": [100 * t for t in ratio_band(a, b)], "total_cards": mean_band(T)}


def by_formula(size, n):
    """計算：1日の枚数が決まっているときの、日ごとの最大の合計と、見えない日の枚数の割合の見込み（%）。
    ある日の最大が v 番より大きいのは、その日の v 番より上の札が1枚でも見えたとき"""
    T = size.sum(1).astype(float); none = np.ones((int(size.max()) + 1, len(T)))
    for m in range(1, len(none)):
        for j in range(n):
            none[m] *= (T - m - j) / (T - j)             # 決まった m 枚が1枚も見えない割合
    tops = sum((1 - none[m]) * (size >= m).sum(1) for m in range(1, len(none)))
    unseen = (size * np.take_along_axis(none.T, size, 1)).sum(1)
    return {"sum_of_tops": float(100 * (tops / T).mean()), "unseen_days": float(100 * (unseen / T).mean())}


def main():
    out = {"field_check": check_field()}
    size, top, cnt = days_and_cards(); out["main"] = shares(size, top, cnt); out["formula"] = by_formula(size, 20)
    out["same70_formula"] = by_formula(np.full((1, 30), 70), 20)
    T = size.sum(1); s = (cnt > 0).sum(1); out["runs_tops_above_half_pct"] = float(100 * (top.sum(1) > T / 2).mean())
    out["days_seen_range"] = [int(s.min()), int(s.max())]; r = top.sum(1) / T; out["run_share_low_high_tenth"] = [float(100 * np.quantile(r, q, method="inverted_cdf")) for q in (.1, .9)]

    cases = [("main", {}), ("cards_5", {"n": 5}), ("cards_10", {"n": 10}), ("cards_40", {"n": 40}), ("cards_80", {"n": 80}), ("same_70", {"lo": 70, "hi": 70}), ("wide_10_130", {"lo": 10, "hi": 130}),
             ("days_10", {"days": 10}), ("size_400_1000", {"lo": 400, "hi": 1000}), ("total_500_size_10_24", {"lo": 10, "hi": 24}), ("total_10000_size_190_476", {"lo": 190, "hi": 476})]
    rows = []; keep = {}
    for name, kw in cases:
        c = out["main"] if name == "main" else shares(*days_and_cards(**kw)); keep[name] = c; q = {"case": name}
        for a, b in c.items():
            q.update(flat(a, b))
        rows.append(q)
    write_csv(RES / "variants.csv", rows); out["variants"] = keep

    re = [shares(*days_and_cards(k)) for k in range(101, 106)]
    out["remake"] = {q: wide([x[q][0] for x in re]) for q in re[0]}
    write_csv(RES / "remake.csv", [dict(column=101 + i, **{q: x[q][0] for q in x}) for i, x in enumerate(re)])
    write_csv(DATA / "run1_days.csv", [{"day": d + 1, "cards": size[0, d], "seen": cnt[0, d], "largest_seen": top[0, d]} for d in range(30)])
    write_csv(DATA / "days_seen.csv", [{"days_seen": d, "runs_pct": 100 * (s == d).mean()} for d in range(int(s.min()), int(s.max()) + 1)])
    out["run1"] = {"total": size[0].sum(), "sum_of_tops": top[0].sum(), "days_seen": s[0], "share_pct": 100 * r[0]}
    with open(RES / "a3594_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)

    # 図1：1回目の30日
    fig, ax = plt.subplots(figsize=(10, 4.4)); d = np.arange(1, 31)
    ax.bar(d, size[0], .8, facecolor="white", edgecolor=[INK if c == 0 else GRAY for c in cnt[0]], linewidth=1.2); ax.bar(d, top[0], .8, color=BROWN)
    for i in range(30):
        if cnt[0, i]:
            ax.text(i + 1, size[0, i] + 1.5, "%d枚" % cnt[0, i], ha="center", fontsize=8)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30]); ax.set_xlabel("日"); ax.set_ylabel("その日の番号札（枚）"); ax.set_ylim(0, 132); ax.set_xlim(.2, 30.8)
    ax.legend(handles=[Patch(color=BROWN, label="見えた札のいちばん大きい番号"), Patch(facecolor="white", edgecolor=GRAY, label="見えた日の、それより上の札"), Patch(facecolor="white", edgecolor=INK, label="1枚も見えなかった日")], ncol=3, frameon=False, fontsize=9.5, loc="upper center")
    ax.set_title("1回目：30日で%s枚のうち、見えた日は%d日、最大の番号の合計は%d" % (format(int(size[0].sum()), ","), s[0], top[0].sum()))
    save(fig, "a3594_first_run.png", SRC + "。棒の上の数は、その日の見えた札の枚数")

    # 図2：見る枚数と、足りない分の内わけ
    fig, ax = plt.subplots(figsize=(10, 4.6)); ks = ["cards_5", "cards_10", "main", "cards_40", "cards_80"]
    for i, k in enumerate(ks):
        c = keep[k]; a, b, e = c["sum_of_tops"][0], c["short_within_seen_days"][0], c["unseen_days"][0]
        ax.bar(i, a, .66, color=BROWN); ax.bar(i, b, .66, bottom=a, facecolor="white", edgecolor=GRAY, linewidth=1.4, hatch=".."); ax.bar(i, e, .66, bottom=a + b, facecolor="white", edgecolor=INK, linewidth=1.4)
        for v, y, col in ((a, a / 2, "white"), (b, a + b / 2, INK), (e, a + b + e / 2, INK)):
            ax.text(i, y, show(v, 1), ha="center", va="center", fontsize=10, color=col, bbox=dict(facecolor="white", edgecolor="none", pad=1.2) if col == INK else None)
    ax.set_xticks(range(5)); ax.set_xticklabels(["%s枚\n（見えた日 %s日）" % (n, show(keep[k]["days_seen"][0], 1)) for n, k in zip((5, 10, 20, 40, 80), ks)]); ax.set_ylim(0, 124); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("30日分から見た札の枚数"); ax.set_ylabel("30日の合計に対する割合（%）")
    ax.legend(handles=[Patch(color=BROWN, label="日ごとの最大の合計"), Patch(facecolor="white", edgecolor=GRAY, hatch="..", label="見えた日の中で足りない分"), Patch(facecolor="white", edgecolor=INK, label="見えなかった日の分")], ncol=3, frameon=False, fontsize=9.5, loc="upper center")
    ax.set_title("20枚では、足りない分の多くが「1枚も見えなかった日」"); save(fig, "a3594_what_is_missing.png", SRC + "。2,100枚ほどを30日に分けた場", y=-.05)

    # 図3：足し方ごとの割合
    fig, ax = plt.subplots(figsize=(9.6, 4.7)); ways = (("sum_of_tops", BROWN, None), ("sum_of_fixed", BLUE, None), ("per_day_times_days", "white", "///"), ("largest_times_days", "white", None))
    for i, k in enumerate(("same_70", "main", "wide_10_130")):
        for j, (w, col, h) in enumerate(ways):
            b = keep[k][w]; xx = i * 5 + j; ax.bar(xx, b[0], .88, facecolor=col, edgecolor=BLUE if h else BROWN if j != 1 else BLUE, hatch=h, linewidth=1.4); ax.text(xx, max(b[0], 101 if b[0] > 90 else 0) + 2, show(b[0], 1), ha="center", fontsize=9.5)
    ax.axhline(100, color=INK, lw=1.2); ax.text(15.7, 102.5, "本当の合計", fontsize=9.5, ha="right"); ax.set_xlim(-.8, 15.8); ax.set_ylim(0, 205); ax.set_xticks([1.5, 6.5, 11.5]); ax.set_xticklabels(["どの日も70枚", "1日40〜100枚（主な場）", "1日10〜130枚"]); ax.set_ylabel("30日の合計に対する割合（%）")
    ax.legend(handles=[Patch(color=BROWN, label="日ごとの最大の合計"), Patch(color=BLUE, label="日ごとに直した見込みの合計"), Patch(facecolor="white", edgecolor=BLUE, hatch="///", label="直した見込みの1日あたり×30日"), Patch(facecolor="white", edgecolor=BROWN, label="いちばん大きい番号×30日")], ncol=2, frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("足し方で、少なくも多くも出る（20枚を見る）"); save(fig, "a3594_ways_to_total.png", SRC)


if __name__ == "__main__":
    main()
