"""3590 30日の間に番号が500番から2,000番まで増えていくとき、3日ごとに1枚ずつ見た10枚から直した見込みは、最後の日の枚数より何%少ないのか？（通し番号）

その日までにある札から、日ごとに別に1枚見る。見た番号の最大から直した見込みを、最後の日の2,000枚と比べる。
"""
import json
from common import *

NO = 3590                                 # 記事の番号（場面の乱数の種）
REMAKES = [(358500 + i, 100 + i) for i in range(1, 6)]      # 作り直し5通り（場の種、場面の乱数の番号）
EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SRC = "出典：作成者が置いた架空のデータ（%s）"


def rng(k):
    return np.random.default_rng([NO, k])


def B(v):
    """平均と幅［平均, 下, 上］"""
    return list(mean_band(v))


def P(v):
    """割合・外れを%で［平均, 下, 上］"""
    return [100 * t for t in mean_band(v)]


def span(vals):
    return [float(min(vals)), float(max(vals))]


def r2(v, nd=2):
    return "%.*f" % (nd, round_half_up(v, nd))


def bars(q):
    """幅つきの図のための、上下の長さ"""
    q = np.asarray(q, float).reshape(-1, 3); return np.array([q[:, 0] - q[:, 1], q[:, 2] - q[:, 0]])


def cell(v):
    """名前の中にコンマがあるときは、引用符で囲む"""
    return '"%s"' % v if isinstance(v, str) and "," in v else str(v)


def wcsv(path, rows):
    """値が［平均, 下, 上］の列は、_low・_high の列に分けて書く"""
    out = []
    for r in rows:
        q = {}
        for k, v in r.items():
            if isinstance(v, list): q[k], q[k + "_low"], q[k + "_high"] = v
            else: q[k] = v
        out.append(q)
    ks = list(out[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in out:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], float) else cell(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


DAYS3 = tuple(range(3, 31, 3))


def straight(start=500, per=50):
    return lambda d: start + per * d


def bent(power):
    """500番から2,000番まで、日数の power 乗の形で増える"""
    return lambda d: 500 + np.round(1500 * (np.asarray(d) / 30) ** power).astype(int)


def look(r, grow, days, per_day=1):
    """見た番号［回×枚目］と、その日の終わりの枚数。日ごとに別に見る"""
    n = np.asarray(grow(np.repeat(np.array(days), per_day))).astype(np.int64)
    return np.floor(r.random((RUNS, len(n))) * n).astype(np.int64) + 1, n


def less_by_sum(n):
    """計算：見た日ごとの枚数 n から、最大から直した見込みの平均が最後の日の枚数より何%少ないか、届かない回、外れ（番号を全部足す）"""
    n = np.asarray(n, float); T = int(n[-1]); v = np.arange(T + 1); top = np.minimum(v[:, None] / n[None, :], 1).prod(1)      # top[v]：最大が v 番以下になる割合
    p = np.diff(top); e = v[1:] * (1 + 1 / len(n)) - 1
    return {"less_by_sum_pct": float(100 * (1 - (p * e).sum() / T)), "not_reach_by_sum_pct": float(100 * p[e < T].sum()), "miss_by_sum_pct": float(100 * (p * np.abs(e - T)).sum() / T)}


def measure(r, grow, days, per_day=1):
    x, n = look(r, grow, days, per_day); T = int(n[-1]); m = x.shape[1]; a = from_max(x); s = np.sort(x, 1); c = (x / n).max(1) * (1 + 1 / m) * T
    return {"last_day_cards": T, "seen": m, "less_pct": P(1 - a / T), **less_by_sum(n), "not_reach_pct": P(a < T), "miss_pct": P(miss(a, T)), "less_by_mean_pct": P(1 - from_mean(x) / T),
            "fixed_more_pct": P(c / T - 1), "fixed_miss_pct": P(miss(c, T)), "fixed_not_reach_pct": P(c < T), "average_of_days": float(n.mean()), "more_than_average_of_days_pct": P(a / n.mean() - 1), "same_card_twice_pct": P((s[:, 1:] == s[:, :-1]).any(1))}


def main():
    out = start_results(); base = straight(); M = measure(rng(0), base, DAYS3); out["main"] = M
    rem = []
    for _, k in REMAKES:
        q = measure(rng(k), base, DAYS3); rem.append({"remake": k, **{t: q[t][0] for t in ("less_pct", "not_reach_pct", "miss_pct", "less_by_mean_pct", "fixed_more_pct", "fixed_miss_pct")}})
    out["remake"] = {t: span([q[t] for q in rem]) for t in rem[0] if t != "remake"}
    z = pick_cards(rng(50).random((RUNS, 10)), TOTAL); e = from_max(z); out["all_on_last_day"] = {"less_pct": P(1 - e / TOTAL), "not_reach_pct": P(e < TOTAL), "not_reach_by_sum_pct": 100 * chance_max_at_most(1819, 10), "miss_pct": P(miss(e))}      # 1,819番以下なら、1.1倍して1を引いても2,000に届かない
    every = tuple(range(1, 31)); rows = [{"name": "3日ごとに1枚（主な場）", **M}]
    add = lambda name, r, *a, **k: rows.append({"name": name, **measure(r, *a, **k)})
    add("10日ごとに1枚（3枚）", rng(0), base, (10, 20, 30)); add("6日ごとに1枚（5枚）", rng(0), base, tuple(range(6, 31, 6))); add("毎日1枚（30枚）", rng(0), base, every); add("3日ごとに4枚（40枚）", rng(0), base, DAYS3, 4)
    add("1,250番から1日25番", rng(0), straight(1250, 25), DAYS3); add("1,700番から1日10番", rng(0), straight(1700, 10), DAYS3); add("0番から1日67番", rng(0), straight(0, 67), DAYS3)
    r = rng(51); add("終わりに急に増える（日数の2乗）", r, bent(2), DAYS3); add("はじめに増える（日数の平方根）", r, bent(.5), DAYS3)
    small = lambda d: np.floor(125 + 12.5 * np.asarray(d)); add("札500枚（125番から1日12.5番、端数は切り捨て）", rng(0), small, DAYS3); add("札10,000枚（2,500番から1日250番）", rng(0), straight(2500, 250), DAYS3)
    out["others"] = rows; finish(out, "a3590_main.json"); wcsv(RES / "other_settings.csv", rows); wcsv(RES / "remake.csv", rem)
    x, n = look(rng(0), base, DAYS3); wcsv(DATA / "first_run_10_cards.csv", [{"day": d, "cards_on_that_day": int(b), "number": int(a)} for d, a, b in zip(DAYS3, x[0], n)])
    est = from_max(x); edges = np.arange(0, 2250, 50); h = np.histogram(est, edges)[0]; assert h.sum() == RUNS
    wcsv(DATA / "estimate_counts.csv", [{"from": int(a), "to": int(b), "runs": int(c)} for a, b, c in zip(edges, edges[1:], h)])

    src = SRC % "乱数の種 3590"
    # 図1：1回目の見え方
    fig, ax = plt.subplots(figsize=(8.8, 5)); d = np.arange(0, 31); ax.plot(d, base(d), color=INK, lw=1.6, label="その日の終わりの枚数"); ax.plot(DAYS3, x[0], "o", color=BLUE, ms=8, label="1回目に見えた10枚の番号")
    ax.plot([0, 30], [est[0]] * 2, color=BLUE, ls="--", lw=1.6); ax.text(.3, est[0] + 35, "1回目の見込み %s枚" % format(round_half_up(est[0], 1), ",.1f"), color=BLUE, fontsize=10.5)
    ax.plot([0, 30], [TOTAL] * 2, color=GRAY, lw=1); ax.text(.3, TOTAL + 35, "最後の日の枚数 2,000枚", fontsize=10.5)
    ax.set_xlim(0, 31); ax.set_ylim(0, 2550); ax.set_yticks(range(0, 2001, 500)); ax.set_yticklabels(["0", "500", "1,000", "1,500", "2,000"]); ax.set_xticks([0] + list(DAYS3)); ax.set_xlabel("日"); ax.set_ylabel("札の番号・枚数"); ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=10); ax.set_title("前の日に見た札は、その日までの番号しか出ない"); save(fig, "a3590_first_run.png", src + "。1回目だけの見え方")

    # 図2：見込みの分布
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); ax.bar(edges[:-1], 100 * h / RUNS, 50, align="edge", color=LIGHT, edgecolor="white", lw=.6); top = 100 * h.max() / RUNS
    ax.axvline(TOTAL, color=INK, lw=1.5); ax.text(TOTAL + 12, top * 1.1, "最後の日\n2,000枚", fontsize=10, va="top"); ax.axvline(est.mean(), color=BLUE, lw=2); ax.text(est.mean() - 12, top * 1.1, "見込みの平均\n%s枚" % format(round_half_up(est.mean(), 1), ",.1f"), color=BLUE, ha="right", fontsize=10, va="top")
    ax.set_ylim(0, top * 1.16); ax.set_xlim(500, 2250); ax.set_xlabel("最大から直した見込み（枚）"); ax.set_ylabel("回の割合（%、50枚きざみ）"); ax.set_title("%s%%の回で、最後の日の枚数に届かない" % r2(M["not_reach_pct"][0])); save(fig, "a3590_estimates.png", src + "。100,000回"); out["estimate_mean"] = float(est.mean()); out["first_run_estimate"] = float(est[0])

    # 図3：置き方を変える
    pick = [(rows[0]["name"], M["less_pct"], M["less_by_sum_pct"], dict(color=BLUE))] + [(q["name"].replace("、端数は切り捨て", ""), q["less_pct"], q["less_by_sum_pct"], dict(color=GRAY)) for q in rows[1:]]
    pick += [("最後の日に10枚まとめて", out["all_on_last_day"]["less_pct"], 0., dict(color=GRAY)), ("増え方が分かっていて番号を直す", [-v for v in M["fixed_more_pct"]], 0., dict(color="white", edgecolor=BLUE, lw=1.6))]
    fig, ax = plt.subplots(figsize=(9.2, 6.3)); yy = np.arange(len(pick))[::-1]
    for i, (name, q, rule, st) in zip(yy, pick):
        ax.barh(i, q[0], .62, **st); ax.text(max(q[0], rule) + .5, i, (r2(q[0]) + "%" if q[0] >= 0 else r2(-q[0]) + "%多い"), va="center", fontsize=10)
        ax.plot([rule] * 2, [i - .38, i + .38], color=INK, ls=":", lw=1.8, label="計算の値" if i == yy[0] else None)
    ax.set_yticks(yy); ax.set_yticklabels([p[0] for p in pick], fontsize=10); ax.set_xlim(-.6, 32); ax.axvline(0, color=INK, lw=.8); ax.set_xlabel("最後の日の枚数より少ない分（%、100,000回の平均）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("少なく出る分は、増え方と見る日で動く"); save(fig, "a3590_settings.png", src + "。最大から直した見込み")
    finish(out, "a3590_main.json")


if __name__ == "__main__":
    main()
