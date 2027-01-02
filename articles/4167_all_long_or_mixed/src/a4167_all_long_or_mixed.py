"""4167 12本とも2mm長い列と、1本ずつ2mm長いか短いかがまざる列とでは、60秒前後のそろい具合はどれだけ違い、まざっても9割以上そろうのは4,094通りのうち何通りか"""
import csv, json, math, random
from common import *

R4 = lambda x: round_half_up(x, 4)
BASE = lengths_for()
pct = lambda v: 100 * float(np.mean(v))
over = lambda v: pct(v >= LINE)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def rms(cycles):
    """式：進み具合のばらつき（周）から、ちょうどの時刻のそろい具合の二乗平均の平方根"""
    w = np.exp(-(2 * np.pi * np.asarray(cycles, float)) ** 2 / 2); n = len(w)
    return R4(math.sqrt((n + w.sum() ** 2 - (w ** 2).sum()) / n ** 2))


def one_by_one(freq, center, half, step, start=None):
    """別の作り：振り子を1つずつ足して、いちばんよいそろい具合を返す"""
    start = start or [0] * len(freq); m = round(half / step); best = 0
    for i in range(-m, m + 1):
        t = center + step * i; x = y = 0
        for f, s in zip(freq, start):
            a = 2 * math.pi * (t - s) * f; x += math.cos(a); y += math.sin(a)
        best = max(best, math.hypot(x, y) / len(freq))
    return best


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


NO = 4167
BITS = (np.arange(4096)[:, None] >> np.arange(12)) & 1          # 1なら長い。左から、いちばん長い振り子
SIGN, LONG = 2 * BITS - 1, BITS.sum(1)
MIX = (LONG > 0) & (LONG < 12)                                  # 全部長い・全部短いを除いた4,094通り
SRC = "出典：作成者が置いた架空の振り子の列（記事4167。全部の組み合わせを数えた）"
SRC_R = "出典：作成者が置いた架空の振り子の列（記事4167。なめらかなぶれは乱数の種 4167）"


def go(mm, shift=0., **k):
    """1本ずつ mm だけ長いか短い4,096通り。shift は全部に足す長さ（mm）"""
    return best_sync(period(BASE + (mm * SIGN + shift) / 1000), **k)


def show(i):
    return "".join("長" if b else "短" for b in BITS[i])


def tell(v):
    m = v[MIX]
    return {"mixed_mean": R4(m.mean()), "mixed_median": R4(np.median(m)), "mixed_low": R4(m.min()), "mixed_high": R4(m.max()), "mixed_over": int((m >= LINE).sum()),
            "mixed_over_pct": R4(over(m)), "all4096_mean": R4(v.mean()), "all4096_over": int((v >= LINE).sum()), "all_long": R4(v[-1]), "all_short": R4(v[0])}


def main():
    out = {"field_check": checked()}
    v, t = go(2); edge = np.abs(np.abs(t - 60) - WINDOW) < 1e-6
    out["main"] = {**tell(v), "all_long_time_s": R4(t[-1]), "all_short_time_s": R4(t[0]), "mixed_total": int(MIX.sum()),
                   "mixed_at_least": {str(x): int((v[MIX] >= x).sum()) for x in (.8, .85, .9, .95)}, "best_time_at_edge_mixed": int(edge[MIX].sum()), "best_time_at_edge_all4096": int(edge.sum())}
    top = sorted(np.flatnonzero(MIX), key=lambda i: -v[i])[:6]
    out["main"]["top6"] = [{"from_longest": show(i), "value": R4(v[i]), "time_s": R4(t[i])} for i in top]
    wcsv(RES / "by_long_count.csv", [{"long": k, "ways": int((LONG == k).sum()), "mean": R4(v[LONG == k].mean()), "low": R4(v[LONG == k].min()), "high": R4(v[LONG == k].max())} for k in range(13)])
    # 1本だけ逆の12通り
    one = [{"odd_one_from_longest": i + 1, "only_one_short": R4(v[4095 - (1 << i)]), "only_one_long": R4(v[1 << i])} for i in range(12)]
    wcsv(RES / "one_reversed.csv", one)
    # ずれの大きさを変える
    size, z = [], scene_rng(NO).standard_normal((20000, 12))
    gap = lambda mm: [R4(60 * (1 / period(L - mm / 1000) - 1 / period(L + mm / 1000))) for L in (BASE[0], BASE[-1])]
    for mm in np.arange(.5, 8.01, .5):
        x, _ = go(mm); s, _ = best_sync(period(BASE + mm / 1000 * z)); g = gap(mm)
        size.append({"mm": float(mm), **tell(x), "smooth_mean": R4(s.mean()), "smooth_over_pct": R4(over(s)), "long_short_gap_laps_longest": g[0], "long_short_gap_laps_shortest": g[1]})
    wcsv(RES / "by_size.csv", size); out["by_size"] = {str(r["mm"]): r for r in size}
    # 決まりを変える
    rule = []
    def add(name, *a, **k):
        x, w = go(*a, **k); rule.append({"case": name, **tell(x), "all_long_time_s": R4(w[-1])})
    add("2mm（主）", 2)
    for h in (.5, 3., 4.): add(f"2mm、見る幅を前後{h}秒に", 2, half=h)
    for s in (.01, .005): add(f"2mm、刻み{s}秒", 2, step=s)
    add("5mm、見る幅を前後4秒に", 5, half=4.); add("5mm、刻み0.01秒", 5, step=.01)
    add("全部1mm長いうえに1mm長いか短いか（0か2mm長い）", 1, 1.); add("比べ：1mm長いか短いか", 1)
    add("全部2mm長いうえに2mm長いか短いか（0か4mm長い）、見る幅を前後4秒に", 2, 2., half=4.)
    wcsv(RES / "by_rule.csv", rule)
    r6 = [best_sync(period(BASE + .002 * scene_rng(NO, r).standard_normal((20000, 12))))[0] for r in range(1, 6)]
    out["smooth_2mm_remake5"] = {"mean": [R4(min(x.mean() for x in r6)), R4(max(x.mean() for x in r6))], "over_pct": [R4(min(map(over, r6))), R4(max(map(over, r6)))]}
    # 別の作り：4,096通りを1つずつ
    F = [[1 / (2 * math.pi * math.sqrt((L + s) / G)) for s in (-.002, .002)] for L in BASE]
    ow = np.array([one_by_one([F[j][i >> j & 1] for j in range(12)], 60, 1.5, .05) for i in range(4096)])
    out["other_way"] = {k: tell(ow)[k] for k in ("mixed_mean", "mixed_over", "all_long")}
    dump(out)

    bins = np.arange(0, 1.0001, .025); h = np.histogram(np.minimum(v[MIX], .99999), bins)[0]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(bins[:-1], h, .025, align="edge", color=BLUE, edgecolor="white", lw=.5, label="長い・短いがまざる4,094通り")
    ax.axvline(v[-1], color=ORANGE, lw=4, label="12本とも2mm長い列"); ax.axvline(LINE, color=INK, ls="--", lw=1.3)
    ax.text(.893, h.max() * .9, "9割の線", ha="right", fontsize=10); ax.annotate("まざって超えるのは2通り", (.9125, 3), (.76, h.max() * .36), arrowprops=dict(arrowstyle="->", color=INK), ha="center")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, h.max() * 1.28); ax.set_xlabel("60秒ごろのそろい具合"); ax.set_ylabel("通り数"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("2mmのずれは、全部同じ向きならそろい、まざるとほとんどそろわない")
    save(fig, "a4167_hist.png", SRC)
    wcsv(DATA / "hist_mixed.csv", [{"from": R4(bins[i]), "to": R4(bins[i + 1]), "ways": int(h[i])} for i in range(len(h))])

    X = [r["mm"] for r in size]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6), sharex=True)
    axes[0].plot(X, [r["mixed_mean"] for r in size], "o-", color=BLUE, lw=2.2, label="長いか短いかの2つだけ（4,094通りの平均）")
    axes[0].plot(X, [r["smooth_mean"] for r in size], "--", color=GRAY, lw=2, label="なめらかに散らばる（標準偏差、2万列の平均）")
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("そろい具合の平均"); axes[0].legend(frameon=False, fontsize=10, loc="lower left")
    b = axes[1].bar(X, [r["mixed_over"] for r in size], .36, color=BLUE)
    for q, r in zip(b, size): axes[1].text(q.get_x() + .18, r["mixed_over"] + 60, f"{r['mixed_over']:,}", ha="center", fontsize=9)
    axes[1].set_ylim(0, 4600); axes[1].set_ylabel("9割以上そろう通り数"); axes[1].set_xlabel("1本ごとのずれの大きさ（mm）"); axes[1].set_xticks(range(0, 9))
    fig.suptitle("まざる列は2mmほどでそろわなくなり、5mmでいったん戻る", fontsize=13, y=.95)
    save(fig, "a4167_by_size.png", SRC_R)

    m = [v[LONG == k].mean() for k in range(13)]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.bar(range(13), m, color=[ORANGE] + [BLUE] * 11 + [ORANGE], width=.7)
    for k, x in enumerate(m): ax.text(k, x + .02, f"{round_half_up(x, 2):.2f}", ha="center", fontsize=10)
    ax.set_xticks(range(13)); ax.set_ylim(0, 1.12); ax.set_xlabel("12本のうち2mm長い本数（残りは2mm短い）"); ax.set_ylabel("そろい具合の平均")
    ax.set_title("そろわないのは、長い方と短い方が半分ずつに近い列")
    save(fig, "a4167_by_long_count.png", SRC)


if __name__ == "__main__":
    main()
