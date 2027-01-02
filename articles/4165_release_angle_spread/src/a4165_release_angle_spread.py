"""4165 放すときの振れの角度が、20度のまわりで標準偏差2度・5度ばらつくと、60秒のそろい具合は平均いくつずつになり、9割以上そろう列は何%ずつか"""
import csv, json, math, random
from common import *
from near_formula import near_over_pct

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


NO, N, HALF = 4165, 20000, 3.0
SRC = "出典：作成者が置いた架空の振り子の列（記事4165。乱数の種 4165）"


def go(z, angle, sd, **k):
    """角度の真ん中 angle 度、ばらつき sd 度の列の、60秒の値と、その時刻"""
    return best_sync(period(BASE, np.maximum(angle + sd * z, .1)), **{"half": HALF, **k})


def same_mm(angle, sd):
    """式：角度のばらつき sd 度は、長さのぶれ何mmにあたるか（長い振り子と短い振り子）"""
    a, s = np.deg2rad(angle), np.deg2rad(sd)
    return [R4(2 * L * (2 * a / 16 + 44 * a ** 3 / 3072) / (1 + a ** 2 / 16 + 11 * a ** 4 / 3072) * s * 1000) for L in (BASE[0], BASE[-1])]


def main():
    out = {"field_check": checked()}
    Z = [scene_rng(NO, r).standard_normal((N, 12)) for r in range(6)]
    z = Z[0]
    rows, keep = [], {}
    for a in (10, 20, 30):
        for s in (0, 1, 2, 5):
            v, t = go(z, a, s); keep[a, s] = v
            p = float((v >= LINE).mean())
            c = 60 / period(BASE) * 2 * np.deg2rad(a) * np.deg2rad(s) / 16
            rows.append({"angle_deg": a, "sd_deg": s, "mean": R4(v.mean()), "over_pct": R4(100 * p), "over_half_width_pct": R4(100 * half_range(p, N)),
                         "over_count": int((v >= LINE).sum()), "p10": R4(np.quantile(v, .1)), "p90": R4(np.quantile(v, .9)), "best_time_s": R4(t.mean()),
                         "formula_rms_60s": rms(c)})
    wcsv(RES / "by_angle.csv", rows)
    near = []                                   # 近い式の見込みと、線を変えた値
    for (a, s), v in keep.items():
        if s:
            b = np.deg2rad(a); c = COUNTS * np.deg2rad(s) * (b / 8 + 44 * b ** 3 / 3072) / (1 + b ** 2 / 16 + 11 * b ** 4 / 3072)
            near += [{"angle_deg": a, "sd_deg": s, "line": l, "near_exact_60s_pct": R4(near_over_pct(c, COUNTS, l, False)), "near_window_pct": R4(near_over_pct(c, COUNTS, l)), "counted_window_pct": R4(pct(v >= l))} for l in (.8, .9, .95)]
    wcsv(RES / "near_formula.csv", near)
    out["main"] = {f"20deg_sd{s}": next(r for r in rows if r["angle_deg"] == 20 and r["sd_deg"] == s) for s in (2, 5)}
    again = {}
    for a, s in ((20, 2), (20, 5), (10, 2), (30, 2), (10, 5)):
        q = [go(x, a, s)[0] for x in Z[1:]]
        again[f"{a}deg_sd{s}"] = {"mean_low": R4(min(x.mean() for x in q)), "mean_high": R4(max(x.mean() for x in q)),
                                  "over_low_pct": R4(min(map(over, q))), "over_high_pct": R4(max(map(over, q)))}
    out["remake5"] = again
    g = np.random.default_rng([NO, 9]); big = {}
    for s in (2, 5):
        q = np.array([[(v := go(g.standard_normal((N, 12)), 20, s)[0]).mean(), over(v)] for _ in range(10)]).mean(0)
        big[f"20deg_sd{s}"] = {"rows": 10 * N, "mean": R4(q[0]), "over_pct": R4(q[1])}
    out["more_rows"] = big
    # ばらつきを0.5度ずつ変える
    S = np.arange(0, 5.01, .5); curve = {a: [over(go(z, a, s)[0]) for s in S] for a in (10, 20, 30)}
    wcsv(DATA / "by_spread.csv", [{"sd_deg": float(s), **{f"over_pct_{a}deg": R4(curve[a][i]) for a in curve}} for i, s in enumerate(S)])
    # 決まりを変える
    rule = []
    def add(name, a, s, **k):
        v, t = go(k.pop("z", z), a, s, **k); rule.append({"case": name, "mean": R4(v.mean()), "over_pct": R4(over(v)), "best_time_s": R4(t.mean())})
    add("20度±2度（主）", 20, 2)
    for a in (10, 20, 30): add(f"{a}度、角度の1割ずつばらつく", a, a / 10)
    for h in (1.5, 4.0): add(f"20度±2度、見る幅を前後{h}秒に", 20, 2, half=h); add(f"30度±2度、見る幅を前後{h}秒に", 30, 2, half=h)
    add("20度±2度、刻み0.01秒（4,000列）", 20, 2, z=z[:4000], step=.01); add("20度±2度、刻み0.02秒（4,000列）", 20, 2, z=z[:4000])
    u = scene_rng(NO).uniform(-3 ** .5, 3 ** .5, (N, 12)); add("20度±2度、ばらつきの形を平らに", 20, 2, z=u)
    v, t = best_sync(period(BASE + .001 * z)); rule.append({"case": "比べ：長さだけ1mmぶれる", "mean": R4(v.mean()), "over_pct": R4(over(v)), "best_time_s": R4(t.mean())})
    # 端から順に角度が大きくなる放し方（計算1回で決まる）
    for name, q in (("長い振り子18度から短い振り子22度へ順に", np.linspace(18, 22, 12)), ("長い振り子22度から短い振り子18度へ順に", np.linspace(22, 18, 12))):
        v, t = best_sync(period(BASE, q), half=HALF); rule.append({"case": name, "mean": R4(v[0]), "over_pct": "", "best_time_s": R4(t[0])})
    out["slope_sd_deg"] = R4(np.linspace(18, 22, 12).std())
    wcsv(RES / "by_rule.csv", rule)
    out["same_as_length_mm"] = {f"{a}deg_sd2_long_short": same_mm(a, 2) for a in (10, 20, 30)}
    out["slower_pct"] = {f"{a}deg": R4(100 * (period(1., a) / period(1.) - 1)) for a in (10, 20, 30)}
    # 別の作り
    r = random.Random(NO); ow = {}
    for a, s in ((20, 2), (20, 5)):
        v = []
        for _ in range(1000):
            f = []
            for L in BASE:
                q = math.radians(max(.1, r.gauss(a, s))); f.append(1 / (2 * math.pi * math.sqrt(L / G) * (1 + q * q / 16 + 11 * q ** 4 / 3072)))
            v.append(one_by_one(f, 60, 3, .05))
        ow[f"{a}deg_sd{s}"] = {"rows": 1000, "mean": R4(np.mean(v)), "over_pct": R4(over(np.array(v)))}
    out["other_way"] = ow
    dump(out)

    # 図1 列ごとの値の散らばり
    bins = np.arange(0, 1.0001, .025); hist = []
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True, sharey=True)
    for ax, s in zip(axes, (2, 5)):
        v = keep[20, s]; h = np.histogram(np.minimum(v, .99999), bins)[0] / N * 100; hist.append(h)
        ax.bar(bins[:-1], h, .025, align="edge", color=BROWN, edgecolor="white", lw=.5); ax.axvline(LINE, color=INK, ls="--", lw=1.3)
        ax.set_ylabel("列の割合（%）"); ax.text(.02, .86, f"20度のまわりで標準偏差{s}度", transform=ax.transAxes, fontsize=12)
        ax.text(.02, .70, f"平均{round_half_up(v.mean(), 3)}、9割以上は{round_half_up(over(v), 1)}%", transform=ax.transAxes)
    axes[0].text(.89, 24.5, "9割の線", ha="right", va="top", fontsize=10)
    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 25); axes[1].set_xlabel("60秒ごろのそろい具合（1なら全部そろう）")
    fig.suptitle("角度が2度ばらつく列は約4割、5度では約0.1%が9割の線を超える", fontsize=13, y=.96)
    save(fig, "a4165_hist.png", SRC)
    wcsv(DATA / "hist.csv", [{"from": R4(bins[i]), "to": R4(bins[i + 1]), "sd2_pct": R4(hist[0][i]), "sd5_pct": R4(hist[1][i])} for i in range(len(bins) - 1)])

    # 図2 ばらつきの大きさと、9割以上の割合
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for a, st, x, y, ha in ((10, "o:", 4.05, 52, "left"), (20, "s-", 2.15, 46, "left"), (30, "^--", .72, 46, "right")):
        ax.plot(S, curve[a], st, color=BROWN, lw=2, ms=6); ax.text(x, y, f"{a}度で放す", color=INK, ha=ha)
    ax.set_xlim(0, 5.1); ax.set_ylim(0, 104); ax.set_xlabel("角度のばらつき（標準偏差、度）"); ax.set_ylabel("9割以上そろう列（%）")
    ax.set_title("同じばらつきでも、大きく振る列ほどそろわない")
    save(fig, "a4165_by_spread.png", SRC)

    # 図3 1列の、55〜65秒のそろい具合
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True, sharey=True); T = 55 + .02 * np.arange(501); pick = {}
    for ax, s in zip(axes, (2, 5)):
        v = keep[20, s]; k = int(np.abs(v[:200] - v.mean()).argmin()); pick[s] = {"row": k + 1, "value": R4(v[k])}
        ax.plot(T, sync_table(period(BASE, 20.), 55, .02, 501)[0], color=GREEN, lw=1.6, label="全部ちょうど20度")
        ax.plot(T, sync_table(period(BASE, np.maximum(20 + s * z[k:k + 1], .1)), 55, .02, 501)[0], color=BROWN, lw=2.2, label=f"標準偏差{s}度ばらつく1列")
        ax.axhline(LINE, color=INK, ls="--", lw=1); ax.axvline(60, ymax=.78, color=GRAY, lw=1); ax.set_ylabel("そろい具合"); ax.legend(frameon=False, loc="upper left", fontsize=10, ncol=2)
    axes[1].set_ylim(0, 1.35); axes[1].set_yticks([0, .5, 1]); axes[1].set_xlim(55, 65); axes[1].set_xlabel("放してからの時間（秒）")
    fig.suptitle("角度がばらつくほど、60秒ごろの山は低くなる", fontsize=13, y=.96)
    fig.text(.99, -.02, "始めの200列のうち、60秒ごろの値が平均にいちばん近い列", fontsize=8.5, ha="right", va="top")
    save(fig, "a4165_example.png", SRC)
    out["example"] = {f"sd{s}": p for s, p in pick.items()}; dump(out)


if __name__ == "__main__":
    main()
