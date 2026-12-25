"""記事3667：列の長さを1回だけ測る"""
import csv, json, resource, time
import common
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3657）"
SEEDS = [365701, 365702, 365703, 365704, 365705]
# 確かめの置き方：名前、歩き方で変える値、広がり方で変える値、刻み（秒）
PLACES = [("先読みなし", dict(ahead=0.0), {}, .1), ("気づくまで0.3秒", dict(notice=0.3), {}, .1), ("広がり方の平均1.2秒", {}, dict(mean=1.2), .1),
          ("止まるときの間1.0m", dict(stand=1.0), {}, .1), ("ゆるめる時間0.5秒", dict(down=0.5), {}, .1), ("速める時間0.8秒", dict(up=0.8), {}, .1),
          ("毎秒0.2mより遅いと「止まる」", dict(stop_speed=0.2), {}, .1), ("広がり方の人ごとの差なし", {}, dict(sd=0.0), .1), ("刻み0.05秒", {}, {}, .05)]
MAIN = ("場のまま（主）", {}, {}, .1)
OUT = {}


def pack(t):
    """値・幅の下・幅の上を並べて残す"""
    return [float(x) for x in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for x in rows:
            w.writerow({k: repr(round(float(v), 6)) if isinstance(v, (float, np.floating)) else v for k, v in x.items()})


def check():
    got = rounded(field_check())
    OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ", got == FIELD_EXPECTED, flush=True)


def finish(name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("%.0f秒 最大%dMB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


def say(x, nd):
    """図の中の数字（四捨五入）"""
    return "%.*f" % (nd, round_half_up(x, nd))


def spread_range(rows):
    """作り直しの、いちばん小さい値といちばん大きい値"""
    return {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in list(rows[0])[1:]}


def err(b):
    """［値・下・上］の並びから、図の幅の線の長さを出す"""
    b = np.array(b); return [b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]]


def run(seed=FIELD_SEED, place=MAIN, stops=STOPS):
    """列の長さ［刻み×列］と、先頭が歩く刻みの表"""
    _, wk, sk, common.DT = place; z, u, sec, y = draw_field(seed); go = lead_plan(u[:, :stops], sec[:, :stops])
    L = walk(limits(z), spreads(y, **sk), go, **wk)["length"]; common.DT = .1
    return L, go


def off(L):
    """列ごとの、平均より1割以上短い・長い刻みの割合（%）"""
    m = L.mean(0); return (L < .9 * m).mean(0) * 100, (L > 1.1 * m).mean(0) * 100


def main():
    t0 = time.time(); check(); L, go = run(); m = L.mean(0); s, l = off(L); low = L < .9 * m; st = ~go; q = (.1, .25, .5, .75, .9)
    OUT["main"] = {"short10_pct": pack(mean_band(s)), "long10_pct": pack(mean_band(l)), "over_mean_pct": pack(mean_band((L > m).mean(0) * 100)), "mean_length": pack(mean_band(m)), "points": {"%d%%点" % round(k * 100): float(np.mean([q_inv(L[:, r], k) for r in range(RUNS)])) for k in q},
                   "short10_runs_min_max": [float(s.min()), float(s.max())], "runs_long_more": int((l > s).sum())}
    OUT["formula_usual_length"] = usual_length()
    OUT["by_cut"] = [{"cut_pct": c, "short_pct": float((L < (1 - c / 100) * m).mean() * 100), "long_pct": float((L > (1 + c / 100) * m).mean() * 100)} for c in (5, 10, 15, 20, 30)]; write_csv(RES / "by_cut.csv", OUT["by_cut"])
    OUT["when"] = {"lead_stopping_share_of_short_pct": float((low & st).sum() / low.sum() * 100), "short_pct_while_lead_stops": float((low & st).sum() / st.sum() * 100), "short_pct_while_lead_walks": float((low & go).sum() / go.sum() * 100), "lead_stopping_share_of_all_pct": float(st.mean() * 100)}
    OUT["three_times"] = []
    for g in (60, 300, 600):
        k = int(steps_of(g)); n = len(L) - 2 * k; a = (L[:n] + L[k:k + n] + L[2 * k:]) / 3; OUT["three_times"].append({"every_sec": g, "short10_pct": float((a < .9 * m).mean() * 100), "long10_pct": float((a > 1.1 * m).mean() * 100)}); del a
    e = np.linspace(.4, 1.2, 41); h = np.histogram(L / m, e)[0] / L.size * 100; OUT["ratio_min_max"] = [float((L / m).min()), float((L / m).max())]
    write_csv(DATA / "ratio_to_mean.csv", [{"from": round(float(a), 2), "to": round(float(b), 2), "pct": float(v)} for a, b, v in zip(e, e[1:], h)]); write_csv(DATA / "runs_share.csv", [{"run": i + 1, "mean_length": float(m[i]), "short10_pct": float(s[i]), "long10_pct": float(l[i])} for i in range(RUNS)])
    one = L[:, 0].copy(); st0 = st[:, 0].copy(); m0 = float(m[0]); OUT["first_line"] = {"mean": m0, "short10_pct": float(s[0]), "long10_pct": float(l[0])}; write_csv(DATA / "first_line_length.csv", [{"sec": (i + 1) // 10, "length": float(one[i]), "lead_stops": int(st0[i])} for i in range(9, 18000, 10)])
    print("主", rounded({k: v for k, v in OUT["main"].items() if k in ("short10_pct", "long10_pct")}), OUT["when"], OUT["three_times"], round(time.time() - t0), flush=True); del L, low
    N = {}
    for k in (5, 10): a, b = off(run(stops=k)[0]); N[k] = (a, b)
    N[20] = (s, l); OUT["by_stops"] = [{"stops": k, "short10_pct": float(N[k][0].mean()), "long10_pct": float(N[k][1].mean())} for k in (5, 10, 20)]; write_csv(RES / "by_stops.csv", OUT["by_stops"])
    # ---- 置き方 ----
    rows = []
    for p in [MAIN] + PLACES:
        a, b = (s, l) if p is MAIN else off(run(place=p)[0]); x, y = mean_band(a), mean_band(b); rows.append({"setting": p[0], "short10": x[0], "short_low": x[1], "short_high": x[2], "long10": y[0], "long_low": y[1], "long_high": y[2]}); print(rows[-1], flush=True)
    OUT["by_setting"] = rows; write_csv(RES / "by_setting.csv", rows); re = []
    for sd in SEEDS: a, b = off(run(seed=sd)[0]); re.append({"seed": sd, "short10": float(a.mean()), "long10": float(b.mean())})
    OUT["remake"] = {"runs": re, "range": spread_range(re)}; print(OUT["remake"]["range"], round(time.time() - t0), flush=True)
    # ---- 図1：1つ目の列 ----
    fig, ax = plt.subplots(figsize=(10.5, 4.8)); X = np.arange(1, 18001) / 600; k = slice(9, None, 10); ax.plot(X[k], one[k], color=BLUE, lw=1.6, label="列の長さ"); ax.axhline(m0, color=INK, lw=1, label="この列の30分の平均（%sm）" % say(m0, 1)); ax.axhline(.9 * m0, color=INK, lw=1, ls=":", label="平均の0.9倍")
    ax.fill_between(X[k], one[k], .9 * m0, where=one[k] < .9 * m0, color=LIGHT, label="1割以上短い時"); ax.fill_between(X, 0, 2.2, where=st0, color=INK, lw=0, label="先頭が止まっている時")
    ax.set(ylim=(0, 80), xlim=(0, 30), xlabel="歩き始めてからの分", ylabel="列の長さ（m）"); ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, .06), fontsize=10); ax.set_title("1つ目の列の長さ：縮むときは大きく、伸びるときは少し"); save(fig, "a3667_first_line.png", SRC + "。200通りの1つ目の列。40人・先頭は毎秒1.1m")
    # ---- 図2：分布 ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); mid = (e[:-1] + e[1:]) / 2; d = mid < .9; u = mid > 1.1
    ax.bar(mid[d], h[d], .0185, color=BLUE, label="平均より1割以上短い（%s%%）" % say(s.mean(), 1)); ax.bar(mid[~d & ~u], h[~d & ~u], .0185, color=LIGHT, label="平均の1割以内"); ax.bar(mid[u], h[u], .0185, color="w", edgecolor=BLUE, lw=1.5, label="平均より1割以上長い（%s%%）" % say(l.mean(), 1))
    ax.axvline(1, color=INK, lw=1); ax.text(.995, h.max() * 1.03, "平均", ha="right", fontsize=10); ax.set(xlim=(.4, 1.2), ylim=(0, h.max() * 1.12), xlabel="測った長さ÷その列の30分の平均", ylabel="時間の割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("この場で1回だけ測った長さの、平均とのずれ"); save(fig, "a3667_ratio_to_mean.png", SRC + "。40人の列・30分・200通りの全部の刻み")
    # ---- 図3：置き方 ----
    fig, ax = plt.subplots(figsize=(9.6, 5.2)); n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i; c = BLUE if i == 0 else BROWN if i == 1 else GRAY; ax.plot([r["short10"], r["long10"]], [y, y], color=c, lw=1.4, zorder=1); ax.plot(r["short10"], y, "o", color=c, ms=9, zorder=3); ax.plot(r["long10"], y, "o", mfc="w", mec=c, mew=2, ms=9, zorder=3, clip_on=False)
        for v in ("short10", "long10"): ax.annotate(say(r[v], 1), (r[v], y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
    ax.plot([], [], "o", color=INK, ms=8, label="1割以上短い"); ax.plot([], [], "o", mfc="w", mec=INK, mew=2, ms=8, label="1割以上長い"); ax.set(yticks=range(n), yticklabels=[r["setting"] for r in rows][::-1], xlim=(-1, 32), ylim=(-.6, n - .3), xlabel="1回だけ測ったときに当たる割合（%）"); ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.45, -.13)); ax.set_title("短い所は約2割で動きにくく、長い所は置き方で動く")
    save(fig, "a3667_by_setting.png", SRC + "。場のままから1つだけ変えた。40人の列・30分・200通りの平均", y=-.07); finish("a3667_main.json", t0)


if __name__ == "__main__":
    main()
