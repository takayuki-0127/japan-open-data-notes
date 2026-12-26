"""3779 10月の1日に9時・12時・15時の3回だけ見て日の当たる時間を見込むと、2時間以上ずれる場所は何%か（植木の日当たり）

見込み＝日なただった回数÷3×太陽が3度より上の時間。共通の場（種3777）の300の庭×192か所で、数えた時間と比べる。
"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空の庭（記事3779）。乱数の種3777"
MODES = {"北緯30度": dict(lat=30.0), "北緯40度": dict(lat=40.0), "塀なし": dict(wall=0.0), "家の高さ5〜9m": dict(height=(5.0, 9.0)),
         "家を2m遠くに": dict(gap=(3.0, 6.0)), "4つの側の全部に家": dict(four=True), "地面で調べる": dict(pot=0.0),
         "高さ60cmで調べる": dict(pot=0.6), "太陽が10度より上だけ": dict(low=10.0)}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
FINE = {"10分": dict(step=10.0), "2.5分": dict(step=2.5), "1.25分": dict(step=1.25), "場所を25cmおき": dict(grid=0.25)}
SUNKEYS = ("step", "grid", "pot", "lat", "low")
EPS = 1e-9


def wcsv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def look(day=OCT, clocks=(9, 12, 15), seed=FIELD_SEED, **m):
    """（見込み、数えた時間、日の出ている時間、日なただった回数）。どれも [庭, y, x]"""
    s = {k: m.pop(k) for k in list(m) if k in SUNKEYS}
    yard = field_yards(seed, **m); xs, ys = places(s.get("grid", GRID)); step, lat = s.get("step", STEP), s.get("lat", LAT)
    true = sun_hours(yard, day, **s)[:, 0]
    long = len(sun_day(day, step, lat, s.get("low", LOW))[0]) * step / 60
    seen = np.stack([(~shaded(q, xs, ys, sun_at(day, clocks, lat), s.get("pot", POT)).any(0)).sum(-1) for q in yard])
    return seen / len(clocks) * long, true, long, seen


def summary(est, true, line=2.0):
    e = est - true; ax = (1, 2)
    return dict(off_pct=mean_band(100 * (np.abs(e) >= line - EPS).mean(ax)), over_pct=float(100 * (e >= line - EPS).mean()), under_pct=float(100 * (e <= -line + EPS).mean()),
                size_h=mean_band(np.abs(e).mean(ax)), lean_h=mean_band(e.mean(ax)))


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    est, true, long, seen = look(); e = est - true
    out["main"] = dict(daylight_h=long, true_mean_h=float(true.mean()), estimate_mean_h=float(est.mean()), **summary(est, true),
                       yards_10_50_90=[float(q_inv(100 * (np.abs(e) >= 2 - EPS).mean((1, 2)), q)) for q in (.1, .5, .9)])
    print(out["main"])
    out["lines"] = {f"{L:g}時間以上": float(100 * (np.abs(e) >= L - EPS).mean()) for L in (1, 2, 3)}

    # 日なただった回数ごと
    tab = []
    for k in range(4):
        w = seen == k; t = true[w]; d = e[w]
        tab.append(dict(times=k, share_pct=float(100 * w.mean()), estimate_h=k * long / 3, true_10=float(q_inv(t, .1)), true_50=float(q_inv(t, .5)), true_90=float(q_inv(t, .9)),
                        true_mean=float(t.mean()), off_pct=float(100 * (np.abs(d) >= 2 - EPS).mean()), over_pct=float(100 * (d >= 2 - EPS).mean()), under_pct=float(100 * (d <= -2 + EPS).mean()),
                        full_day_pct=float(100 * (t >= long - EPS).mean())))
    out["by_times_seen"] = tab
    wcsv(RES / "by_times_seen.csv", ["日なただった回数", "場所の割合（%）", "見込み（時間）", "数えた時間の10%点", "数えた時間の50%点", "数えた時間の90%点", "数えた時間の平均", "2時間以上ずれる（%）", "2時間以上多く見る（%）", "2時間以上少なく見る（%）", "1日中日なた（%）"],
         [[t["times"]] + [f"{v:.6f}" for k, v in t.items() if k != "times"] for t in tab])

    # 9時より前・9〜15時・15時より後に分けた、日なたの割合
    clock, sun = sun_day(OCT); xs, ys = places(); part = np.digitize(clock, [9, 15]); lit = np.zeros((RUNS, 3))
    for r, q in enumerate(field_yards()):
        up = (~shaded(q, xs, ys, sun).any(0)).mean((0, 1)); lit[r] = [up[part == p].sum() * STEP / 60 for p in range(3)]
    span = np.array([(part == p).sum() * STEP / 60 for p in range(3)]); rate = seen.mean((1, 2)) / 3
    out["parts_of_day"] = dict(names=["9時より前", "9〜15時", "15時より後"], span_h=span.tolist(), lit_h=lit.mean(0).tolist(), lit_pct=(100 * lit.mean(0) / span).tolist(), look_pct=float(100 * rate.mean()),
                               extra_h_inside=mean_band(rate * span[1] - lit[:, 1]), extra_h_outside=mean_band(rate * (span[0] + span[2]) - lit[:, 0] - lit[:, 2]))
    out["looks_lit_pct"] = {f"{c}時": float(100 * np.mean([(~shaded(q, xs, ys, sun_at(OCT, np.array([c]))).any(0)).mean() for q in field_yards()])) for c in (9, 12, 15)}
    print(out["parts_of_day"], out["looks_lit_pct"])

    # 見る時刻・見る日
    rows = []
    for n, c in (("9・12・15時（主）", (9, 12, 15)), ("8・12・16時", (8, 12, 16)), ("10・12・14時", (10, 12, 14)), ("9・15時", (9, 15)), ("8・10・12・14・16時", (8, 10, 12, 14, 16)), ("7時半から1時間おき10回", tuple(np.arange(7.5, 17)))):
        a, b, _, _ = look(clocks=c); rows.append(("見る時刻", n, summary(a, b)))
    for n, d in (("10月15日（主）", OCT), ("冬のいちばん短い日", WINTER), ("4月15日", APR), ("夏のいちばん長い日", SUMMER), ("春分ごろ（80日目）", 80)):
        a, b, _, _ = look(day=d); rows.append(("見る日", n, summary(a, b)))
    out["clocks_and_days"] = [dict(kind=k, setting=n, **v) for k, n, v in rows]
    wcsv(RES / "clocks_and_days.csv", ["変えた物", "置き方", "2時間以上ずれる（%）", "2時間以上多く見る（%）", "2時間以上少なく見る（%）", "ずれの大きさの平均（時間）", "ずれの平均（多く見るとプラス、時間）"],
         [[k, n] + [f"{x:.6f}" for x in (v["off_pct"][0], v["over_pct"], v["under_pct"], v["size_h"][0], v["lean_h"][0])] for k, n, v in rows])

    # 決まり・作り直し・刻み
    sets = [("共通の場", "主", out["main"])]
    for kind, items in (("決まりを1つ変える", MODES.items()), ("作り直し", [(f"場の種{s}", dict(seed=s)) for s in REMAKE]), ("刻みを変える", FINE.items())):
        for n, m in items:
            a, b, _, _ = look(**m); sets.append((n, kind, summary(a, b))); print(n, sets[-1][2]["off_pct"][0], flush=True)
    out["settings"] = [dict(setting=n, kind=k, off_pct=v["off_pct"][0], size_h=v["size_h"][0], lean_h=v["lean_h"][0], over_pct=v["over_pct"], under_pct=v["under_pct"]) for n, k, v in sets]
    wcsv(RES / "settings.csv", ["置き方", "種類", "2時間以上ずれる（%）", "ずれの大きさの平均（時間）", "ずれの平均（多く見るとプラス、時間）", "2時間以上多く見る（%）", "2時間以上少なく見る（%）"],
         [[n, k] + [f"{x:.6f}" for x in (v["off_pct"][0], v["size_h"][0], v["lean_h"][0], v["over_pct"], v["under_pct"])] for n, k, v in sets])
    rem = [s for s in out["settings"] if s["kind"] == "作り直し"]
    out["remake_range"] = {k: [min(s[k] for s in rem), max(s[k] for s in rem)] for k in ("off_pct", "size_h", "lean_h", "over_pct", "under_pct")}
    json.dump(out, open(RES / "a3779_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：回数ごとの見込みと数えた時間
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for t in tab:
        k = t["times"]; ax.plot([k, k], [t["true_10"], t["true_90"]], color=GREEN, lw=9, alpha=.45, solid_capstyle="butt", label="数えた時間の10〜90%点" if k == 0 else None)
        ax.plot(k, t["true_50"], "o", color=GREEN, ms=10, label="数えた時間の50%点" if k == 0 else None)
        ax.plot([k - .28, k + .28], [t["estimate_h"]] * 2, color=INK, ls=":", lw=2.2, label="回数からの見込み" if k == 0 else None)
        ax.text(k + .32, max(1.1, t["true_50"]), f"2時間以上\nずれる\n{round_half_up(t['off_pct'], 1):.1f}%", fontsize=9.5, va="center")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{t['times']}回\n（場所の{round_half_up(t['share_pct'], 1):.1f}%）" for t in tab]); ax.set_xlim(-.5, 3.95); ax.set_ylim(-.2, 12)
    ax.set_xlabel("9時・12時・15時のうち、日なただった回数"); ax.set_ylabel("日の当たる時間（時間）"); ax.set_title("10月15日。3回とも日なたの場所が、いちばん多くずれる"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3779_by_times_seen.png", SRC, y=-0.07)

    # 図2：ずれの散らばり
    edges = (np.arange(-12, 12) + .5) * 4 / 7; edges -= EPS * np.sign(edges)          # 2時間ちょうどが境目になる幅（7分の4時間）
    c = 100 * np.histogram(e, edges)[0] / e.size; mid = (edges[1:] + edges[:-1]) / 2
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    far = np.abs(mid) > 2
    bars = ax.bar(mid, c, .52, color=GREEN); [b.set_hatch("///") or b.set_edgecolor("white") for b, f in zip(bars, far) if f]
    ax.axvline(0, color=INK, lw=1); ax.set_xlim(-6.2, 6.2); ax.set_xlabel("見込み−数えた時間（時間）。右ほど多く見る"); ax.set_ylabel("場所の割合（%）")
    ax.text(3.1, max(c) * .55, f"2時間以上多く見る\n{round_half_up(out['main']['over_pct'], 2):.2f}%", fontsize=10.5); ax.text(-6, max(c) * .55, f"2時間以上少なく見る\n{round_half_up(out['main']['under_pct'], 2):.2f}%", fontsize=10.5)
    ax.set_title("ずれは、多く見る側へ片寄る（斜線は2時間以上）")
    save(fig, "a3779_off_spread.png", SRC)
    wcsv(DATA / "off_histogram.csv", ["ずれの幅の下の端（時間）", "ずれの幅の上の端（時間）", "場所の割合（%）"], [(f"{a:.4f}", f"{b:.4f}", f"{v:.6f}") for a, b, v in zip(edges, edges[1:], c)])

    # 図3：見る時刻と日
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, kind in zip(axes, ("見る時刻", "見る日")):
        rr = [(n, v) for k, n, v in rows if k == kind][::-1]
        cc = [{"冬のいちばん短い日": BLUE, "夏のいちばん長い日": ORANGE}.get(n, GREEN) for n, _ in rr]
        ax.barh(range(len(rr)), [v["off_pct"][0] for _, v in rr], color=cc, height=.62)
        for i, (_, v) in enumerate(rr): ax.text(v["off_pct"][0] + .8, i, f"{round_half_up(v['off_pct'][0], 2):.2f}%", va="center", fontsize=9.5)
        ax.set_yticks(range(len(rr))); ax.set_yticklabels([n for n, _ in rr], fontsize=9.5); ax.set_xlim(0, 64); ax.set_xlabel("2時間以上ずれる場所（%）"); ax.set_title(f"{kind}を変える", fontsize=12)
    fig.tight_layout(); save(fig, "a3779_clocks_and_days.png", SRC)
    wcsv(DATA / "off_per_yard.csv", ["庭の番号", "2時間以上ずれる（%）", "ずれの平均（時間）"], [(r + 1, f"{100 * (np.abs(e[r]) >= 2 - EPS).mean():.6f}", f"{e[r].mean():.6f}") for r in range(RUNS)])


if __name__ == "__main__":
    main()
