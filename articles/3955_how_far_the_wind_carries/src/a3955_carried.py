"""3955 風に乗って動く物が1日に進む道のりのうち、出発点からの離れになるのは、向きのゆれが20度・60度・90度の風で何%ずつなのか？

共通の場（場の種3945）の「向きが1つの風」と風の強さを使う。架空の軽い綿毛が、広い平らな場所の上を、
10分ごとにその時の風の向きと強さのぶんだけ動く。離れ（出発点からまっすぐの長さ）÷道のり を1日ごとに出す。
"""
import csv, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from common import (field, one_way, two_way, speed, add_arrows, mean_ci, field_check, rounded, round_half_up, FIELD_EXPECTED, STRENGTH_SD,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 3955
SS = (20, 60, 90)
SRC = "出典：作成者が置いた架空の場（乱数の種 3945）。記事3955"
REDO = [NO * 100 + j for j in range(1, 6)]
MORE = [NO * 100 + j for j in range(11, 16)]
r4 = lambda v: round_half_up(v, 4)


def av(x, times=100.0):
    m, e = mean_ci(np.asarray(x, dtype=float) * times)
    return {"mean": r4(m), "pm": r4(e)}


def rate(f, sd, strength_sd=STRENGTH_SD, reads=None):
    """離れ÷道のり（0〜1）。強さで重みを付けた矢印の長さと同じ"""
    return add_arrows(one_way(f, sd)[:, :reads], speed(f, sd=strength_sd)[:, :reads])[1]


def long_run(sd):
    """強さが一定で、とても長く続けたときの割合（%）"""
    return 100 * math.exp(-math.radians(sd) ** 2 / 2)


def by_hand(a, v):
    """1歩ずつ足す別の作り（照らし合わせ用）"""
    out = []
    for A, V in zip(a.tolist(), v.tolist()):
        x = y = way = 0.0
        for d, s in zip(A, V):
            x -= s * math.sin(math.radians(d)); y -= s * math.cos(math.radians(d)); way += s
        out.append(math.hypot(x, y) / way)
    return np.array(out)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = field(); v = speed(f); way = v.sum(1)

    out["main"], keep = [], {}
    for s in (10, 20, 40, 60, 75, 90, 120):
        x = rate(f, s); keep[s] = x
        q = lambda p: r4(100 * np.quantile(x, p, method="inverted_cdf"))
        out["main"].append({"wobble": s, "rate": av(x), "q10": q(.1), "q50": q(.5), "q90": q(.9), "pooled": r4(100 * (x * way).sum() / way.sum()),
                            "below_half_pct": av(x < .5), "formula_long_run": r4(long_run(s))})
    out["check_by_hand_max_diff"] = float(max(np.abs(by_hand(one_way(f, s)[:300], v[:300]) - keep[s][:300]).max() for s in SS))
    R = np.array([[100 * rate(g, s).mean() for s in SS] for g in (field(z) for z in REDO)])
    out["remake5"] = [{"wobble": s, "min": r4(R[:, i].min()), "max": r4(R[:, i].max())} for i, s in enumerate(SS)]
    B = [[rate(g, s) for s in SS] for g in (field(z) for z in MORE)]
    out["days_100000"] = [{"wobble": s, "rate": av(np.concatenate([b[i] for b in B]))} for i, s in enumerate(SS)]
    del B
    print("main", round(time.time() - t0, 1), flush=True)

    # ---- 決まりを1つずつ変える ----
    S = []
    add = lambda name, xs: S.append({"setting": name, "rate": [av(x) for x in xs]})
    add("主な置き方", [keep[s] for s in SS])
    for k, nm in ((30, "30分で薄れる"), (60, "1時間で薄れる"), (360, "6時間で薄れる"), (720, "12時間で薄れる")):
        g = field(keep=k); add(nm, [rate(g, s) for s in SS])
    add("強さ一定", [rate(f, s, 0) for s in SS]); add("強さのゆれ0.8", [rate(f, s, .8) for s in SS])
    for st, d in ((5, 20000), (2, 5000)):
        g = field(step=st, days=d); add(f"{st}分ごとに動く", [rate(g, s) for s in SS])
    out["settings"] = S
    out["hours"] = [{"hours": h, "rate": [av(rate(f, s, reads=h * 6)) for s in SS]} for h in (1, 2, 3, 6, 9, 12, 15, 18, 21, 24)]
    out["two_way"] = [{"turn": t, "day_times": d, "rate": av(add_arrows(two_way(f, t), speed(f, d))[1])} for t in (90, 120, 150) for d in (1, 2)]

    # ---- 図1の日：3つのゆれの割合が、どれも平均に近い日 ----
    day = int(np.argmin(sum(np.abs(keep[s] - keep[s].mean()) / keep[s].std() for s in SS)))
    paths = {}
    for s in SS:
        t = np.deg2rad(one_way(f, s)[day]); paths[s] = np.c_[np.r_[0, -(v[day] * np.sin(t)).cumsum()], np.r_[0, -(v[day] * np.cos(t)).cumsum()]]
    out["day_in_figure"] = {"day": day + 1, "way": r4(way[day]), "rate_pct": [r4(100 * keep[s][day]) for s in SS],
                            "apart": [r4(np.hypot(*paths[s][-1])) for s in SS]}
    (RES / "a3955_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    def wcsv(path, head, body):
        with open(path, "w", encoding="utf-8", newline="") as fp:
            q = csv.writer(fp, lineterminator="\n"); q.writerow(head); q.writerows(body)
    H = [f"wobble{s}_{k}" for s in SS for k in ("pct", "pm")]; flat = lambda r: [t[k] for t in r["rate"] for k in ("mean", "pm")]
    wcsv(RES / "settings.csv", ["setting"] + H, [[r["setting"]] + flat(r) for r in S])
    wcsv(RES / "hours.csv", ["hours"] + H, [[r["hours"]] + flat(r) for r in out["hours"]])
    wcsv(RES / "wobble.csv", ["wobble_deg", "rate_pct", "rate_pm", "q10", "q50", "q90", "pooled_pct", "formula_long_run_pct"],
         [[r["wobble"], r["rate"]["mean"], r["rate"]["pm"], r["q10"], r["q50"], r["q90"], r["pooled"], r["formula_long_run"]] for r in out["main"]])
    wcsv(DATA / "day_in_figure.csv", ["minute"] + [f"{c}_wobble{s}" for s in SS for c in ("east", "north")],
         [[i * 10] + [f"{paths[s][i, j]:.4f}" for s in SS for j in (0, 1)] for i in range(145)])

    # ---- 図1：1日の動き ----
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.6))
    P = np.concatenate([paths[s] for s in SS]); c = (P.max(0) + P.min(0)) / 2; r = (P.max(0) - P.min(0)).max() / 2 * 1.12
    for ax, s in zip(axs, SS):
        p = paths[s]; ax.plot(p[:, 0], p[:, 1], color=LIGHT, lw=2.2, label="通った道"); ax.plot([0, p[-1, 0]], [0, p[-1, 1]], "--", color=BLUE, lw=1.8, label="離れ")
        ax.plot(0, 0, "o", color=INK, ms=7, label="出発点"); ax.plot(*p[-1], "s", color=BLUE, ms=7, label="24時間後")
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_aspect("equal"); ax.tick_params(labelsize=9)
        ax.set_title(f"ゆれ{s}度：離れは道のりの{round_half_up(100 * keep[s][day], 0):.0f}%", fontsize=11.5); ax.set_xlabel("東へ →")
    axs[0].set_ylabel("北へ →"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.03))
    fig.suptitle("同じ日の同じ強さの風でも、向きのゆれが大きいほど離れない", y=1.0); fig.tight_layout(rect=(0, .04, 1, 1))
    save(fig, "a3955_one_day.png", SRC + "。3つの割合がどれも平均に近い日を選んだ。軸の1は、強さ1の風が10分に運ぶ長さ", y=-.05)

    # ---- 図2：ゆれの大きさ ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); X = [r["wobble"] for r in out["main"]]; Y = np.array([r["rate"]["mean"] for r in out["main"]])
    ax.vlines(X, [r["q10"] for r in out["main"]], [r["q90"] for r in out["main"]], color=LIGHT, lw=9, label="日ごとの10%点〜90%点")
    ax.plot(X, Y, "o-", color=BLUE, label="数えた1日の平均")
    g = np.linspace(0, 125, 200); ax.plot(g, [long_run(s) for s in g], ":", color=INK, label="長く続けたときの式（強さ一定）")
    for s, y in zip(X, Y):
        if s in SS: ax.text(s + 2.5, y + 2, f"{round_half_up(y, 0):.0f}%", fontsize=10.5)
    ax.set_xlim(0, 125); ax.set_ylim(0, 105); ax.set_xlabel("向きのゆれ（標準偏差、度）"); ax.set_ylabel("離れ÷道のり（%）"); ax.legend(frameon=False, loc="lower left")
    ax.set_title("ゆれが大きいほど、進んだ道のりが離れになりにくい")
    save(fig, "a3955_by_wobble.png", SRC + "。2万日")

    # ---- 図3：動く時間 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); X = [r["hours"] for r in out["hours"]]
    for i, (s, ls, mk) in enumerate(zip(SS, ("-", "--", "-."), ("o", "s", "^"))):
        ax.plot(X, [r["rate"][i]["mean"] for r in out["hours"]], ls=ls, marker=mk, ms=5, color=BLUE, label=f"ゆれ{s}度")
        ax.axhline(long_run(s), color=INK, ls=":", lw=1, label="長く続けたときの式（強さ一定）" if i == 2 else None)
    ax.set_xlim(0, 25); ax.set_ylim(0, 105); ax.set_xticks(range(0, 25, 3)); ax.set_xlabel("動き始めてからの時間"); ax.set_ylabel("離れ÷道のり（%）")
    ax.legend(frameon=False, loc="lower left", fontsize=9.5, ncol=2, bbox_to_anchor=(0, .0)); ax.set_title("長く動くほど割合は下がるが、24時間では式の値まで下がらない")
    save(fig, "a3955_by_hours.png", SRC + "。2万日の平均")

    # ---- 図4：続きやすさ ----
    fig, ax = plt.subplots(figsize=(8, 4.3)); pick = {"30分で薄れる": "30分", "1時間で薄れる": "1時間", "主な置き方": "2時間\n（主な置き方）", "6時間で薄れる": "6時間", "12時間で薄れる": "12時間"}
    q = np.arange(5); D = {r["setting"]: r for r in S}
    for i, (s, ls, mk) in enumerate(zip(SS, ("-", "--", "-."), ("o", "s", "^"))):
        y = [D[k]["rate"][i]["mean"] for k in pick]; ax.plot(q, y, ls=ls, marker=mk, color=BLUE, label=f"ゆれ{s}度")
        for j, t in enumerate(y): ax.text(j, t + 2.5, f"{round_half_up(t, 0):.0f}%", ha="center", fontsize=9.5)
    ax.set_xticks(q); ax.set_xticklabels(pick.values()); ax.set_ylim(0, 108); ax.set_xlim(-.4, 4.4); ax.set_xlabel("前の向きに似なくなる時間"); ax.set_ylabel("離れ÷道のり（%）")
    ax.legend(frameon=False, loc="lower right", ncol=3, fontsize=9.5); ax.set_title("同じゆれでも、向きが続く風ほど遠くへ離れる")
    save(fig, "a3955_by_lasting.png", SRC + "。2万日の平均", y=-.07)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
