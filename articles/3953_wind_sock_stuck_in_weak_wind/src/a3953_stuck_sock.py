"""3953 弱い風で吹き流しが止まり、前の向きを指したままになる回が2割・5割・8割の日では、平均の向きが何度ずつ外れるのか？

共通の場（場の種3945）の「向きが1つの風」（ゆれ40度）を使う。1日ごとに、強さの弱い方から2・5・8割の回で吹き流しが止まり、
前の回に指していた向きのままになると置く。止まらない144回の平均の向きと比べる。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import (field, one_way, two_way, gap, add_arrows, mean_ci, field_check, rounded, round_half_up, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, PURPLE, GREEN, GRAY, INK, LIGHT)

NO = 3953
PARTS = (0.2, 0.5, 0.8)
SRC = "出典：作成者が置いた架空の場（乱数の種 3945）。記事3953"
REDO = [NO * 100 + j for j in range(1, 6)]
MORE = [NO * 100 + j for j in range(11, 16)]
r4 = lambda v: round_half_up(v, 4)


def av(x, times=1.0):
    m, e = mean_ci(np.asarray(x, dtype=float) * times)
    return {"mean": r4(m), "pm": r4(e)}


def weak_reads(v, part):
    """1日ごとに、強さの弱い方から part の割合の回を True にする"""
    n = v.shape[1]
    w = np.zeros(v.shape, bool)
    np.put_along_axis(w, np.argsort(v, 1, kind="stable")[:, :int(round(n * part))], True, 1)
    return w


def stuck(a, weak):
    """止まった回を、前の回に指していた向きにする。0:00 の回は弱くても読めると置く"""
    ok = ~weak
    ok[:, 0] = True
    i = np.maximum.accumulate(np.where(ok, np.arange(a.shape[1]), 0), axis=1)
    return np.take_along_axis(a, i, 1)


def stuck_over_night(a, weak):
    """0:00 も止まり、前の日の終わりに指していた向きのままになる作り（始めの日の 0:00 だけは読める）"""
    ok = ~weak.ravel()
    ok[0] = True
    i = np.maximum.accumulate(np.where(ok, np.arange(ok.size), 0))
    return a.ravel()[i].reshape(a.shape)


def errors(a, v, part, swing=0, over_night=False):
    """前の向きのまま足したときの外れと、弱い回を捨てて足したときの外れ（度）"""
    w = weak_reads(v, part)
    b = (a + swing * w) % 360 if swing else a
    m = add_arrows(b)[0]
    s = stuck_over_night(b, w) if over_night else stuck(b, w)
    return np.abs(gap(add_arrows(s)[0], m)), np.abs(gap(add_arrows(b, (~w) * 1.0)[0], m))


def longest(w, step=10):
    """いちばん長く続けて止まった時間（時間）"""
    best = np.zeros(len(w)); cur = np.zeros(len(w))
    for i in range(w.shape[1]):
        cur = np.where(w[:, i], cur + 1, 0)
        best = np.maximum(best, cur)
    return best * step / 60


def by_hand(a, v, part):
    """1日・1回ずつたどる別の作り（照らし合わせ用）"""
    import math
    out = []
    for A, V in zip(a.tolist(), v.tolist()):
        n = len(A); weak = set(sorted(range(n), key=lambda i: V[i])[:int(round(n * part))])
        now = None; pts = []
        for i in range(n):
            if i == 0 or i not in weak: now = A[i]
            pts.append(now)
        d = lambda q: math.degrees(math.atan2(sum(math.sin(math.radians(x)) for x in q), sum(math.cos(math.radians(x)) for x in q)))
        x = abs(d(pts) - d(A)) % 360
        out.append(min(x, 360 - x))
    return np.array(out)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = field(); a = one_way(f, 40); v = f["strength"]

    # ---- 主な値 ----
    rows, E = [], {}
    for p in PARTS:
        x, y = errors(a, v, p); w = weak_reads(v, p); E[p] = (x, y)
        rows.append({"part": p, "stuck_reads": int(w[0].sum()), "keep_last": av(x), "drop_weak": av(y),
                     "keep_q50": r4(np.quantile(x, .5, method="inverted_cdf")), "keep_q90": r4(np.quantile(x, .9, method="inverted_cdf")),
                     "keep_over20_pct": av(x > 20, 100), "drop_worse_pct": av(y > x, 100), "drop_minus_keep": av(y - x),
                     "longest_hours": av(longest(w))})
    out["main"] = rows
    out["check_by_hand_max_diff"] = float(max(np.abs(by_hand(a[:300], v[:300], p) - E[p][0][:300]).max() for p in PARTS))

    # ---- 作り直し5通りと、別の種の10万日 ----
    def both(seed):
        g = field(seed); b = one_way(g, 40)
        return [errors(b, g["strength"], p) for p in PARTS]
    R = np.array([[[z.mean() for z in e] for e in both(s)] for s in REDO])
    out["remake5"] = [{"part": p, "keep_min": r4(R[:, i, 0].min()), "keep_max": r4(R[:, i, 0].max()),
                       "drop_min": r4(R[:, i, 1].min()), "drop_max": r4(R[:, i, 1].max())} for i, p in enumerate(PARTS)]
    big = [both(s) for s in MORE]
    out["days_100000"] = [{"part": p, "keep_last": av(np.concatenate([b[i][0] for b in big])),
                           "drop_weak": av(np.concatenate([b[i][1] for b in big])),
                           "drop_minus_keep": av(np.concatenate([b[i][1] - b[i][0] for b in big])),
                           "drop_worse_pct": av(np.concatenate([b[i][1] > b[i][0] for b in big]), 100)} for i, p in enumerate(PARTS)]
    del big

    # ---- 読む間隔の刻み ----
    out["steps"] = [{"step_min": 10, "days": 20000, "keep": [r["keep_last"] for r in rows], "drop": [r["drop_weak"] for r in rows]}]
    for st, d in ((5, 20000), (2, 5000), (1, 5000)):
        g = field(days=d, step=st); b = one_way(g, 40); e = [errors(b, g["strength"], p) for p in PARTS]
        out["steps"].append({"step_min": st, "days": d, "keep": [av(x[0]) for x in e], "drop": [av(x[1]) for x in e]})
        del g, b, e
    print("steps", round(time.time() - t0, 1))

    # ---- 弱い時に向きが変わる（いちばん効く決まり） ----
    out["swing"] = []
    for sw in range(0, 91, 15):
        e = [errors(a, v, p, sw) for p in PARTS]
        out["swing"].append({"swing": sw, "keep": [av(x[0]) for x in e], "drop": [av(x[1]) for x in e]})

    # ---- ほかの決まりを1つずつ変える ----
    S = []
    def add(name, b, s, **kw):
        e = [errors(b, s, p, **kw) for p in PARTS]
        S.append({"setting": name, "keep": [av(x[0]) for x in e], "drop": [av(x[1]) for x in e]})
    add("主な置き方", a, v)
    add("弱い回が続かず、ばらばらに来る", a, np.random.default_rng([NO, 1]).standard_normal(v.shape))
    add("ゆれ20度", one_way(f, 20), v)
    add("ゆれ60度", one_way(f, 60), v)
    for k, nm in ((30, "30分で薄れる"), (360, "6時間で薄れる")):
        g = field(keep=k); add(nm, one_way(g, 40), g["strength"])
    add("昼夜で120度替わる風", two_way(f, 120), v)
    add("0:00も止まり、前の日の向きを指す", a, v, over_night=True)
    out["settings"] = S
    x = [errors(a, v, p, over_night=True)[0] for p in PARTS]
    z = [weak_reads(v, p)[:, 0] for p in PARTS]
    out["over_night"] = [{"part": p, "starts_stuck_pct": av(k, 100), "error_starts_stuck": av(e[k]), "error_others": av(e[~k])}
                         for p, e, k in zip(PARTS, x, z)]

    # ---- 図1の日：5割の外れが平均にいちばん近い日（図で北をまたがない、主な向き150〜210度の日から選ぶ） ----
    c = np.where((f["main"] > 150) & (f["main"] < 210) & (a.min(1) > 60) & (a.max(1) < 300))[0]
    e5 = E[.5][0]; day = int(c[np.argmin(np.abs(e5[c] - e5.mean()))])
    w = weak_reads(v, .5)[day]; s = stuck(a[day:day + 1], weak_reads(v[day:day + 1], .5))[0]
    m0, m1 = float(add_arrows(a[day])[0]), float(add_arrows(s)[0])
    out["day_in_figure"] = {"day": day + 1, "mean_all": r4(m0), "mean_stuck": r4(m1), "error": r4(e5[day])}
    (RES / "a3953_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    def wcsv(path, head, body):
        with open(path, "w", encoding="utf-8", newline="") as fp:
            q = csv.writer(fp, lineterminator="\n"); q.writerow(head); q.writerows(body)
    H = [f"{n}_{int(p * 10)}wari_{k}" for n in ("keep", "drop") for p in PARTS for k in ("deg", "pm")]
    flat = lambda r: [t[k] for n in ("keep", "drop") for t in r[n] for k in ("mean", "pm")]
    wcsv(RES / "settings.csv", ["setting"] + H, [[r["setting"]] + flat(r) for r in S])
    wcsv(RES / "steps.csv", ["step_min", "days"] + H, [[r["step_min"], r["days"]] + flat(r) for r in out["steps"]])
    wcsv(RES / "swing.csv", ["swing_deg"] + H, [[r["swing"]] + flat(r) for r in out["swing"]])
    wcsv(DATA / "day_in_figure.csv", ["minute", "wind_deg", "sock_deg", "strength", "stuck"],
         [[i * 10, f"{a[day, i]:.4f}", f"{s[i]:.4f}", f"{np.exp(.4 * v[day, i]):.4f}", int(w[i])] for i in range(144)])

    # ---- 図1：1日の例 ----
    h = np.arange(144) / 6
    fig, (p1, p2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=[2.4, 1])
    p1.plot(h, a[day], "o", ms=4, color=LIGHT, label="その時の風の向き")
    p1.step(h, s, where="post", color=BLUE, lw=1.8, label="吹き流しが指す向き")
    p1.axhline(m0, color=GREEN, lw=2, label=f"止まらない144回の平均（{round_half_up(m0, 1)}度）")
    p1.axhline(m1, color=BLUE, lw=1.6, ls="--", label=f"前の向きのまま足した平均（{round_half_up(m1, 1)}度）")
    lo, hi = a[day].min() - 10, a[day].max() + 10
    p1.set_ylim(lo, hi + (hi - lo) * .42); p1.set_ylabel("風の来る向き（度。東90・南180・西270）", fontsize=9.5)
    p1.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    p1.set_title(f"弱い5割の回で止まる1日：平均は{round_half_up(e5[day], 1)}度外れた")
    g = np.exp(.4 * v[day])
    p2.bar(h, np.where(w, g, 0), width=.15, color=GRAY, align="edge", label="止まった回（弱い方から72回）")
    p2.bar(h, np.where(w, 0, g), width=.15, color=LIGHT, align="edge", label="動いた回")
    p2.set_ylim(0, g.max() * 1.45); p2.set_ylabel("風の強さ"); p2.set_xlabel("時刻（時）")
    p2.set_xticks(range(0, 25, 3)); p2.set_xlim(0, 24); p2.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    save(fig, "a3953_one_day.png", SRC + "。5割の外れが2万日の平均にいちばん近い日を、主な向きが150〜210度で北をまたがない日から選んだ")

    # ---- 図2：主な値 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); q = np.arange(3)
    for k, (key, col, nm) in enumerate((("keep_last", BLUE, "前の向きのまま足す"), ("drop_weak", PURPLE, "弱い回を捨てて足す"))):
        y = [r[key]["mean"] for r in rows]
        ax.bar(q + (k - .5) * .36, y, .34, color=col, label=nm, yerr=[r[key]["pm"] for r in rows], ecolor=INK, capsize=3)
        for i, t in enumerate(y): ax.text(i + (k - .5) * .36, t + .35, f"{round_half_up(t, 1)}度", ha="center", fontsize=10)
    ax.set_xticks(q); ax.set_xticklabels(["2割（29回）", "5割（72回）", "8割（115回）"]); ax.set_xlabel("1日144回のうち、止まる回")
    ax.set_ylabel("平均の向きの外れ（度）"); ax.set_ylim(0, 15); ax.legend(frameon=False, loc="upper left")
    ax.set_title("止まる回が多い日ほど、平均の向きは外れる")
    save(fig, "a3953_by_part.png", SRC + "。2万日の平均。細い線は平均の幅（±1.96×標準誤差）")

    # ---- 図3：弱い時だけ向きが違うと ----
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.1), sharey=True)
    X = [r["swing"] for r in out["swing"]]
    for i, ax in enumerate(axs):
        ax.plot(X, [r["keep"][i]["mean"] for r in out["swing"]], "o-", color=BLUE, ms=5, label="前の向きのまま足す")
        ax.plot(X, [r["drop"][i]["mean"] for r in out["swing"]], "s--", color=PURPLE, ms=5, label="弱い回を捨てて足す")
        ax.set_title(f"止まる回が{('2割', '5割', '8割')[i]}"); ax.set_xticks([0, 30, 60, 90]); ax.set_ylim(0, 82)
        ax.set_xlabel("弱い時だけ違う向き（度）")
    axs[0].set_ylabel("平均の向きの外れ（度）"); axs[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("弱い時に向きも変わる風では、ちがいが大きいほど外れも大きい", y=1.02)
    fig.tight_layout()
    save(fig, "a3953_swing.png", SRC + "。0度が主な置き方")

    # ---- 図4：刻み ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); q = np.arange(4)
    for i, (mk, nm) in enumerate((("o", "2割"), ("s", "5割"), ("^", "8割"))):
        y = [r["keep"][i]["mean"] for r in out["steps"]]
        ax.plot(q, y, mk + "-", color=BLUE, ms=6)
        for j, t in enumerate(y): ax.text(j, t + .5, f"{round_half_up(t, 1)}度", ha="center", fontsize=9.5)
        ax.text(3.22, y[-1], f"{nm}止まる", va="center", fontsize=10, color=BLUE)
    ax.set_xticks(q); ax.set_xticklabels(["10分おき\n（主な置き方）", "5分おき", "2分おき", "1分おき"]); ax.set_xlim(-.3, 3.8); ax.set_ylim(0, 15)
    ax.set_ylabel("平均の向きの外れ（度）"); ax.set_title("前の向きのまま足した外れ：読む間隔を細かくすると小さくなる")
    save(fig, "a3953_steps.png", SRC + "。10分・5分は2万日、2分・1分は5,000日")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
