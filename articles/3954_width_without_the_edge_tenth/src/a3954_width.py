"""3954 1日のうちに風がいた向きの幅は、端の1割の読みを除くと、前の向きに30分・2時間・6時間で似なくなる風で、それぞれ何度から何度に狭まるのか？

共通の場（場の種3945）の「向きが1つの風」（ゆれ40度、1日144回）を使い、続きやすさだけを3通りに変える。
全部の幅＝いちばん広くあいた所を除いた角度。端の1割を除いた幅＝144回のうち130回が入る、いちばん狭い角度。
"""
import csv, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from common import (field, one_way, two_way, looks, width, mean_ci, field_check, rounded, round_half_up, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, PURPLE, GRAY, INK, LIGHT)

NO = 3954
KEEPS = (30, 120, 360)
NAMES = {30: "30分", 120: "2時間", 360: "6時間"}
SRC = "出典：作成者が置いた架空の場（乱数の種 3945）。記事3954"
REDO = [NO * 100 + j for j in range(1, 6)]
MORE = [NO * 100 + j for j in range(11, 16)]
r4 = lambda v: round_half_up(v, 4)


def av(x, times=1.0):
    m, e = mean_ci(np.asarray(x, dtype=float) * times)
    return {"mean": r4(m), "pm": r4(e)}


def pair(a):
    return width(a), width(a, .9)


def by_hand(row, share):
    """どの読みから始めても、時計回りに何度で m 回入るかを1つずつ数える別の作り（照らし合わせ用）"""
    n = len(row); m = math.ceil(n * share - 1e-9)
    return min(sorted((b - s) % 360 for b in row)[m - 1] for s in row)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["main"], out["remake5"], out["days_100000"], out["steps"], out["reads"], out["cut_line"], out["wobble"] = [], [], [], [], [], [], []
    keep_day = None
    for k in KEEPS:
        f = field(keep=k); a = one_way(f, 40); x, y = pair(a)
        out["main"].append({"keep_min": k, "all": av(x), "cut_tenth": av(y), "narrowed": av(x - y), "ratio": av(y / x),
                            "ratio_of_means": r4(y.mean() / x.mean()),
                            "narrowed_q10": r4(np.quantile(x - y, .1, method="inverted_cdf")), "narrowed_q90": r4(np.quantile(x - y, .9, method="inverted_cdf"))})
        if k == 120: keep_day = (a, x, y)
        out["check_by_hand_max_diff"] = float(max(out.get("check_by_hand_max_diff", 0),
                                                  max(abs(by_hand(a[d].tolist(), s) - w[d]) for d in range(200) for s, w in ((1, x), (.9, y)))))
        for p in (0, .025, .05, .1, .15, .2, .25, .3):
            out["cut_line"].append({"keep_min": k, "cut": p, "width": av(width(a, 1 - p))})
        for s in (10, 20, 40, 60, 90, 120):
            u, w = pair(one_way(f, s)); out["wobble"].append({"keep_min": k, "wobble": s, "all": av(u), "cut_tenth": av(w), "narrowed": av(u - w)})
        # 読む回数（10分おきの読みから抜き出す）
        for n in (6, 24):
            u, w = pair(a[:, looks(n)]); out["reads"].append({"keep_min": k, "reads": n, "days": 20000, "all": av(u), "cut_tenth": av(w) if n > 6 else None})
        out["reads"].append({"keep_min": k, "reads": 144, "days": 20000, "all": av(x), "cut_tenth": av(y)})
        out["steps"].append({"keep_min": k, "step_min": 10, "days": 20000, "all": av(x), "cut_tenth": av(y), "narrowed": av(x - y)})
        for st, d in ((5, 20000), (2, 5000), (1, 5000)):
            u, w = pair(one_way(field(keep=k, step=st, days=d), 40))
            r = {"days": d, "all": av(u), "cut_tenth": av(w)}
            out["steps"].append({"keep_min": k, "step_min": st, **r, "narrowed": av(u - w)}); out["reads"].append({"keep_min": k, "reads": 1440 // st, **r})
        R = np.array([[v.mean() for v in pair(one_way(field(s, keep=k), 40))] for s in REDO])
        n = R[:, 0] - R[:, 1]
        out["remake5"].append({"keep_min": k, "all_min": r4(R[:, 0].min()), "all_max": r4(R[:, 0].max()), "cut_min": r4(R[:, 1].min()),
                               "cut_max": r4(R[:, 1].max()), "narrowed_min": r4(n.min()), "narrowed_max": r4(n.max())})
        B = [pair(one_way(field(s, keep=k), 40)) for s in MORE]
        u, w = (np.concatenate([b[i] for b in B]) for i in (0, 1))
        out["days_100000"].append({"keep_min": k, "all": av(u), "cut_tenth": av(w), "narrowed": av(u - w)})
        print(NAMES[k], round(time.time() - t0, 1), flush=True)
    out["two_way120"] = []
    for k in KEEPS:
        u, w = pair(two_way(field(keep=k), 120)); out["two_way120"].append({"keep_min": k, "all": av(u), "cut_tenth": av(w), "narrowed": av(u - w)})

    # ---- 図1の日：2時間の場で、2つの幅がどちらも平均に近い日 ----
    a, x, y = keep_day
    day = int(np.argmin(np.abs(x - x.mean()) + np.abs(y - y.mean())))
    s = np.sort(a[day]); two = np.r_[s, s + 360]
    span = lambda m: (lambda i: (float(two[i]), float(two[i + m - 1])))(int(np.argmin(two[m - 1:m - 1 + 144] - two[:144])))
    A, B = span(144), span(130)
    out["day_in_figure"] = {"day": day + 1, "all": r4(x[day]), "cut_tenth": r4(y[day]), "all_from_to": [r4(A[0]), r4(A[1])], "cut_from_to": [r4(B[0]), r4(B[1])]}
    (RES / "a3954_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    def wcsv(path, rows):
        def one(r):
            d = {}
            for k, v in r.items():
                if isinstance(v, dict): d[k + "_deg"] = v["mean"]; d[k + "_pm"] = v["pm"]
                elif v is None: d[k + "_deg"] = ""; d[k + "_pm"] = ""
                else: d[k] = v
            return d
        rows = [one(r) for r in rows]
        with open(path, "w", encoding="utf-8", newline="") as fp:
            q = csv.DictWriter(fp, list(rows[0]), lineterminator="\n"); q.writeheader(); q.writerows(rows)
    wcsv(RES / "steps.csv", out["steps"]); wcsv(RES / "reads.csv", out["reads"]); wcsv(RES / "wobble.csv", out["wobble"]); wcsv(RES / "cut_line.csv", out["cut_line"])
    with open(DATA / "day_in_figure.csv", "w", encoding="utf-8") as fp:
        fp.write("minute,wind_deg,in_narrowest_130\n")
        for i in range(144): fp.write(f"{i * 10},{a[day, i]:.4f},{int((a[day, i] - B[0]) % 360 <= B[1] - B[0] + 1e-9)}\n")

    # ---- 図1：1日の例（円の図） ----
    fig = plt.figure(figsize=(6.6, 6)); ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    inside = (a[day] - B[0]) % 360 <= B[1] - B[0] + 1e-9
    rr = .55 + .3 * np.arange(144) / 143
    ax.plot(np.deg2rad(a[day][inside]), rr[inside], "o", ms=5, color=LIGHT, label="残した130回の読み")
    ax.plot(np.deg2rad(a[day][~inside]), rr[~inside], "x", ms=6, color=GRAY, label="除いた14回の読み")
    for (p, q), col, r, nm in ((A, BLUE, 1.08, f"全部の幅 {round_half_up(x[day], 1)}度"), (B, PURPLE, .97, f"端の1割を除いた幅 {round_half_up(y[day], 1)}度")):
        t = np.deg2rad(np.linspace(p, q, 200)); ax.plot(t, np.full(200, r), color=col, lw=6, solid_capstyle="butt", label=nm)
    ax.set_ylim(0, 1.15); ax.set_yticks([]); ax.set_xticks(np.deg2rad([0, 90, 180, 270])); ax.set_xticklabels(["北 0度", "東 90度", "南 180度", "西 270度"]); ax.tick_params(axis="x", pad=14)
    ax.grid(alpha=.35); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2)
    ax.set_title("2時間で似なくなる風の1日：点は風の来る向き", pad=16)
    save(fig, "a3954_one_day.png", SRC + "。点は内側ほど早い時刻。2つの幅がどちらも平均に近い日を選んだ", y=-.07)

    # ---- 図2：主な値 ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.5)); q = np.arange(3)
    for j, (key, col, nm) in enumerate((("all", BLUE, "全部の幅"), ("cut_tenth", PURPLE, "端の1割を除いた幅"))):
        z = [r[key]["mean"] for r in out["main"]]
        ax.bar(q + (j - .5) * .37, z, .35, color=col, label=nm)
        for i, t in enumerate(z): ax.text(i + (j - .5) * .37, t + 3, f"{round_half_up(t, 0):.0f}度", ha="center")
    ax.set_xticks(q); ax.set_xticklabels([NAMES[k] for k in KEEPS]); ax.set_xlabel("前の向きに似なくなる時間"); ax.set_ylabel("向きの幅（度）")
    ax.set_ylim(0, 240); ax.legend(frameon=False, loc="upper right"); ax.set_title("ゆれ40度：早く似なくなる風ほど大きく狭まる")
    for k, ls, mk in ((30, "-", "o"), (120, "--", "s"), (360, ":", "^")):
        R = [r for r in out["wobble"] if r["keep_min"] == k]
        bx.plot([r["wobble"] for r in R], [r["narrowed"]["mean"] for r in R], ls=ls, marker=mk, color=GRAY if k != 120 else INK, label=f"{NAMES[k]}で似なくなる風")
    bx.set_xticks([10, 20, 40, 60, 90, 120]); bx.set_ylim(0, 125); bx.set_xlabel("ゆれ（標準偏差、度）"); bx.set_ylabel("端の1割を除いて狭まる分（度）")
    bx.legend(frameon=False, loc="upper left", fontsize=10); bx.set_title("ゆれが90度・120度では、順が変わる"); fig.tight_layout(w_pad=3)
    save(fig, "a3954_main.png", SRC + "。左はゆれ40度。どちらも10分おき、2万日の平均")

    # ---- 図3：読む回数 ----
    fig, axs = plt.subplots(1, 3, figsize=(10.8, 4.2), sharey=True)
    for ax, k in zip(axs, KEEPS):
        R = [r for r in out["reads"] if r["keep_min"] == k and r["reads"] > 6]; q = np.arange(len(R))
        for key, col, nm, mk in (("all", BLUE, "全部の幅", "o-"), ("cut_tenth", PURPLE, "端の1割を除いた幅", "s--")):
            z = [r[key]["mean"] for r in R]; ax.plot(q, z, mk, color=col, label=nm)
            for i in range(len(R)): ax.text(i, z[i] + 6, f"{round_half_up(z[i], 0):.0f}", ha="center", fontsize=9)
        ax.set_xticks(q); ax.set_xticklabels(["1時間", "10分", "5分", "2分", "1分"], fontsize=9.5); ax.set_ylim(0, 260); ax.set_xlim(-.45, len(R) - .55); ax.set_title(f"{NAMES[k]}で似なくなる風"); ax.set_xlabel("読む間隔")
    axs[0].set_ylabel("向きの幅（度）"); axs[0].legend(frameon=False, fontsize=9.5, loc="lower left")
    fig.suptitle("読む間隔を変えると、全部の幅の方が大きく動く", y=1.02); fig.tight_layout()
    save(fig, "a3954_reads.png", SRC + "。1時間・10分・5分は2万日、2分・1分は5,000日")

    # ---- 図4：除く割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for k, ls, mk in ((30, "-", "o"), (120, "--", "s"), (360, ":", "^")):
        R = [r for r in out["cut_line"] if r["keep_min"] == k]
        ax.plot([100 * r["cut"] for r in R], [r["width"]["mean"] for r in R], ls=ls, marker=mk, color=PURPLE, label=f"{NAMES[k]}で似なくなる風")
        ax.plot(0, R[0]["width"]["mean"], marker=mk, color=BLUE, ms=9, zorder=5)
    ax.axvline(10, color=GRAY, lw=1); ax.text(10.3, 206, "主な線（1割）", fontsize=9, color=INK)
    ax.set_ylim(0, 220); ax.set_xlabel("除く読みの割合（%）。青い印は1回も除かない全部の幅"); ax.set_ylabel("向きの幅（度）"); ax.legend(frameon=False, loc="lower left")
    ax.set_title("狭まり方は、始めの数%を除くところで急")
    save(fig, "a3954_cut_line.png", SRC + "。ゆれ40度、10分おき、2万日の平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
