"""3694 集まる人を20人・40人・80人と変え、90分で話した相手の数が何倍ずつになるかを数える（立ち話の輪）

共通の場（場の種3693）から人数だけを変える。人数が違うと乱数の並びも変わるので、会ごとの組にはしない。
"""
import csv, json
from matplotlib.lines import Line2D
from common import *

KINDS = {"声をかける割合30%": dict(act=.3), "声をかける割合80%": dict(act=.8), "人数によらず同じ確率で選ぶ": dict(choose="any"),
         "輪が分かれない": dict(split_at=None), "分かれる割合60%": dict(split_p=.6), "大きい輪ほど抜けやすい": dict(leave_by_size=True)}


def num(v, nd=4):
    return f"{round_half_up(v, nd):.{nd}f}"


def table(path, rows):
    """辞書の並びを csv に書く（小数は四捨五入で6桁）"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: round_half_up(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in rows])


def err(ax, x, m):
    """平均の幅を黒い細い線で描く。m＝(平均, 下, 上)"""
    ax.plot([x, x], [m[1], m[2]], color=INK, lw=1.2, zorder=5)


def write(out, name):
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("all_equal", got == FIELD_EXPECTED)


SRC = "出典：作成者が置いた架空の立ち話の集まり（乱数の種 3693）"
SIZES = (20, 40, 80)


def times(a, b):
    """人数の違う会どうしの、平均の割り算 a÷b。会を組にできないので、2つの誤差を別々に足した幅を付ける"""
    r = a.mean() / b.mean(); h = 1.96 * np.sqrt(a.var(ddof=1) / len(a) / a.mean() ** 2 + b.var(ddof=1) / len(b) / b.mean() ** 2) * r
    return float(r), float(r - h), float(r + h)


def one(n, **kw):
    p = hold_party(people=n, **kw); a, b = circle_size(p); m = mean_met(p)
    return m, {"met": mean_band(m), "limit": n - 1, "met_pct_of_limit": float(m.mean() * 100 / (n - 1)), "met5": mean_band(mean_met(p, 5)), "circle": ratio_band(a, b),
               "alone_pct": mean_band(alone_pct(p)), "speak": mean_band(p["speak"].mean(1)), "circles": float(p["circles"].mean())}


def compare(sizes=SIZES, **kw):
    r = {n: one(n, **kw) for n in sizes}
    return {"sizes": {str(n): v[1] for n, v in r.items()}, "times": {f"{b}/{a}": times(r[b][0], r[a][0]) for a, b in zip(sizes, sizes[1:])},
            "times_met5": {f"{b}/{a}": r[b][1]["met5"][0] / r[a][1]["met5"][0] for a, b in zip(sizes, sizes[1:])}}


def main():
    out = {"main": compare((10, 20, 40, 80, 160))}; main_ = out["main"]; s = main_["sizes"]; short = lambda r: {"met": {n: v["met"][0] for n, v in r["sizes"].items()}, "times": {k: v[0] for k, v in r["times"].items()}}
    out["limit_times"] = {"40/20": 39 / 19, "80/40": 79 / 39}
    out["remake"] = {str(369300 + k): short(compare(seed=369300 + k)) for k in range(1, 6)}
    out["remake_range"] = {k: [f(r["times"][k] for r in out["remake"].values()) for f in (min, max)] for k in ("40/20", "80/40")}
    out["remake_range_met"] = {str(n): [f(r["met"][str(n)] for r in out["remake"].values()) for f in (min, max)] for n in SIZES}
    out["rules"] = {n: short(compare(**kw)) for n, kw in KINDS.items()}
    out["rules_range"] = {k: [f(r["times"][k] for r in out["rules"].values()) for f in (min, max)] for k in ("40/20", "80/40")}
    write(out, "a3694_main.json")
    table(RES / "by_people.csv", [{"people": int(n), "met": v["met"][0], "met_low": v["met"][1], "met_high": v["met"][2], "limit": v["limit"], "met_pct_of_limit": v["met_pct_of_limit"], "met5": v["met5"][0],
                                   "circle": v["circle"][0], "alone_pct": v["alone_pct"][0], "speak_min": v["speak"][0], "circles": v["circles"]} for n, v in s.items()])
    rows = [("主な場", short(main_))] + list(out["rules"].items())
    line = lambda n, r: {"case": n, "met_20": r["met"]["20"], "met_40": r["met"]["40"], "met_80": r["met"]["80"], "times_40_20": r["times"]["40/20"], "times_80_40": r["times"]["80/40"]}
    table(RES / "rules.csv", [line(*r) for r in rows]); table(RES / "remake.csv", [line(*r) for r in out["remake"].items()])
    table(DATA / "figure_people.csv", [{"people": int(n), "met": v["met"][0], "same_rate_from_20": s["20"]["met"][0] * int(n) / 20, "limit": v["limit"]} for n, v in s.items()])

    fig, ax = plt.subplots(figsize=(8.4, 4.9)); x = np.arange(3); y = [s[str(n)]["met"] for n in SIZES]
    ax.bar(x, [v[0] for v in y], .5, color=BLUE, label="数えた、話した相手の数")
    for i, v in zip(x, y):
        err(ax, i, v); ax.text(i, v[0] - 1.6, num(v[0], 1) + "人", ha="center", va="top", color="white")
    lim = [n - 1 for n in SIZES]; ax.hlines(lim, x - .32, x + .32, color=INK, ls=":", lw=1.6, label="上限（自分以外の全員）")
    for i, v in zip(x, lim):
        ax.text(i + .34, v, f"{v}人", va="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}人の会" for n in SIZES]); ax.set_xlim(-.5, 2.7); ax.set_ylim(0, 88); ax.set_ylabel("90分で話した相手（人）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("人数が2倍ごとになっても、話した相手は2倍に届かない（この場）", fontsize=12.5); save(fig, "a3694_met.png", SRC + "。会1,000回の平均。黒い細い線は幅")

    ns = [10, 20, 40, 80, 160]; x = np.arange(5); fig, axs = plt.subplots(2, 2, figsize=(9.8, 6.6), sharex=True); fig.subplots_adjust(hspace=.28, wspace=.25)
    for ax, k, lab, top, nd in ((axs[0, 0], "met", "話した相手（人）", 44, 1), (axs[0, 1], "met5", "5分以上の相手（人）", 44, 1), (axs[1, 0], "circle", "輪の人数の平均（人）", 4.4, 2), (axs[1, 1], "alone_pct", "1人でいる時間（%）", 22, 1)):
        v = [s[str(n)][k][0] for n in ns]; ax.plot(x, v, "o-", color=BLUE, lw=1.8, label="共通の場の決まり、人数だけ変える"); ax.set_ylim(0, top); ax.set_title(lab, fontsize=11.5)
        for i, t in zip(x, v):
            ax.text(i, t + top * .045, num(t, nd), ha="center", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels(ns); ax.set_xlim(-.4, 4.4)
    for ax in axs[1]:
        ax.set_xlabel("集まる人（人）")
    axs[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right"); fig.suptitle("人数で動くのは相手の数で、輪の人数と1人でいる時間はほとんど動かない（この場）", y=.97, fontsize=12.5); save(fig, "a3694_what_moves.png", SRC + "。会1,000回の平均")

    fig, ax = plt.subplots(figsize=(8.8, 5)); y = np.arange(len(rows))[::-1]
    for i, (n, r) in zip(y, rows):
        c = BLUE if n == "主な場" else GRAY
        a, b = r["times"]["40/20"], r["times"]["80/40"]; ax.plot(a, i, "o", ms=9, color=c); ax.plot(b, i, "o", ms=9, mfc="white", mec=c, mew=1.8)
        ax.text(a, i + .2, num(a, 2), ha="center", fontsize=9); ax.text(b, i + .2, num(b, 2), ha="center", fontsize=9)
    ax.axvline(2, color=INK, ls=":", lw=1.4); ax.axvline(1, color=GRAY, lw=.8)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, color=BLUE, label="20→40人"), Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=BLUE, mew=1.8, label="40→80人"), Line2D([], [], color=INK, ls=":", label="人数と同じ2倍")], frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows]); ax.set_ylim(-.5, len(rows) - .4); ax.set_xlim(.95, 2.1); ax.set_xlabel("話した相手の数が何倍になるか")
    ax.set_title("決まりを1つ変えても、試した6通りでは2倍に届かない", fontsize=12.5); save(fig, "a3694_rules.png", SRC + "。青は主な場、灰色は決まりを1つ変えた場", y=-.1)


if __name__ == "__main__":
    main()
