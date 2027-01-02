"""3983 木ごとのずれが1.5日・3日・5日の林で、5割以上が開いている日は何日ずつ続くか"""
import csv, json
from common import *

r4 = lambda v: round_half_up(v, 4)
R = lambda *k: np.random.default_rng(list(k) if len(k) > 1 else k[0])
t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"


def band(x, k=1.0):
    """平均と、±1.96×標準誤差"""
    x = np.asarray(x, float) * k
    return [r4(x.mean()), r4(1.96 * x.std(ddof=1) / len(x) ** 0.5)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def dump(no, obj):
    got = rounded(field_check())
    obj = {"no": no, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{no}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


def redo(f):
    """種を変えた5通りの、いちばん小さい値といちばん大きい値"""
    v = np.array([f(R(NO * 100 + i, 1)) for i in range(1, 6)])
    return {"low": [r4(x) for x in v.min(0)], "high": [r4(x) for x in v.max(0)]}


NO, SDS, LINES = 3983, (1.5, 3., 5.), (.3, .4, .5, .6, .7)
SRC = f"作成者が置いた架空の林（記事{NO}、乱数の種 {NO}）"


def curves(rng, years, life=LIFE, step=STEP, **k):
    """年ごとの、開いた割合の動き（年, 時刻）"""
    return np.array([open_share(one_year(rng, **k), life, step) for _ in range(years)])


def days(c, line=GOOD, step=STEP):
    return (c >= line).sum(1) * step


def three(rng, years=400, step=STEP, **k):
    """木のずれ1.5・3・5日の林の、5割以上の日数の平均"""
    return np.array([days(curves(rng, years, tree_sd=s, step=step, **k), step=step).mean() for s in SDS])


def runs(c, line=GOOD):
    """線以上の時が、いくつに分かれているか"""
    g = np.pad((c >= line).astype(int), ((0, 0), (1, 0))); return (np.diff(g, axis=1) == 1).sum(1)


def share(b):
    return band(np.asarray(b, float), 100)



def smooth_days(tree_sd, line):
    """乱数を使わない計算：木と花が限りなく多い林で、線以上の割合が続く日数"""
    s = np.hypot(tree_sd, FLOWER_SD); t = np.arange(-20, 27, .001)
    return r4(float((below(t / s) - below((t - LIFE) / s) >= line).sum() * .001))


def main():
    r = R(NO); C = [curves(r, 400, tree_sd=s) for s in SDS]; rd = redo(three); out = {}
    big = [curves(R(398301, 9), 2000, tree_sd=s) for s in SDS]
    for j, s in enumerate(SDS):
        d, b = days(C[j]), days(big[j])
        out[s] = {"days_50": band(d), "redo_low": rd["low"][j], "redo_high": rd["high"][j], "years_2000": band(b), "zero_years_pct": share(d == 0), "zero_years_pct_2000": share(b == 0), "longest": r4(d.max()), "longest_2000": r4(b.max()),
                  "mean_when_any_2000": band(b[b > 0]), "split_years_pct_2000": r4(100 * (runs(big[j]) > 1).mean()), "at_line": {str(l): {"days": band(days(C[j], l)), "zero_years_pct": r4(100 * (days(C[j], l) == 0).mean()), "days_2000": r4(days(big[j], l).mean())} for l in LINES},
                  "peak_pct": r4(100 * C[j].max(1).mean()), "peak_formula": r4(100 * peak_by_formula(LIFE, s))}
    var = {}
    for nm, sub, k in (("もつ日数4日", 4, dict(life=4)), ("もつ日数10日", 4, dict(life=10)), ("花のずれ3日", 5, dict(flower_sd=3.))): var[nm] = [r4(v) for v in three(R(NO, sub), 200, **k)]
    st = {s: [r4(v) for v in three(R(NO, 3), 200, step=s)] for s in (.5, .25, .125)}
    few = {}
    for n in (20, 50):
        r = R(NO, 6); d = [days(curves(r, 400, tree_sd=s, trees=n)) for s in SDS]; few[n] = {"days_50": [band(v) for v in d], "zero_years_pct": [share(v == 0) for v in d], "days_sd5": d[2]}
    # 200本も同じ種でそろえて並べる（ずれ5日だけ、2,000年の値を使う）
    b = days(big[2]); trees = {**{n: {"days_50": v["days_50"][2], "zero_years_pct": v["zero_years_pct"][2]} for n, v in few.items()}, 200: {"days_50": band(b), "zero_years_pct": share(b == 0)}}
    dump(NO, {"main": out, "variants": var, "time_step": st, "few_trees": {n: {"days_50": v["days_50"], "zero_years_pct": v["zero_years_pct"]} for n, v in few.items()}, "sd5_by_trees": trees, "smooth_days": {str(s): {str(l): smooth_days(s, l) for l in LINES} for s in SDS}})
    write_csv(RES / "by_spread.csv", ["木のずれ（日）", "5割以上の日数", "±1.96×標準誤差", "作り直し5通りの小さい値", "作り直し5通りの大きい値", "2000年の値", "1日もない年（%）", "1日もない年、2000年（%）", "いちばん長い年（日）"],
              [[s, *v["days_50"], v["redo_low"], v["redo_high"], v["years_2000"][0], v["zero_years_pct"][0], v["zero_years_pct_2000"][0], v["longest"]] for s, v in out.items()])
    write_csv(RES / "by_line.csv", ["木のずれ（日）", "線（割合）", "線以上の日数", "±1.96×標準誤差", "1日もない年（%）"], [[s, l, *v["at_line"][str(l)]["days"], v["at_line"][str(l)]["zero_years_pct"]] for s, v in out.items() for l in LINES])
    write_csv(RES / "variants.csv", ["変えた決まり"] + [f"木のずれ{s:g}日（日）" for s in SDS], [[k, *v] for k, v in var.items()] + [[f"木{n}本", *[u[0] for u in v["days_50"]]] for n, v in few.items()])
    write_csv(DATA / "days_by_year.csv", ["年"] + [f"木のずれ{s:g}日（日）" for s in SDS], [[y + 1] + [r4(days(c)[y]) for c in C] for y in range(400)])

    t = times()
    # 図1：開いた割合の動き
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
    for ax, s, c in zip(axs, SDS, C):
        d = days(c); y = int(np.argmin(np.abs(d - np.median(d)) + np.abs(c.max(1) - c.max(1).mean())))
        for q in c[:30]: ax.plot(t, 100 * q, color=LIGHT, lw=.7)
        on = t[c[y] >= .5]; ax.axvspan(on[0] - .125, on[-1] + .125, color=GREEN, alpha=.25, lw=0) if len(on) else None; ax.plot(t, 100 * c[y], color=BLUE, lw=2.6); ax.axhline(50, color=GRAY, ls="--", lw=1.3)
        ax.set_xlim(-14, 21); ax.set_ylim(0, 105); ax.set_xlabel("その年の日から数えた日"); ax.set_title(f"木のずれ{s:g}日：この年は{t1(d[y], 2) if d[y] else 0}日")
    axs[0].set_ylabel("開いている花（%）"); h = [plt.Line2D([], [], color=BLUE, lw=2.6), plt.Line2D([], [], color=LIGHT), plt.Rectangle((0, 0), 1, 1, color=GREEN, alpha=.25), plt.Line2D([], [], color=GRAY, ls="--")]
    axs[2].legend(h, ["真ん中の年", "始めの30年", "5割以上の時", "5割の線"], frameon=False, fontsize=9.5, loc="upper right"); fig.tight_layout()
    save(fig, f"a{NO}_open_curves.png", SRC + "。青は、日数が真ん中の値に近く、いちばん開いた割合が平均に近い年")

    # 図2：線ごとの日数
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 4.2), sharey=True)
    for ax, l in zip(axs, LINES[:4]):
        v = [out[s]["at_line"][str(l)]["days"][0] for s in SDS]; ax.bar(range(3), v, .62, color=BLUE if l == .5 else GRAY)
        for i, u in enumerate(v): ax.text(i, u + .2, t1(u), ha="center", fontsize=11)
        ax.set_xticks(range(3)); ax.set_xticklabels(["1.5日", "3日", "5日"]); ax.set_xlabel("木のずれ"); ax.set_title(f"{round(l * 10)}割以上"); ax.set_ylim(0, 13)
    axs[0].set_ylabel("線以上だった日数（400年の平均）"); fig.suptitle("3割の線ではずれの大きい林ほど長く、5割の線では短い", y=1.02); fig.tight_layout(); save(fig, f"a{NO}_days_by_line.png", SRC + "。0.0は400年とも1日もなかった所")

    # 図3：ずれ5日の林の年ごとの日数、木の数ごと
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True); e = np.arange(-.5, 11, 1)
    for ax, (n, d) in zip(axs, ((20, few[20]["days_sd5"]), (50, few[50]["days_sd5"]), (200, b))):
        z = 100 * (d == 0).mean(); h = [100 * ((d > a) & (d <= a + 1)).mean() for a in range(0, 10)]; ax.bar(0, z, .8, color=GRAY, label="1日もない年"); ax.bar(np.arange(1, 11), h, .8, color=BLUE, label="ある年")
        ax.text(.55, z, f"{t1(z)}%", va="center", fontsize=12); ax.set_title(f"木{n}本：平均{t1(d.mean(), 2)}日"); ax.set_xticks(range(0, 11, 2)); ax.set_xticklabels(["0"] + [f"～{k}" for k in range(2, 11, 2)]); ax.set_xlabel("5割以上の日数"); ax.set_ylim(0, 85)
    assert max(b.max(), few[50]["days_sd5"].max(), few[20]["days_sd5"].max()) <= 10
    axs[0].set_ylabel("年の割合（%）"); axs[1].legend(frameon=False, loc="upper right"); fig.suptitle("木のずれ5日の林では、木が多いほど、1日もない年が多い", y=1.02); fig.tight_layout(); save(fig, f"a{NO}_zero_years_by_trees.png", SRC + "。20本・50本は400年、200本は2,000年")


if __name__ == "__main__":
    main()
