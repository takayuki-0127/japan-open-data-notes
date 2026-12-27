"""3828 同じ絵が4枚ずつ重なった山を差しこみ切りで切ると、同じ絵どうしの隣は2回・3回・4回・5回で何組ずつ残り、
5回切った山のうち、でたらめな山の平均3組より多く残る山は何%あるのか？（札の切り混ぜ）

1回切るごとに同じ絵の隣を数え、平均と、3組より多く残る山の割合を出す。割合は、でたらめな山の割合と並べる。
"""
import csv, json, time
from common import *

SRC = "出典：作成者が置いた架空の札の山（乱数の種 3828）"
SHOW = (2, 3, 4, 5)


def clean(v):
    """json に書く形にする（小数は四捨五入で6桁）"""
    if isinstance(v, dict):
        return {str(k): clean(t) for k, t in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(t) for t in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 6)
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head); w.writerows([[clean(v) for v in r] for r in rows])


def checked_field():
    """共通の場の確かめの値と照らし、違えば止める"""
    got = rounded(field_check())
    if got != FIELD_EXPECTED:
        raise RuntimeError("共通の場の確かめの値と違う")
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": True}


def remake_range(main, remakes):
    """作り直し5通りの範囲と、主な値がその中か"""
    r = np.array(remakes, float)
    return [{"main": m, "low": r[:, j].min(), "high": r[:, j].max(), "inside": bool(r[:, j].min() <= m <= r[:, j].max()),
             "each": r[:, j]} for j, m in enumerate(main)]


def pairs(seed=3828, runs=RUNS, times=8, kind=KIND, part=1, how=riffle, **kw):
    """1〜times 回切ったあとの、同じ絵の隣［回数ごとに、山ごとの組の数］"""
    g = rng_of(seed, part); d = new_decks(runs); out = []
    for _ in range(times):
        d = how(d, g, **kw); out.append(same_picture(d, kind))
    return out


def first_near(m, target=3, within=.1):
    """平均が target の ±within に初めて入る回数。入らなければ None"""
    return next((i + 1 for i, v in enumerate(m) if abs(v - target) <= within * target + 1e-12), None)


def main():
    out = {"field_check": checked_field()}
    x = pairs(); m = [v.mean() for v in x]
    out["main"] = {k: mean_band(v) for k, v in enumerate(x, 1)}
    out["first_within_10pct"], out["first_within_20pct"] = first_near(m), first_near(m, within=.2)
    out["runs_100000"] = {k: mean_band(v) for k, v in enumerate(pairs(runs=100_000), 1)}
    rx = [pairs(s) for s in range(382801, 382806)]; re = [[v.mean() for v in r] for r in rx]
    out["remakes"] = dict(zip(SHOW, remake_range([m[k - 1] for k in SHOW], [[r[k - 1] for k in SHOW] for r in re])))
    out["remakes_first_within_10pct"] = [first_near(r) for r in re]; out["remakes_first_within_20pct"] = [first_near(r, within=.2) for r in re]
    rnd = same_picture(np.argsort(rng_of(3828, 3).random((RUNS, CARDS)), 1))
    split = lambda v: {"more_than_3": 100 * (v > 3).mean(), "just_3": 100 * (v == 3).mean(), "less_than_3": 100 * (v < 3).mean(), "outside_2_to_4": 100 * ((v < 2) | (v > 4)).mean()}
    out["random_deck"] = {"formula": 3, "counted": mean_band(rnd)} | split(rnd)
    out["one_by_one_after_5"] = split(x[4])
    # 3組より多く残る山の割合（%）。比べる相手は、でたらめな山
    over = lambda v: share_band(v > 3); rnd5 = same_picture(np.argsort(rng_of(3828, 4).random((100_000, CARDS)), 1))
    po, ro = (x[4] > 3).mean(), (rnd > 3).mean(); e = 1.96 * (po * (1 - po) / RUNS + ro * (1 - ro) / RUNS) ** .5
    out["over_3_pct"] = {"by_times": {k: over(v) for k, v in enumerate(x, 1)}, "remakes_after_5": remake_range([100 * po], [[100 * (r[4] > 3).mean()] for r in rx])[0],
                         "random_deck": over(rnd), "random_deck_100000": over(rnd5), "after_5_minus_random": [100 * (po - ro), 100 * (po - ro - e), 100 * (po - ro + e)], "variants_after_5": {}}
    out["variants"] = []
    for n, t, kw in (("平均1.5枚ずつかたまって落ちる", 20, {"clump": 1.5}), ("平均2枚ずつかたまって落ちる", 20, {"clump": 2}), ("平均3枚ずつかたまって落ちる", 20, {"clump": 3}),
                     ("4対6に分ける", 8, {"half": .4}), ("半分は前と違う山から落とす", 12, {"neat": .5})):
        v = pairs(times=t, **kw); q = [a.mean() for a in v]; out["over_3_pct"]["variants_after_5"][n] = over(v[4])
        out["variants"].append({"name": n, "values": {k: mean_band(a) for k, a in enumerate(v, 1)}, "first_within_10pct": first_near(q),
                                "times_within_10pct": [k for k, a in enumerate(q, 1) if abs(a - 3) <= .3 + 1e-12]})
    out["cards_per_picture"] = []
    for kd in (2, 3, 4, 6, 12):
        v = pairs(times=8, kind=kd); q = [a.mean() for a in v]
        out["cards_per_picture"].append({"cards": kd, "random": kd - 1, "values": {k: a for k, a in enumerate(q, 1)}, "first_within_10pct": first_near(q, kd - 1)})
    o = [pairs(s, times=40, part=2, how=overhand) for s in [3828] + list(range(382801, 382806))]
    om = [[a.mean() for a in v] for v in o]
    out["overhand"] = {"first_within_10pct": first_near(om[0]), "remakes_first_within_10pct": [first_near(a) for a in om[1:]],
                       "around_line": {k: mean_band(o[0][k - 1]) for k in (5, 10, 20, 27, 28, 29, 30, 31)}}
    (RES / "a3828_main.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")

    write_csv(RES / "by_times.csv", ["切った回数", "同じ絵の隣", "幅の下", "幅の上", "10万個の平均"], [[k, *out["main"][k], out["runs_100000"][k][0]] for k in range(1, 9)])
    write_csv(RES / "variants.csv", ["置き方", "切った回数", "同じ絵の隣", "幅の下", "幅の上"], [[v["name"], k, *b] for v in out["variants"] for k, b in v["values"].items()])
    z = out["over_3_pct"]
    write_csv(RES / "over_3.csv", ["山", "切った回数", "3組より多い山の割合（%）", "割合の幅の下", "割合の幅の上"], [["主な場", k, *b] for k, b in z["by_times"].items()] + [[n, 5, *b] for n, b in z["variants_after_5"].items()] + [["でたらめな山", "", *z["random_deck"]]])
    write_csv(DATA / "pairs_after_5.csv", ["同じ絵の隣の組", "差しこみ切り5回の山の数", "でたらめな山の数"], [[i, int((x[4] == i).sum()), int((rnd == i).sum())] for i in range(int(max(x[4].max(), rnd.max())) + 1)])

    # ---- 図1：回数ごとの同じ絵の隣（落ち方3通り） ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), width_ratios=[1.25, 1])
    ln = [("主な場（1枚ずつ落ちる）", m, BLUE, "o"), ("平均2枚ずつかたまって落ちる", [b[0] for b in out["variants"][1]["values"].values()], PURPLE, "s"),
          ("半分は前と違う山から落とす", [b[0] for b in out["variants"][4]["values"].values()], GRAY, "^")]
    for ax in axes:
        ax.axhspan(2.7, 3.3, color=LIGHT, alpha=.5, lw=0, label="でたらめな山の1割以内（2.7〜3.3組）"); ax.axhline(3, color=INK, ls=":", lw=1.3)
        for n, y, c, mk in ln:
            y = y if ax is axes[0] else y[:8]; ax.plot(range(1, len(y) + 1), y, "-", marker=mk, color=c, ms=5.5, label=n)
        ax.set_xlabel("差しこみ切りの回数"); ax.set_xticks(range(1, 21, 2) if ax is axes[0] else range(1, 9))
    axes[0].set_ylabel("同じ絵の隣（組）"); axes[0].set_ylim(0, 29); axes[0].legend(frameon=False, fontsize=9); axes[0].set_title("全体（かたまって落ちる場は20回まで）", fontsize=12)
    for k in SHOW[:3]:
        axes[0].text(k + .25, m[k - 1] + .6, f"{round_half_up(m[k - 1], 1)}", color=BLUE, fontsize=9.5)
    axes[1].set_ylim(0, 6); axes[1].set_title("1〜8回・0〜6組を拡大", fontsize=12)
    for k, dx, dy in ((3, .12, .12), (4, .1, .18), (5, -.1, .32)):
        axes[1].text(k + dx, m[k - 1] + dy, f"{round_half_up(m[k - 1], 2)}", color=BLUE, fontsize=9.5)
    fig.suptitle("でたらめな山に近づく回数は、札の落ち方で変わる", y=1.0); fig.tight_layout()
    save(fig, "a3828_by_times.png", SRC + "。20,000個の山の平均")

    # ---- 図2：山ごとの散らばり ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); k = np.arange(13)
    ax.bar(k, [100 * (x[4] == j).mean() for j in k], color=BLUE, width=.8, label="差しこみ切り5回の山"); ax.plot(k, [100 * (rnd == j).mean() for j in k], "o:", color=INK, ms=5, lw=1.2, label="でたらめな山")
    ax.set_xticks(k); ax.set_xlabel("同じ絵の隣の組"); ax.set_ylabel("山の割合（%）"); ax.legend(frameon=False); ax.axvline(3.5, color=INK, lw=1); ax.text(3.6, 24.6, "3組より多い山 →", fontsize=10); ax.set_ylim(0, 26)
    ax.set_title(f"3組より多い山は、5回切ると{round_half_up(100 * po, 1)}%、でたらめな山でも{round_half_up(100 * ro, 1)}%")
    save(fig, "a3828_spread.png", SRC + "。20,000個ずつ", y=-.03)

    # ---- 図3：同じ絵の枚数と、重ね切り ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    c = out["cards_per_picture"]; a = axes[0]
    for q, mk in zip(c, ("v", "s", "o", "^", "D")):
        a.plot(range(1, 9), [v / q["random"] for v in q["values"].values()], "-", marker=mk, color=BLUE if q["cards"] == 4 else GRAY, ms=5, lw=1.8 if q["cards"] == 4 else 1, label=f"同じ絵が{q['cards']}枚ずつ")
    a.axhspan(.9, 1.1, color=LIGHT, alpha=.5, lw=0); a.axhline(1, color=INK, ls=":", lw=1.2); a.set_ylim(0, 6.3); a.set_xlabel("差しこみ切りの回数"); a.set_ylabel("でたらめな山の平均の何倍か"); a.legend(frameon=False, fontsize=9); a.set_title("同じ絵の枚数を変える", fontsize=12)
    a = axes[1]; a.axhspan(2.7, 3.3, color=LIGHT, alpha=.5, lw=0); a.axhline(3, color=INK, ls=":", lw=1.2); a.plot(range(1, 41), om[0], "-", color=ORANGE, lw=2, label="重ね切り（束は平均6枚ごと）"); a.plot(range(1, 9), m, "-o", color=BLUE, ms=4, label="差しこみ切り（主な場）")
    a.set_ylim(0, 33); a.set_xlabel("切った回数"); a.set_ylabel("同じ絵の隣（組）"); a.legend(frameon=False, fontsize=9); a.set_title("重ね切りと並べる", fontsize=12)
    fig.suptitle("青い帯は、でたらめな山の平均から1割以内", y=1.0); fig.tight_layout()
    save(fig, "a3828_kinds_and_overhand.png", SRC + "。20,000個の山の平均。左の6.3倍より上は図の外")


if __name__ == "__main__":
    t = time.time(); main(); print("秒", round(time.time() - t, 1))
