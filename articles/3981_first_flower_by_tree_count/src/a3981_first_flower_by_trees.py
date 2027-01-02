"""3981 1本・10本・50本・200本の木を見ると、最初の1輪は林の平均の日より何日ずつ早いか"""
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


NO, N = 3981, (1, 10, 50, 200)
SRC = f"作成者が置いた架空の林（記事{NO}、乱数の種 {NO}）"


def early_days(rng, years=1000, flowers=FLOWERS, full=False, early=0., **k):
    """先頭の n 本を見る人の最初の1輪が、林の平均の日より何日早いか（年, 見る本数）"""
    out = []
    for _ in range(years):
        x = one_year(rng, flowers=flowers, **k)
        if early: x[0] -= early
        f = x.min(1); m = x.mean(); out.append([m - f[:n].min() for n in N])
    a = np.array(out)
    return a if full else a.mean(0)


def long_tail(rng, years=500):
    """木のずれの両端が長い形。1割の木だけ2.5倍に広げ、全体の標準偏差は3日のまま"""
    v = []
    for _ in range(years):
        b = np.where(rng.random(200) < .1, 2.5, np.sqrt((1 - .1 * 6.25) / .9)) * 3 * rng.standard_normal(200)
        x = b[:, None] + 2 * rng.standard_normal((200, 500)); f = x.min(1); v.append([x.mean() - f[:n].min() for n in N])
    return np.mean(v, 0)


def by_sum(n, tree_sd=TREE_SD, flower_sd=FLOWER_SD, flowers=FLOWERS):
    """乱数を使わない足し算：n 本の木の最初の1輪が、その年の日より平均何日早いか"""
    s = np.linspace(-8, 8, 1601); w = np.exp(-s * s / 2); w /= w.sum()
    x = np.arange(-45, 15, .02); g = np.linspace(-14, 14, 28001); F = below(g)
    late = np.zeros(len(x))                          # 1本の木の最初の1輪が x より遅い割合
    for a, b in zip(s, w): late += b * (1 - np.interp((x - tree_sd * a) / flower_sd, g, F)) ** flowers
    late = np.clip(late, 0, 1) ** n
    return -float(x[0] + (late[:-1] + late[1:]).sum() * .01)


def direct(years=100_000):
    """木ごとの最初の1輪だけを直に引く、別の作り"""
    r = R(398101, 9); g = np.linspace(-9, 9, 180001); F = below(g)
    tree = 3 * r.standard_normal((years, 200)); first = tree - 2 * np.interp(r.random((years, 200)) ** (1 / 500), F, g); m = tree.mean(1)
    return [band(m - first[:, :n].min(1)) for n in N]



def direct_split(t, years=100_000):
    """1万輪を t 本に分けたときの最初の1輪を、木ごとに直に引く、別の作り（その年の日より何日早いか）"""
    r = R(NO, 8, t); g = np.linspace(-9, 9, 360001); F = below(g); best = np.full(years, 99.)
    for _ in range(t):
        lowest = -np.expm1(np.log(r.random(years)) * t / 10000)   # その木のいちばん早い花が、花のずれの山の形の下から何割目か
        best = np.minimum(best, 3 * r.standard_normal(years) + 2 * np.interp(lowest, F, g))
    return band(-best)


def main():
    a = early_days(R(NO), full=True); rd = redo(early_days); big = direct(); sm = [r4(by_sum(n)) for n in N]
    out = {n: {"early_days": band(a[:, j]), "redo_low": rd["low"][j], "redo_high": rd["high"][j], "direct_100000_years": big[j], "sum_without_random": sm[j], "sd_by_year": r4(a[:, j].std()),
               "p5_p95": [r4(v) for v in np.quantile(a[:, j], [.05, .95], method="inverted_cdf")]} for j, n in enumerate(N)}
    step = {"1→10本": band(a[:, 1] - a[:, 0]), "10→50本": band(a[:, 2] - a[:, 1]), "50→200本": band(a[:, 3] - a[:, 2])}
    same = {"1本でも200本と同じ日の年（%）": r4(100 * (a[:, 0] == a[:, 3]).mean()), "50本で200本と同じ日の年（%）": r4(100 * (a[:, 2] == a[:, 3]).mean())}
    var = {}
    for nm, k in (("木のずれ1.5日", dict(tree_sd=1.5)), ("木のずれ5日", dict(tree_sd=5.)), ("花のずれ1日", dict(flower_sd=1.)), ("花のずれ3日", dict(flower_sd=3.)), ("1本50輪", dict(flowers=50)),
                  ("1本5,000輪", dict(flowers=5000, years=200)), ("10日早い木が1本まざる（いつも見る木）", dict(early=10.))):
        var[nm] = [r4(v) for v in early_days(R(NO, 2), **{"years": 500, **k})]
    var["木のずれの両端が長い形"] = [r4(v) for v in long_tail(R(NO, 4))]
    r = R(NO, 3); split = {t: band([-one_year(r, t, 10000 // t).min() for _ in range(500)]) for t in (1, 20, 200)}
    split_sum = {t: r4(by_sum(t, flowers=10000 // t)) for t in split}; split_big = {t: direct_split(t) for t in split}
    # 何日かおきに見に行く。始めの日時はでたらめ。気づくのは、最初の1輪が開いたあとの初めの回
    r = R(NO, 5); u = r.random((1000, 1)); gap = {}
    for g in (1, 2, 3):
        late = np.ceil((-a - 0) / g - u) * g + u * g + a   # 林の平均の日を0とした日どうし
        assert (late >= -1e-9).all() and (late < g + 1e-9).all()
        gap[g] = {"delay_days": [band(late[:, j]) for j in range(4)], "noticed_early_days": [band(a[:, j] - late[:, j]) for j in range(4)]}
    dump(NO, {"main": out, "steps": step, "same_day": same, "variants": var, "ten_thousand_flowers": {"counted": split, "direct_100000_years": split_big, "sum_without_random": split_sum}, "every_g_days": gap})
    write_csv(RES / "by_trees.csv", ["見る木（本）", "早い日数", "±1.96×標準誤差", "作り直し5通りの小さい値", "作り直し5通りの大きい値", "10万年の値", "乱数なしの足し算", "年ごとの標準偏差"],
              [[n, *v["early_days"], v["redo_low"], v["redo_high"], v["direct_100000_years"][0], v["sum_without_random"], v["sd_by_year"]] for n, v in out.items()])
    write_csv(RES / "variants.csv", ["変えた決まり"] + [f"{n}本（日）" for n in N], [[k, *v] for k, v in var.items()])
    write_csv(DATA / "early_by_year.csv", ["年"] + [f"{n}本（日）" for n in N], [[y + 1] + [r4(v) for v in a[y]] for y in range(len(a))])

    # 図1：見る木の数と早い日数
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = np.arange(4); v = [out[n]["early_days"][0] for n in N]
    ax.bar(x, v, .55, color=ORANGE, label="最初の1輪が早い日数（1,000年の平均）")
    ax.vlines(x + .36, rd["low"], rd["high"], color=GRAY, lw=5, label="種を変えた5通りの幅"); ax.plot(x, sm, "o", color=INK, ms=6, label="乱数を使わない足し算の値")
    for i in range(4): ax.text(i, v[i] + .7, f"{t1(v[i])}日", ha="center", fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}本" for n in N]); ax.set_xlabel("見る木の数"); ax.set_ylabel("林の平均の日より早い日数"); ax.set_ylim(0, 20); ax.legend(frameon=False, loc="upper left")
    ax.set_title("見る木が多いほど、最初の1輪は早く見つかる"); save(fig, f"a{NO}_early_by_trees.png", SRC + "。木のずれ3日・花のずれ2日・1本500輪")

    # 図2：1つの年の200本（4つの本数とも、平均の日数にいちばん近い年）
    y = int(np.abs(a - a.mean(0)).max(1).argmin()); r = R(NO)
    for _ in range(y + 1): xx = one_year(r)
    f = xx.min(1) - xx.mean(); fig, ax = plt.subplots(figsize=(8.4, 5)); no = np.arange(1, 201)
    ax.scatter(f, no, s=14, color=LIGHT, label="木1本ずつの最初の1輪"); ax.axvline(0, color=INK, ls=":", lw=1.3, label="林の平均の日")
    for i, n in enumerate(N):
        j = int(f[:n].argmin()); ax.plot([f[j]] * 2, [1, n], color=ORANGE, lw=1.6); ax.scatter(f[j], no[j], s=60, color=ORANGE, zorder=4, label="見る木の中でいちばん早い1輪" if i == 0 else None)
        ax.text(f[j] - .25, n + 2, f"{n}本：{t1(-f[j])}日早い", ha="right", va="bottom", fontsize=10, zorder=5, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xlim(-21, 3.5); ax.set_ylim(-3, 222); ax.set_xlabel("林の平均の日から数えた日"); ax.set_ylabel("木の番号（1番から順に見る）"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, fontsize=9.5)
    ax.set_title("見る木を足すと、ときどきもっと早い木が入ってくる"); save(fig, f"a{NO}_one_year.png", SRC + f"。4つの日数がどれも平均に近い年（{y + 1}年目）", y=-.1)

    # 図3：同じ1万輪の分かれ方と、置き方を変えた値
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.7), gridspec_kw=dict(width_ratios=[1, 1.5])); ax = axs[0]; v = [split[t][0] for t in split]
    ax.bar(range(3), v, .55, color=ORANGE, yerr=[split[t][1] for t in split], error_kw=dict(ecolor=INK, capsize=4)); ax.plot(np.arange(3) + .36, [split_big[t][0] for t in split], "o", color=INK, ms=5, label="別の作りで10万年の値"); ax.legend(frameon=False, loc="upper left")
    for i, u_ in enumerate(v): ax.text(i, u_ + .5, f"{t1(u_)}日", ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(["1本に\n10,000輪", "20本に\n500輪ずつ", "200本に\n50輪ずつ"]); ax.set_ylim(0, 22); ax.set_ylabel("その年の日より早い日数"); ax.set_title("同じ1万輪でも、分かれる本数で違う")
    ax = axs[1]
    for nm, ls, mk in (("木のずれ5日", "--", "s"), ("木のずれ1.5日", ":", "v"), ("10日早い木が1本まざる（いつも見る木）", "-.", "D")): ax.plot(range(4), var[nm], ls=ls, marker=mk, color=GRAY, lw=2, label=nm)
    ax.plot(range(4), [out[n]["early_days"][0] for n in N], color=ORANGE, marker="o", lw=2.8, label="主な場（木のずれ3日）")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{n}本" for n in N]); ax.set_xlabel("見る木の数"); ax.set_ylabel("林の平均の日より早い日数"); ax.set_ylim(0, 22); ax.legend(frameon=False, loc="lower right"); ax.set_title("木のずれと、早い木の有無で変わる")
    fig.tight_layout(); save(fig, f"a{NO}_split_and_variants.png", SRC + "。左の線は±1.96×標準誤差（500年）")


if __name__ == "__main__":
    main()
