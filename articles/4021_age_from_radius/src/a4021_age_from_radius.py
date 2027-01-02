"""4021 広がる速さが年ごとにばらつく輪の年を、いまの半径÷直前5年の平均の速さで見込む"""
import csv, json, time
from common import *

T0 = time.time()
AGES = (10, 30, 60)
RINGS = 100000
SPREAD = 0.3


def grow(rng, m=RINGS, n=60, sd=SPREAD, tie=0.0):
    """1年ごとの広がり（m）。tie は前の年に似る強さ。0より小さい広がりは0にする"""
    z = rng.standard_normal((m, n))
    if tie:
        for i in range(1, n):
            z[:, i] = tie * z[:, i - 1] + np.sqrt(1 - tie * tie) * z[:, i]
    return np.maximum(SPEED * (1 + sd * z), 0)


def miss(g, radius, age, last):
    """見込んだ年÷本当の年−1。last＝直前何年の平均で見込むか（0なら長い間の平均の速さを知っている）"""
    pace = g[:, age - last:age].mean(1) if last else SPEED
    with np.errstate(divide="ignore"):
        return radius[:, age - 1] / pace / age - 1


def numbers(e):
    a = np.abs(e)
    q = np.quantile(e, [0.1, 0.5, 0.9])
    return {"mean_abs_pct": 100 * a.mean(), "width_pct": 100 * width_of_mean(a) if np.isfinite(a).all() else None,
            "median_abs_pct": 100 * np.median(a), "over_20pct": 100 * (a > 0.2).mean(),
            "p10_pct": 100 * q[0], "p50_pct": 100 * q[1], "p90_pct": 100 * q[2]}


def by_age(g, last=5, ages=AGES):
    radius = g.cumsum(1)
    return {str(a): numbers(miss(g, radius, a, last)) for a in ages}


got = rounded(field_check())
out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
g = grow(np.random.default_rng([4021, 1]))
radius = g.cumsum(1)
out["main_last5"] = by_age(g)
out["known_pace"] = by_age(g, 0)
out["formula"] = {
    "known_pace": {str(a): 100 * SPREAD * float(np.sqrt(2 / np.pi / a)) for a in AGES},
    "rough_last5": {str(a): 100 * SPREAD * float(np.sqrt(2 / np.pi * (1 / 5 - 1 / a))) for a in AGES},
    "rough_last5_very_old": 100 * SPREAD * float(np.sqrt(2 / np.pi / 5))}
out["remake"] = {str(s): {a: v["mean_abs_pct"] for a, v in by_age(grow(np.random.default_rng([s, 1]))).items()} for s in range(402101, 402106)}
out["remake_range"] = {str(a): [min(v[str(a)] for v in out["remake"].values()), max(v[str(a)] for v in out["remake"].values())] for a in AGES}
more = [by_age(grow(np.random.default_rng([s, 1]))) for s in range(402111, 402121)]
out["million_rings"] = {str(a): float(np.mean([m[str(a)]["mean_abs_pct"] for m in more])) for a in AGES}

# 直前何年で見込むか
LASTS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30)
table = []
for last in LASTS:
    row = [last]
    for a in AGES:
        if last > a:
            row += ["", ""]
        else:
            d = numbers(miss(g, radius, a, last))
            row += [round_half_up(d["mean_abs_pct"], 4) if last > 2 else "", round_half_up(d["median_abs_pct"], 4)]
    table.append(row)
out["by_last"] = {str(r[0]): dict(zip([f"{k}_{a}" for a in AGES for k in ("mean", "median")], r[1:])) for r in table}
with open(RES / "by_last_years.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["直前何年"] + [f"{a}年目の{k}" for a in AGES for k in ("外れの平均(%)", "外れの真ん中(%)")])
    w.writerows(table)

# 年を細かく
curve = []
for a in range(5, 61):
    five, know = numbers(miss(g, radius, a, 5)), numbers(miss(g, radius, a, 0))
    curve.append([a, five["mean_abs_pct"], five["median_abs_pct"], know["mean_abs_pct"], 100 * SPREAD * np.sqrt(2 / np.pi / a), 100 * SPREAD * np.sqrt(2 / np.pi * (1 / 5 - 1 / a))])
with open(DATA / "miss_by_age.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["輪の年", "直前5年_平均(%)", "直前5年_真ん中(%)", "速さを知っている_平均(%)", "速さを知っている_式(%)", "直前5年_目安の式(%)"])
    w.writerows([[c[0]] + [round_half_up(v, 4) for v in c[1:]] for c in curve])

# 置き方を変える
VARIANTS = [("ばらつき1割", dict(sd=0.1)), ("ばらつき6割", dict(sd=0.6)), ("速い年が続きやすい（0.7）", dict(tie=0.7)), ("速い年と遅い年が入れかわりやすい（−0.5）", dict(tie=-0.5))]
out["variants"] = {}
for name, kw in VARIANTS:
    q = grow(np.random.default_rng([4021, 2]), **kw)
    out["variants"][name] = {"last5": by_age(q), "known_pace": by_age(q, 0)}
with open(RES / "variants.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["置き方", "見込み方"] + [f"{a}年目の{k}" for a in AGES for k in ("外れの平均(%)", "外れの真ん中(%)", "2割より外れる(%)")])
    for name, d in [("主な場", {"last5": out["main_last5"], "known_pace": out["known_pace"]})] + list(out["variants"].items()):
        for key, lab in (("last5", "直前5年"), ("known_pace", "長い間の平均の速さを知っている")):
            w.writerow([name, lab] + [round_half_up(d[key][str(a)][k], 4) for a in AGES for k in ("mean_abs_pct", "median_abs_pct", "over_20pct")])

SRC = "出典：作成者が置いた架空のデータ（記事4021）。架空の輪 10万（乱数の種 4021）"
c = np.array(curve)
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(c[:, 0], c[:, 1], color=ORANGE, lw=2.4); ax.plot(c[:, 0], c[:, 3], color=BLUE, lw=2.4)
ax.plot(c[:, 0], c[:, 4], color=INK, lw=1, ls=":"); ax.plot(c[:, 0], c[:, 5], color=INK, lw=1, ls=":")
for a in AGES:
    v5, v0 = out["main_last5"][str(a)]["mean_abs_pct"], out["known_pace"][str(a)]["mean_abs_pct"]
    ax.plot(a, v5, "o", color=ORANGE); ax.plot(a, v0, "o", color=BLUE)
    if a > 10:
        ax.annotate(f"{round_half_up(v5, 2):.2f}%", (a, v5), (0, 9), textcoords="offset points", ha="right" if a == 60 else "center", color=ORANGE)
        ax.annotate(f"{round_half_up(v0, 2):.2f}%", (a, v0), (0, 9), textcoords="offset points", ha="right" if a == 60 else "center", color=BLUE)
ax.text(12.5, 11.6, "直前5年の平均の速さで見込む", color=ORANGE); ax.text(33, 5.6, "長い間の平均の速さを知っている", color=BLUE)
ax.text(16, 1.0, "点線は式（オレンジの下は目安の式）", fontsize=9.5)
ax.set_xlim(0, 62); ax.set_ylim(0, 13); ax.set_xlabel("輪の本当の年（年目）"); ax.set_ylabel("見込んだ年の外れ（平均、%）")
ax.set_title("この場では、直前5年の速さで見込むと古い輪でも外れは縮まない")
save(fig, "a4021_miss_by_age.png", SRC)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
bins = np.arange(-60, 101, 4)
hist = []
for ax, a in zip(axs, AGES):
    for last, col, lab in ((0, BLUE, "平均の速さを知っている"), (5, ORANGE, "直前5年")):
        h = np.histogram(100 * miss(g, radius, a, last), bins)[0] / RINGS * 100
        ax.stairs(h, bins, color=col, lw=2, label=lab, fill=False)
        hist += [[a, lab, int(b), round_half_up(v, 4)] for b, v in zip(bins, h)]
    ax.axvline(0, color=INK, lw=0.8); ax.set_title(f"{a}年目の輪"); ax.set_xlabel("見込んだ年のずれ（%）"); ax.set_xlim(-50, 80)
axs[0].set_ylabel("輪の割合（%、4%刻み）"); axs[0].legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
save(fig, "a4021_spread_of_guess.png", SRC)
with open(DATA / "guess_histogram.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["輪の年", "見込み方", "ずれの始まり(%)", "輪の割合(%)"]); w.writerows(hist)

fig, ax = plt.subplots(figsize=(8, 4.4))
for a, mk, ls in ((30, "o", "-"), (60, "s", "--")):
    xs = [r[0] for r in table if r[0] >= 3]; ys = [out["by_last"][str(x)][f"mean_{a}"] for x in xs]
    ax.plot(xs, ys, ls, marker=mk, color=ORANGE, label=f"{a}年目の輪")
ax.axhline(10, color=INK, lw=0.9, ls=":"); ax.text(30.3, 10.2, "1割", ha="right")
ax.set_ylim(0, 16); ax.set_xlabel("直前何年の平均の速さで見込むか"); ax.set_ylabel("見込んだ年の外れ（平均、%）")
ax.legend(frameon=False); ax.set_title("この場では、直前6年以上で見ると30年目・60年目とも1割を切る")
save(fig, "a4021_by_last_years.png", SRC)
json.dump(rounded(out), open(RES / "a4021_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(rounded({k: v for k, v in out.items() if k != "field_check"}), ensure_ascii=False, indent=0)); print(out["field_check"]["all_equal"], time.time() - T0)
