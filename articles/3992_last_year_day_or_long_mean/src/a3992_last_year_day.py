"""3992：去年いちばん咲いた日と同じ日に行くのと、長い年の平均の日に行くのとで、行った日に開いている花は何%か"""
import csv, json
from common import *

NO, SY = 3992, (2., 4., 6.)
SOURCE = "作成者が置いた架空のデータ（記事3992）"
R = lambda v: round_half_up(v, 4)
t = times()


def pct(b):
    b = np.asarray(b, float).ravel()
    return 100 * float(b.mean()), 196 * float(b.std(ddof=1)) / sqrt(b.size)


def forests(rng, years, life=LIFE, **k):
    """年の日を0とした林の、時刻ごとの開いた割合（年, 時刻）"""
    return np.array([open_share(one_year(rng, **k), life) for _ in range(years)])


def visits(rng, C, sy, K=200000, stay=0., back=1, mid=False):
    """K 年分。返り値：前の back 年の平均の日に行った日の割合、長い平均の日に行った日の割合（mid なら、2つの日の真ん中に行った割合も）
    stay＝前の年のずれが残る割合。乱数の順：前の年から今年までのずれ、林の割り当て"""
    pk = t[C.argmax(1)]; m = pk.mean(); y = np.empty((K, back + 1)); y[:, 0] = rng.standard_normal(K)
    for i in range(1, back + 1): y[:, i] = stay * y[:, i - 1] + sqrt(1 - stay ** 2) * rng.standard_normal(K)
    y *= sy; j = rng.integers(0, len(C), (K, back + 1)); last = (y[:, :-1] + pk[j[:, :-1]]).mean(1); out = []
    for day in (last, np.full(K, m)) + (((last + m) / 2,) if mid else ()):
        q = np.clip(np.floor((day - y[:, -1] - LO) / STEP + .5).astype(int), 0, C.shape[1] - 1); out.append(C[j[:, -1], q])
    return out


def table(name, head, rows):
    with open(name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


raw = field_check(); got = rounded(raw)
out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
assert got == FIELD_EXPECTED

# ---- 主な値：林400年分、20万年ずつ ----
C = forests(np.random.default_rng(NO), 400); pk = t[C.argmax(1)]
out["best_day"] = {"share_pct": R(100 * C.max(1).mean()), "long_mean_day": R(pk.mean()), "sd": R(pk.std())}
z = np.random.default_rng([NO, 6]).standard_normal(400000); W = np.hypot(TREE_SD, FLOWER_SD)
f = lambda u: below((u + LIFE / 2) / W) - below((u - LIFE / 2) / W)     # ずれ u 日で行った日の割合（式）
rule = lambda sd: 100 * float(f(sd * z).mean())                         # ずれの標準偏差が sd のときの平均
r = np.random.default_rng([NO, 1]); main = {}
for sy in SY:
    a, b = visits(r, C, sy); d = pct(b - a)
    main[f"sd{sy:.0f}"] = {"last_year": R(pct(a)[0]), "last_year_ci": R(pct(a)[1]), "long_mean": R(pct(b)[0]), "long_mean_ci": R(pct(b)[1]), "gap": R(d[0]), "gap_ci": R(d[1]),
                           "last_year_under_half": R(100 * (a < .5).mean()), "long_mean_under_half": R(100 * (b < .5).mean()), "last_year_better_pct": R(100 * (a > b).mean()),
                           "last_year_rule": R(rule(sy * sqrt(2))), "long_mean_rule": R(rule(sy))}
    if sy == 4: table(DATA / "first_300_years_sd4.csv", ["年", "去年の日に行った割合_%", "長い平均の日に行った割合_%"], [[i + 1, R(100 * a[i]), R(100 * b[i])] for i in range(300)])
out["main"] = main

# ---- 作り直し5通り（林200年分から） ----
re = []
for i in range(1, 6):
    r = np.random.default_rng([NO * 100 + i, 1]); c = forests(r, 200); re.append([100 * s.mean() for sy in SY for s in visits(r, c, sy)])
re = np.array(re)
out["remake"] = {f"sd{sy:.0f}": {"last_year": [R(re[:, 2 * i].min()), R(re[:, 2 * i].max())], "long_mean": [R(re[:, 2 * i + 1].min()), R(re[:, 2 * i + 1].max())]} for i, sy in enumerate(SY)}
# ---- 回数を増やした値：林2,000年分、200万年ずつ ----
r = np.random.default_rng([399201, 9]); c = forests(r, 2000); out["two_million"] = {}
for sy in SY:
    s = np.array([[100 * x.mean() for x in visits(r, c, sy)] for _ in range(10)]).mean(0); out["two_million"][f"sd{sy:.0f}"] = {"last_year": R(s[0]), "long_mean": R(s[1])}
out["two_million"]["best_day_pct"] = R(100 * c.max(1).mean()); del c

# ---- 前の何年の平均なら足りるか ----
YEARS = (1, 2, 3, 5, 10); out["mean_of_years"] = {}; far = {}
for n in YEARS:
    r = np.random.default_rng([NO, 2]); far[n] = []
    for sy in SY: a, b = visits(r, C, sy, back=n); far[n].append((100 * a.mean(), 100 * b.mean()))
for i, sy in enumerate(SY):
    lo, hi = far[1][i][0], main[f"sd{sy:.0f}"]["long_mean"]
    out["mean_of_years"][f"sd{sy:.0f}"] = {f"years{n}": {"pct": R(far[n][i][0]), "rule": R(rule(sy * sqrt(1 + 1 / n))), "gap_closed_pct": R(100 * (far[n][i][0] - lo) / (hi - lo))} for n in YEARS}

# ---- 年のずれが次の年へ残る場 ----
STAY = (0., .3, .5, .7, .9); out["stay"] = {}
for s in STAY:
    r = np.random.default_rng([NO, 3]); q = {}
    for sy in SY:
        a, b, m = visits(r, C, sy, stay=s, mid=True)
        q[f"sd{sy:.0f}"] = {"last_year": R(100 * a.mean()), "long_mean": R(100 * b.mean()), "halfway": R(100 * m.mean()), "last_minus_mean": R(pct(a - b)[0]), "last_minus_mean_ci": R(pct(a - b)[1]),
                            "last_year_rule": R(rule(sy * sqrt(2 * (1 - s)))), "halfway_rule": R(rule(sy * sqrt(1.25 - s)))}
    out["stay"][f"stay{s}"] = q
out["stay_mean_of_years_sd4"] = {}
for s in (.5, .7, .9):
    out["stay_mean_of_years_sd4"][f"stay{s}"] = {f"years{n}": R(100 * visits(np.random.default_rng([NO, 13]), C, 4., stay=s, back=n)[0].mean()) for n in YEARS}

# ---- 置き方を変える（林200年分） ----
out["variants"] = {}
for nm, sd, k in (("もつ日数4日", 4, dict(life=4)), ("もつ日数10日", 4, dict(life=10)), ("木のずれ5日", 5, dict(tree_sd=5.))):
    r = np.random.default_rng([NO, sd]); c = forests(r, 200, **k); out["variants"][nm] = {}
    for sy in SY: a, b = visits(r, c, sy); out["variants"][nm][f"sd{sy:.0f}"] = {"last_year": R(100 * a.mean()), "long_mean": R(100 * b.mean())}

# ---- 別の作り：1年ずつ林を引き、行った時刻に開いている花を数える（3,000年ずつ） ----
r = np.random.default_rng([NO, 9]); F = [one_year(r) for _ in range(150)]; p = [t[open_share(x).argmax()] for x in F]; mid = np.mean(p); out["count_each_flower"] = {}
for sy in SY:
    o = []
    for _ in range(3000):
        i, j = r.integers(0, 150, 2); a, b = sy * r.standard_normal(2); x = F[j]; o.append([((x <= d) & (d < x + LIFE)).mean() for d in (a + p[i] - b, mid - b)])
    o = np.array(o); out["count_each_flower"][f"sd{sy:.0f}"] = {"last_year": R(pct(o[:, 0])[0]), "last_year_ci": R(pct(o[:, 0])[1]), "long_mean": R(pct(o[:, 1])[0]), "long_mean_ci": R(pct(o[:, 1])[1])}

(RES / "a3992_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
table(RES / "shift_stays.csv", ["去年のずれが残る割合", "年のずれ_日", "去年の日_%", "長い平均の日_%", "真ん中の日_%"], [[s, sy, *(out["stay"][f"stay{s}"][f"sd{sy:.0f}"][k] for k in ("last_year", "long_mean", "halfway"))] for s in STAY for sy in SY])
table(RES / "mean_of_years.csv", ["前の何年の平均か", "年のずれ_日", "行った日の割合_%", "式の値_%", "去年と長い平均の差を埋めた割合_%"], [[n, sy, *(out["mean_of_years"][f"sd{sy:.0f}"][f"years{n}"][k] for k in ("pct", "rule", "gap_closed_pct"))] for sy in SY for n in YEARS])

# ---- 図 ----
X = np.arange(3); LAB = [f"{sy:.0f}日" for sy in SY]
fig, ax = plt.subplots(figsize=(7.8, 4.6))
for k, (c, nm, key) in enumerate(((ORANGE, "去年いちばん咲いた日", "last_year"), (GREEN, "長い年の平均の日", "long_mean"))):
    y = [main[f"sd{sy:.0f}"][key] for sy in SY]; ax.bar(X + (k - .5) * .36, y, .34, color=c, label=nm)
    for x, q in zip(X, y): ax.text(x + (k - .5) * .36, q - 1.5, f"{q:.1f}", ha="center", va="top", color="white", fontsize=10.5)
ax.axhline(out["best_day"]["share_pct"], color=BLUE, lw=1.6, label="その年のいちばん開いた日"); ax.axhline(50, color=GRAY, lw=1.2, ls="--", label="5割の線")
ax.set(xticks=X, xticklabels=LAB, ylim=(0, 88), xlabel="年のずれ（標準偏差）。去年のずれは今年に残らない", ylabel="行った日に開いている花（%の平均）", title="年ごとに別々にずれる場では、長い平均の日の方が多く咲いている")
ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper right"); save(fig, "a3992_last_year_or_mean.png", SOURCE)

fig, axs = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
for ax, sy in zip(axs, SY):
    g = lambda k: [out["stay"][f"stay{s}"][f"sd{sy:.0f}"][k] for s in STAY]
    ax.plot(STAY, g("last_year"), "-o", color=ORANGE, lw=2, label="去年の日"); ax.plot(STAY, g("long_mean"), "-s", color=GREEN, lw=2, label="長い平均の日"); ax.plot(STAY, g("halfway"), "--", marker="D", ms=5, color=GRAY, lw=1.6, label="2つの真ん中の日")
    ax.set(xticks=STAY, ylim=(0, 75), xlabel="去年のずれが今年に残る割合", title=f"年のずれ{sy:.0f}日")
axs[0].set_ylabel("行った日に開いている花（%の平均）"); axs[0].legend(frameon=False, fontsize=10, loc="lower left")
fig.suptitle("去年のずれが半分より多く残る場では、去年の日の方が多く咲いている", fontsize=13); fig.tight_layout(); save(fig, "a3992_shift_stays.png", SOURCE)

fig, ax = plt.subplots(figsize=(7.8, 4.6)); X = np.arange(len(YEARS) + 1)
for sy, mk in zip(SY, ("o", "s", "^")):
    q = out["mean_of_years"][f"sd{sy:.0f}"]; y = [main[f"sd{sy:.0f}"]["last_year"]] + [q[f"years{n}"]["pct"] for n in YEARS[1:]] + [main[f"sd{sy:.0f}"]["long_mean"]]
    ax.plot(X, y, color=GREEN, lw=1.8, marker=mk, ms=7); ax.plot(0, y[0], mk, color=ORANGE, ms=9)
    for x, v in zip(X, y): ax.text(x, v + 1.5, f"{v:.1f}", ha="center", fontsize=9.5)
    ax.text(X[-1] + .25, y[-1], f"年のずれ\n{sy:.0f}日", va="center", fontsize=10)
ax.set(xticks=X, xticklabels=["1年\n（去年）", "2年", "3年", "5年", "10年", "長い平均"], xlim=(-.4, 6), ylim=(0, 70), xlabel="前の何年の平均の日に行くか", ylabel="行った日に開いている花（%の平均）", title="ずれが残らない場では、前の3年の平均で、長い平均との差の約6割が埋まる"); ax.title.set_fontsize(12)
save(fig, "a3992_mean_of_years.png", SOURCE)
print("済み")
