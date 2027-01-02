"""3991：1日だけの写真でつぼみの割合を数えて林の平均の日を見込むと、早い時期・見ごろ・散り始めで平均何日ずつ外れるか"""
import csv, json
from statistics import NormalDist
from common import *

NO, DAY = 3991, (-5., 0., 3.5, 7., 10.)
NAME = ("5日前", "当日", "3.5日あと", "7日あと", "10日あと")
SOURCE = "作成者が置いた架空のデータ（記事3991）"
Q = NormalDist().inv_cdf
R = lambda v: round_half_up(v, 4)


def mean_ci(x):
    return float(np.mean(x)), 1.96 * float(np.std(x, ddof=1)) / sqrt(len(x))


def photos(rng, runs, day, trees=20, fl=20, tree_sd=TREE_SD, wrong=1., by="bud", zero=.5, forest=False):
    """写真 runs 枚。返り値：見込みの外れ（日。＋は遅い側）、つぼみの割合、つぼみ0か、散った花0か
    0輪は zero 輪、全部のときは 全部−zero 輪と見て、割合に当たるずれを式の逆から出す"""
    n = trees * fl
    tr = tree_sd * rng.standard_normal((runs, trees, 1))
    x = (tr + FLOWER_SD * rng.standard_normal((runs, trees, fl))).reshape(runs, -1)
    sd = sqrt(tree_sd ** 2 + FLOWER_SD ** 2) * wrong; bud = (x > day).sum(1); fall = (x + LIFE <= day).sum(1)
    inv = np.array([Q((j if 0 < j < n else (zero if j == 0 else n - zero)) / n) for j in range(n + 1)])
    e = day + sd * inv[bud]; f = day - LIFE - sd * inv[fall]
    if by == "fall": e = f
    if by == "both": e = np.where(abs(bud - n / 2) < abs(fall - n / 2), e, f)
    if forest:       # 物差しを、写真に写らない180本も入れた林200本の平均の日にする
        e = e - (tr[:, :, 0].sum(1) + tree_sd * sqrt(TREES - trees) * rng.standard_normal(runs)) / TREES
    return e, bud / n, bud == 0, fall == 0


def errors(rng, runs=4000, **k):
    return [abs(photos(rng, runs, d, **k)[0]).mean() for d in DAY]


def table(name, head, rows):
    with open(name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


raw = field_check(); got = rounded(raw)
out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
assert got == FIELD_EXPECTED

# ---- 主な値：2万枚 ----
rng = np.random.default_rng(NO); main = {}; keep = {}
for nm, d in zip(NAME, DAY):
    e, s, z, f0 = photos(rng, 20000, d); m, c = mean_ci(abs(e)); keep[nm] = e
    main[nm] = {"error_days": R(m), "ci": R(c), "bias_days": R(e.mean()), "bud_pct": R(100 * s.mean()), "bud_zero_pct": R(100 * z.mean()), "fallen_zero_pct": R(100 * f0.mean()),
                "over1day_pct": R(100 * (abs(e) > 1).mean()), "over2days_pct": R(100 * (abs(e) > 2).mean())}
out["main"] = main
re = np.array([errors(np.random.default_rng([NO * 100 + i, 1])) for i in range(1, 6)])
out["remake"] = {nm: {"low": R(re[:, j].min()), "high": R(re[:, j].max())} for j, nm in enumerate(NAME)}
rng = np.random.default_rng([399101, 9]); out["two_hundred_thousand"] = {}
for nm, d in zip(NAME, DAY):
    e = np.concatenate([photos(rng, 20000, d)[0] for _ in range(10)]); m, c = mean_ci(abs(e)); out["two_hundred_thousand"][nm] = {"error_days": R(m), "ci": R(c), "bias_days": R(e.mean())}

# ---- 決まりを変える（4,000枚。200輪だけ1,000枚） ----
V = [("広がりを0.7倍に置く", dict(wrong=.7)), ("広がりを1.1倍に置く", dict(wrong=1.1)), ("広がりを1.2倍に置く", dict(wrong=1.2)), ("広がりを1.3倍に置く", dict(wrong=1.3)),
     ("1本×400輪", dict(trees=1, fl=400)), ("5本×80輪", dict(trees=5, fl=80)), ("10本×40輪", dict(trees=10, fl=40)), ("100本×4輪", dict(trees=100, fl=4)), ("20本×200輪", dict(fl=200, runs=1000)),
     ("木のずれ1.5日", dict(tree_sd=1.5)), ("木のずれ5日", dict(tree_sd=5.)),
     ("散った花で見込む", dict(by="fall")), ("半分に近い方で見込む", dict(by="both")),
     ("つぼみ0を0.25輪と見る", dict(zero=.25)), ("つぼみ0を0.9輪と見る", dict(zero=.9)), ("林200本の平均の日で測る", dict(forest=True))]
out["variants"] = {}
for nm, k in V: out["variants"][nm] = {n2: R(x) for n2, x in zip(NAME, errors(np.random.default_rng([NO, 2]), **k))}
out["variants"]["もと（同じ枚数・種）"] = {n2: R(x) for n2, x in zip(NAME, errors(np.random.default_rng([NO, 2])))}

# ---- 別の作り：林の平均の日の候補を半分ずつ絞って見込む（3,000枚） ----
r = np.random.default_rng([NO, 7]); out["halving_check"] = {}
for nm, d in zip(NAME[:4], DAY[:4]):
    e = []
    for _ in range(3000):
        b = min(max(int((one_year(r, 20, 20) > d).sum()), .5), 399.5) / 400; lo, hi = -30., 30.
        for _ in range(45):
            m = (lo + hi) / 2
            if .5 * (1 + erf((m - d) / sqrt(26))) < b: lo = m
            else: hi = m
        e.append(abs(m))
    m, c = mean_ci(e); out["halving_check"][nm] = {"error_days": R(m), "ci": R(c)}

(RES / "a3991_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
table(RES / "changed_rules.csv", ["置き方", *[f"外れ_{n}_日" for n in NAME]], [["もと（2万枚）", *(main[n]["error_days"] for n in NAME)], *[[k, *(x[n] for n in NAME)] for k, x in out["variants"].items()]])
table(DATA / "first_300_photos.csv", ["写真", *[f"見込みの外れ_{n}_日" for n in NAME[:4]]], [[i + 1, *(R(keep[n][i]) for n in NAME[:4])] for i in range(300)])

# ---- 図 ----
t = np.arange(-12, 18.01, .1); w = sqrt(TREE_SD ** 2 + FLOWER_SD ** 2); bud = 100 * (1 - below(t / w)); fall = 100 * below((t - LIFE) / w)
fig, ax = plt.subplots(figsize=(8.2, 4.5))
ax.stackplot(t, bud, 100 - bud - fall, fall, colors=[PURPLE, BLUE, BROWN], labels=["つぼみ", "開いた花", "散った花"], lw=0)
for d, nm in ((-5, "早い時期"), (3.5, "見ごろ"), (7, "散り始め")):
    ax.axvline(d, color="white", lw=2); ax.axvline(d, color=INK, lw=1, ls="--"); b = 100 * (1 - float(below(d / w)))
    ax.text(d, 103, f"{nm}\nつぼみ{round_half_up(b, 1)}%", ha="center" if d != 7 else "left", va="bottom", fontsize=9.5)
ax.set(xlim=(-12, 18), ylim=(0, 100), xlabel="林の平均の日から数えた日", ylabel="林の花のうち（%）"); ax.set_title("写真を撮る日で、つぼみの残りは大きく違う（式の値）", pad=42)
ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=10, loc="center left"); save(fig, "a3991_buds_open_fallen.png", SOURCE)

J = [0, 2, 3]; X = np.arange(3); LAB = ["早い時期\n（5日前）", "見ごろ\n（3.5日あと）", "散り始め\n（7日あと）"]
fig, ax = plt.subplots(figsize=(8.2, 4.7)); y = [main[NAME[j]]["error_days"] for j in J]
ax.bar(X, y, .5, color=BLUE, label="広がりを正しく置いた見込み")
for x, z in zip(X, y): ax.text(x, .06, f"{z:.2f}日", ha="center", color="white", fontsize=11)
for nm, mk, dx in (("0.7", "v", -.15), ("1.1", "o", -.05), ("1.2", "s", .05), ("1.3", "^", .15)):
    q = [out["variants"][f"広がりを{nm}倍に置く"][NAME[j]] for j in J]; ax.plot(X + dx, q, mk, color=GRAY if nm != "1.3" else INK, ms=8, ls="none", label=f"広がりを{nm}倍に置き違え")
    if nm in ("1.3",):
        for x, z in zip(X, q): ax.text(x + .22, z, f"{z:.2f}", va="center", fontsize=10)
ax.set(xticks=X, xticklabels=LAB, ylim=(0, 3.3), ylabel="林の平均の日からの外れ（日の平均）", title="散り始めの写真は、広がりの置き違いでいちばん大きく外れる")
ax.legend(frameon=False, fontsize=9.5, loc="upper left"); save(fig, "a3991_error_by_photo_day.png", SOURCE)

fig, ax = plt.subplots(figsize=(8.2, 4.6)); K = ("1本×400輪", "5本×80輪", "10本×40輪", "もと（同じ枚数・種）", "100本×4輪"); X = np.arange(5)
for j, nm, c, ls, mk in ((0, "早い時期（5日前）", LIGHT, "-", "o"), (2, "見ごろ（3.5日あと）", BLUE, "-", "s"), (3, "散り始め（7日あと）", BLUE, "--", "^")):
    ax.plot(X, [out["variants"][k][NAME[j]] for k in K], ls=ls, marker=mk, color=c, lw=2, label=nm)
ax.set(xticks=X, xticklabels=["1本×400輪", "5本×80輪", "10本×40輪", "20本×20輪", "100本×4輪"], xlim=(-.35, 4.35), ylim=(0, 4.6), xlabel="写真に写る木と花（どれも400輪）", ylabel="外れ（日の平均）", title="同じ400輪でも、写る木が多いほど外れは小さい")
ax.legend(frameon=False, fontsize=10); save(fig, "a3991_trees_in_photo.png", SOURCE)
print("済み")
