"""3989：決めた見本の木1本・3本・10本で2つの年の早い遅いを決めると、林の平均と逆になる組は何%か"""
import csv, json
from common import *

NO, N, OWN = 3989, (1, 3, 10), (0., .5, .9)
SOURCE = "作成者が置いた架空のデータ（記事3989）"
R = lambda v: round_half_up(v, 4)


def pct(b):
    """割合（%）と、±1.96×標準誤差"""
    b = np.asarray(b, float).ravel()
    return 100 * float(b.mean()), 196 * float(b.std(ddof=1)) / sqrt(b.size)


def pairs(rng, k, own=0., ysd=3., tree_sd=TREE_SD):
    """2つの年の組。返り値：年の日（組, 2）、林の平均の日（組, 2）、見本10本の木の日（組, 2, 10）
    木の日＝500輪の5割が開いた日。真ん中の花のずれは、標準偏差 2×√(π÷2)÷√500＝0.1121日の1つの数で置く。
    乱数の順：年の日、木のくせ（10本）、その年だけのずれ（10本×2年）、残り190本のくせの和、同じくその年だけのずれの和、真ん中の花のずれ"""
    day = ysd * rng.standard_normal((k, 2))
    fix = tree_sd * sqrt(own) * rng.standard_normal((k, 1, 10))
    e = tree_sd * sqrt(1 - own) * rng.standard_normal((k, 2, 10))
    rest = tree_sd * sqrt(own) * rng.standard_normal((k, 1)) * sqrt(190) + tree_sd * sqrt(1 - own) * sqrt(190) * rng.standard_normal((k, 2))
    tree = fix + e
    true = day + (tree.sum(2) + rest) / TREES
    return true, day[:, :, None] + tree + FLOWER_SD * sqrt(np.pi / 2 / FLOWERS) * rng.standard_normal(tree.shape)


def wrong(true, look, unit=False):
    """本数ごとの、逆になった組・同じ日になった組（真偽）"""
    out = []
    for n in N:
        x = look[:, :, :n].mean(2)
        x = np.floor(x) if unit else x
        out.append((wrong_order(true[:, 0], true[:, 1], x[:, 0], x[:, 1]), x[:, 0] == x[:, 1]))
    return out


def rule(own, n, ysd=3., tree_sd=TREE_SD):
    """式の目安：外れの標準偏差÷年の日の標準偏差 の角度÷π（%）"""
    return 100 / np.pi * np.arctan(tree_sd * sqrt((1 - own) / n) / ysd)


def rule_fine(own, n):
    """細かい式：見本の木も林の200本に入ること、500輪の真ん中のずれを入れる（%）"""
    v = TREE_SD ** 2 * (1 - own)
    return 100 / np.pi * np.arctan(sqrt(v * (1 / n - 1 / TREES) + FLOWER_SD ** 2 * np.pi / 2 / FLOWERS / n) / sqrt(9 + v / TREES))


def table(name, head, rows):
    with open(name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


raw = field_check(); got = rounded(raw)
out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
assert got == FIELD_EXPECTED

# ---- 主な値：20万組、木のくせ0・半分・9割 ----
main = {}
for own in OWN:
    t, x = pairs(np.random.default_rng(NO), 200000, own); a = wrong(t, x); d = abs(t[:, 0] - t[:, 1])
    main[f"own{own}"] = {f"n{n}": {"wrong_pct": R(pct(w)[0]), "ci": R(pct(w)[1]), "rule": R(rule(own, n)), "rule_fine": R(rule_fine(own, n)),
                                  "gap_under1": R(100 * w[d < 1].mean()), "gap_1to3": R(100 * w[(d >= 1) & (d < 3)].mean()), "gap_over3": R(100 * w[d >= 3].mean())}
                         for n, (w, _) in zip(N, a)}
    if own == 0:
        out["share_of_pairs_by_gap"] = {"under1": R(100 * (d < 1).mean()), "from1to3": R(100 * ((d >= 1) & (d < 3)).mean()), "over3": R(100 * (d >= 3).mean())}
out["main"] = main

# ---- 作り直し5通り（10万組ずつ）。3つのくせを同じ乱数の続きで引く ----
re = np.empty((5, 3, 3))
for i in range(5):
    r = np.random.default_rng([NO * 100 + i + 1, 1])
    for j, own in enumerate(OWN):
        re[i, j] = [100 * w.mean() for w, _ in wrong(*pairs(r, 100000, own))]
out["remake"] = {f"own{own}": {f"n{n}": {"low": R(re[:, j, m].min()), "high": R(re[:, j, m].max())} for m, n in enumerate(N)} for j, own in enumerate(OWN)}

# ---- 回数を増やした値：200万組 ----
out["two_million"] = {}
for own in OWN:
    r = np.random.default_rng([398901, 9]); hit = np.zeros(3)
    for _ in range(20):
        hit += [w.sum() for w, _ in wrong(*pairs(r, 100000, own))]
    p = hit / 2e6
    out["two_million"][f"own{own}"] = {f"n{n}": {"wrong_pct": R(100 * p[m]), "ci": R(196 * sqrt(p[m] * (1 - p[m]) / 2e6))} for m, n in enumerate(N)}

# ---- 日の単位で書く（切り捨て） ----
out["whole_day"] = {}
for own in OWN:
    t, x = pairs(np.random.default_rng(NO), 200000, own)
    out["whole_day"][f"own{own}"] = {f"n{n}": {"wrong_pct": R(100 * w.mean()), "same_day_pct": R(100 * s.mean()), "right_pct": R(100 - 100 * w.mean() - 100 * s.mean()),
                                              "wrong_if_coin_pct": R(100 * w.mean() + 50 * s.mean())} for n, (w, s) in zip(N, wrong(t, x, True))}


# ---- くせ9割で、毎年ちがう木を選ぶ ----
def other_trees(rng, k):
    """くせも含めた木のずれを毎年新しく引く。本当の前後は年の日の前後で見る"""
    day = 3 * rng.standard_normal((k, 2))
    return [100 * wrong_order(day[:, 0], day[:, 1], *(day + 3 / sqrt(n) * rng.standard_normal(day.shape)).T).mean() for n in N]


v = other_trees(np.random.default_rng([NO, 4]), 200000)
w = np.array([other_trees(np.random.default_rng([NO * 100 + i, 4]), 100000) for i in range(1, 6)])
out["other_trees_own0.9"] = {f"n{n}": {"wrong_pct": R(v[m]), "remake_low": R(w[:, m].min()), "remake_high": R(w[:, m].max())} for m, n in enumerate(N)}
# 林の200本にくせを持たせ、1年目は先頭の n 本、2年目は次の n 本を見る作り（4万組）
r = np.random.default_rng([NO, 14]); hit = np.zeros((2, 3)); K = 40000
for _ in range(20):
    k = K // 20; fix = 3 * sqrt(.9) * r.standard_normal((k, 200)); day = 3 * r.standard_normal((k, 2))
    tr = [day[:, [y]] + fix + 3 * sqrt(.1) * r.standard_normal((k, 200)) for y in (0, 1)]
    for m, n in enumerate(N):
        for q, second in enumerate((slice(0, n), slice(n, 2 * n))):
            hit[q, m] += wrong_order(tr[0].mean(1), tr[1].mean(1), tr[0][:, :n].mean(1), tr[1][:, second].mean(1)).sum()
p = hit / K
out["all_200_trees_own0.9"] = {k2: {f"n{n}": {"wrong_pct": R(100 * p[q, m]), "ci": R(196 * sqrt(p[q, m] * (1 - p[q, m]) / K))} for m, n in enumerate(N)} for q, k2 in enumerate(("same_trees", "other_trees"))}

# ---- 置き方を変える（10万組、くせ0） ----
out["variants_own0"] = {}
for nm, k in (("年のずれ2日", dict(ysd=2.)), ("年のずれ5日", dict(ysd=5.)), ("木のずれ1.5日", dict(tree_sd=1.5)), ("木のずれ5日", dict(tree_sd=5.))):
    a = wrong(*pairs(np.random.default_rng([NO, 2]), 100000, **k))
    out["variants_own0"][nm] = {f"n{n}": {"wrong_pct": R(100 * a[m][0].mean()), "rule": R(rule(0, n, k.get("ysd", 3.), k.get("tree_sd", 3.)))} for m, n in enumerate(N)}

# ---- 別の作り：花を1輪ずつ引き、木ごとに真ん中の花の日を出す（4,000組、くせ0） ----
r = np.random.default_rng([NO, 3]); hit = np.zeros(3); K = 4000
for _ in range(K):
    d = 3 * r.standard_normal(2); [one_year(r, 200, 1) for _ in range(2)]; tr = [3 * r.standard_normal(200) for _ in range(2)]
    lk = [np.median(tr[y][:10, None] + 2 * r.standard_normal((10, 500)), axis=1) for y in range(2)]
    for m, n in enumerate(N):
        hit[m] += (d[0] + tr[0].mean() - d[1] - tr[1].mean()) * (d[0] + lk[0][:n].mean() - d[1] - lk[1][:n].mean()) < 0
p = hit / K
out["every_flower_own0"] = {f"n{n}": {"wrong_pct": R(100 * p[m]), "ci": R(196 * sqrt(p[m] * (1 - p[m]) / K))} for m, n in enumerate(N)}

(RES / "a3989_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
table(RES / "by_trees_and_habit.csv", ["木のくせ", "見本の本数", "逆になる組_%", "幅_ポイント", "式の目安_%", "細かい式_%", "作り直しの最小_%", "作り直しの最大_%", "200万組_%"],
      [[own, n, *(main[f"own{own}"][f"n{n}"][k] for k in ("wrong_pct", "ci", "rule", "rule_fine")), *(out["remake"][f"own{own}"][f"n{n}"][k] for k in ("low", "high")), out["two_million"][f"own{own}"][f"n{n}"]["wrong_pct"]] for own in OWN for n in N])
t, x = pairs(np.random.default_rng(NO), 200000)
table(DATA / "first_300_pairs.csv", ["組", "林の平均の日_1年目", "林の平均の日_2年目", *[f"見本{n}本の日_{y}年目" for n in N for y in (1, 2)]],
      [[i + 1, *(R(v) for v in t[i]), *(R(x[i, y, :n].mean()) for n in N for y in (0, 1))] for i in range(300)])

# ---- 図 ----
X = np.arange(3); LAB = ["1本", "3本", "10本"]
fig, ax = plt.subplots(figsize=(7.6, 4.6))
for own, c, ls, mk, nm in ((0., BLUE, "-", "o", "くせなし（毎年引き直す）"), (.5, GRAY, "-", "s", "くせが半分"), (.9, GRAY, "--", "D", "くせが9割")):
    y = [main[f"own{own}"][f"n{n}"]["wrong_pct"] for n in N]
    ax.plot(X, y, ls=ls, marker=mk, color=c, lw=2, label=nm)
    ax.plot(X, [rule(own, n) for n in N], ls=":", color=INK, lw=1.2, label="式の目安" if own == .9 else None)
    for a, b in zip(X, y):
        ax.annotate(f"{b:.1f}", (a, b), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10, color=INK)
ax.set(xticks=X, xticklabels=LAB, xlim=(-.3, 2.3), ylim=(0, 30), xlabel="毎年見る見本の木", ylabel="林の平均と前後が逆になる組（%）", title="見本を増やしても、くせの強い木を選んでも、逆は減る")
ax.legend(frameon=False, fontsize=10); save(fig, "a3989_by_trees.png", SOURCE)

fig, ax = plt.subplots(figsize=(7.6, 4.4))
for k, (c, nm, y) in enumerate(((BLUE, "毎年同じ木を見る", [main["own0.9"][f"n{n}"]["wrong_pct"] for n in N]), (ORANGE, "毎年ちがう木を見る", [out["other_trees_own0.9"][f"n{n}"]["wrong_pct"] for n in N]))):
    b = ax.bar(X + (k - .5) * .36, y, .34, color=c, label=nm)
    for q, z in zip(b, y): ax.text(q.get_x() + q.get_width() / 2, z + .7, f"{z:.1f}", ha="center", fontsize=10)
ax.hlines([main["own0.0"][f"n{n}"]["wrong_pct"] for n in N], X - .4, X + .4, color=INK, lw=1.3, ls=":", label="くせのない木")
ax.set(xticks=X, xticklabels=LAB, ylim=(0, 30), xlabel="見る木の数", ylabel="前後が逆になる組（%）", title="くせが9割の木：毎年ちがう木を選ぶと、くせのない木と同じほど逆になる")
ax.title.set_fontsize(12); ax.legend(frameon=False, fontsize=10); save(fig, "a3989_same_or_other_trees.png", SOURCE)

fig, ax = plt.subplots(figsize=(8, 4.2)); y0 = 0; ticks = []
for n in N:
    m = main["own0.0"][f"n{n}"]["wrong_pct"]; u = out["whole_day"]["own0.0"][f"n{n}"]
    for nm, wr, sm in ((f"{n}本・時刻まで", m, 0.), (f"{n}本・日の単位", u["wrong_pct"], u["same_day_pct"])):
        ax.barh(y0, wr, color=BLUE, label="逆になる" if y0 == 0 else None); ax.barh(y0, sm, left=wr, color=GRAY, label="同じ日で決まらない" if y0 == 0 else None)
        ax.text(wr / 2, y0, f"{wr:.1f}", ha="center", va="center", color="white", fontsize=10)
        if sm: ax.text(wr + sm / 2, y0, f"{sm:.1f}", ha="center", va="center", color=INK, fontsize=10)
        ticks.append((y0, nm)); y0 += 1
    y0 += .5
ax.set(yticks=[a for a, _ in ticks], yticklabels=[b for _, b in ticks], xlim=(0, 33), xlabel="2つの年の組のうち（%。残りは正しい順）", title="日の単位で書くと逆は減るが、決まらない組が出る（くせのない木）")
ax.invert_yaxis(); ax.legend(frameon=False, fontsize=10, loc="lower right"); save(fig, "a3989_whole_day.png", SOURCE)
print("済み")
