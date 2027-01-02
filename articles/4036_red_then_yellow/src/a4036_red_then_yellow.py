"""記事4036：赤い葉と黄色い葉の落ちる時期がずれて重なるとき、先に落ちた赤が占める割合を数える"""
import csv, json
from common import *
NO, OUT = 4036, {}
LAGS = (0, .5, 1, 1.5, 2, 3, 4, 6, -1, -2, -4, 1000)           # 黄色の平均が赤より何日おそいか。1000 は赤が全部先
KEYS = ["area", "half", "any", "uncovered", "quarter", "three_quarters", "formula"]


def tidy(v, nd=4):
    """表・json に書く前に、小数4桁へ四捨五入する"""
    if isinstance(v, dict): return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, nd)
    return v


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([tidy(list(r)) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def checked_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(x, nd=1):
    return f"{round_half_up(round_half_up(x, 4), nd):,.{nd}f}"


def lag_name(lag):
    return "赤が全部先" if lag == 1000 else f"{lag:g}日" if lag >= 0 else f"黄色が{-lag:g}日先"


def one_ground(rng, red_n=200, yellow_n=200, grid=GRID, spread=1.0, lags=LAGS, **kw):
    """ずれごとの、赤の分と全部の分。葉の場所と重なりはどのずれでも同じで、何番目に落ちたのが赤かだけが変わる"""
    n = red_n + yellow_n; leaves = drop(rng, n, **kw); a, b = rng.normal(0, 1, red_n), rng.normal(0, 1, yellow_n)
    cells = cells_of(leaves, grid); seen = look_down(cells, grid)[2]; size = np.array([len(q) for q in cells]); ones = np.ones(n)
    part = [seen * size, seen >= .5, seen > 0, uncovered(overlaps(leaves)), seen >= .25, seen >= .75, (1 - pi * 9 / 1e4) ** np.arange(n - 1, -1, -1)]; out = []
    for lag in lags:
        red = np.argsort(np.r_[spread * a, lag + spread * b]) < red_n; out.append([[w[red].sum(), w.sum()] for w in part])
    return out


def count(grounds, remake=0, **kw):
    return np.array([one_ground(ground_rng(NO, g, remake), **kw) for g in range(grounds)], float)      # 地面×ずれ×量×（赤, 全部）


def share(a, i):
    return 100 * a[:, i, :, 0].sum(0) / a[:, i, :, 1].sum(0)


def summary(a, lags=LAGS):
    """赤の割合（%）。全部の地面を合わせた割合と、地面1枚ごとの割合の平均。±は地面1枚を1つの単位にした1.96×標準誤差"""
    k, out = len(a), {}
    for i, lag in enumerate(lags):
        q = share(a, i); d = a[:, i, :, 0] - q / 100 * a[:, i, :, 1]; pm = 196 * d.std(0, ddof=1) / np.sqrt(k) / a[:, i, :, 1].mean(0)
        out[lag_name(lag)] = {"grounds": k, **{w: {"pct": q[j], "pm": pm[j], "mean_of_ground_pct": np.mean(100 * a[:, i, j, 0] / a[:, i, j, 1]), "red": a[:, i, j, 0].mean(), "all": a[:, i, j, 1].mean()} for j, w in enumerate(KEYS)}}
    return out


def slow_check(grounds):
    """別の作り：地面のますを、あとに落ちた葉から順に塗る。日を1枚ずつ並べて色を決め、2日のずれの赤の分を比べる"""
    bad = [0, 0, 0]; at = (np.arange(GRID) + .5) * SIDE / GRID; u, v = np.meshgrid(at, at, indexing="ij")
    for g in range(grounds):
        rng = ground_rng(NO, g); leaves = drop(rng, 400); days = sorted([(float(t), "赤") for t in rng.normal(0, 1, 200)] + [(float(t), "黄") for t in rng.normal(2, 1, 200)])
        free = np.ones((GRID, GRID), bool); area = half = some = 0
        for i in range(399, -1, -1):
            dx, dy = abs(u - leaves[i, 0]), abs(v - leaves[i, 1]); full = np.minimum(dx, 100 - dx) ** 2 + np.minimum(dy, 100 - dy) ** 2 <= 9; new = full & free; free &= ~full
            if days[i][1] == "赤": area += int(new.sum()); half += 2 * new.sum() >= full.sum(); some += new.any()
        f = np.array(one_ground(ground_rng(NO, g), lags=(2,)))[0]; bad = [bad[0] + abs(area - f[0, 0]), bad[1] + abs(int(half) - f[1, 0]), bad[2] + abs(int(some) - f[2, 0])]
    return {"grounds": grounds, "red_cells_gap": int(bad[0]), "red_half_gap": int(bad[1]), "red_any_gap": int(bad[2])}


# ---- 数える ----
OUT["field_check"] = checked_field(); a = count(100); OUT["main"] = summary(a); z = [count(100, r) for r in range(1, 6)]
for i, lag in enumerate(LAGS):
    for j, w in enumerate(KEYS): v = [share(q, i)[j] for q in z]; OUT["main"][lag_name(lag)][w]["remake"] = [min(v), max(v)]
OUT["other_seed_1000"] = summary(count(1000, 9))
for h in (100, 400, 800): OUT.setdefault("leaves_each", {})[h] = summary(count(100, red_n=h, yellow_n=h))
for r, y in ((300, 100), (100, 300)): OUT.setdefault("uneven", {})[f"赤{r}枚・黄色{y}枚"] = summary(count(100, red_n=r, yellow_n=y))
for kind, name in (("long", "4対1の細長い葉"), ("mixed", "半径2cmと4cmが半分ずつ")): OUT.setdefault("shapes", {})[name] = summary(count(100, kind=kind, lags=(1, 2, 4)), (1, 2, 4))
for grid, mm in ((200, "5mm"), (400, "2.5mm"), (800, "1.25mm")): OUT.setdefault("cell_size_40", {})[mm] = summary(count(40, grid=grid, lags=(1, 2, 4)), (1, 2, 4))
half_spread, double_spread = count(20, spread=.5, lags=(1, 2)), count(20, spread=2., lags=(2, 4))
OUT["spread_is_same_as_lag"] = {"half_spread_1_2_days_equals_2_4_days": bool((half_spread == a[:20][:, [4, 6]]).all()), "double_spread_2_4_days_equals_1_2_days": bool((double_spread == a[:20][:, [2, 4]]).all())}
OUT["slow_check"] = slow_check(4)
rows = []
for way, part in [("主な置き方", OUT["main"]), ("別の種", OUT["other_seed_1000"])] + [(f"{h}枚ずつ", v) for h, v in OUT["leaves_each"].items()] + list(OUT["uneven"].items()) + list(OUT["shapes"].items()) + [(f"ます{k}", v) for k, v in OUT["cell_size_40"].items()]:
    rows += [[way, lag, s["grounds"]] + [s[w][e] for w in KEYS for e in ("pct", "pm")] for lag, s in part.items()]
write_csv(RES / "red_share.csv", ["way", "lag", "grounds"] + [f"{w}_{e}" for w in KEYS for e in ("red_pct", "pm")], rows)
write_csv(DATA / "red_per_ground.csv", ["ground", "lag_days", "red_area_cm2", "all_area_cm2", "red_half", "all_half", "red_any", "all_any"],
          [[g, LAGS[i], a[g, i, 0, 0] / 16, a[g, i, 0, 1] / 16] + [int(v) for v in a[g, i, 1:3].ravel()] for g in range(100) for i in (2, 4, 6)])

# ---- 図1：ずれと赤の割合 ----
o = OUT["other_seed_1000"]; x = [l for l in LAGS if 0 <= l <= 6]; fig, ax = plt.subplots(figsize=(7.6, 4.5))
for w, c, lab in (("any", LIGHT, "少しでも見える葉の枚数"), ("area", ORANGE, "見える広さ"), ("half", BLUE, "半分以上見える葉の枚数")): ax.plot(x, [o[lag_name(l)][w]["pct"] for l in x], "-o", color=c, lw=2.2, ms=6, label=lab)
ax.plot(x, [o[lag_name(l)]["formula"]["pct"] for l in x], ":", color=INK, lw=2, label="見える広さの、順からの式"); ax.axhline(50, color=GRAY, lw=1)
for l in (1, 2, 4): v = o[lag_name(l)]; ax.annotate(f"{show(v['area']['pct'])}%", (l, v["area"]["pct"]), (3, 9), textcoords="offset points", fontsize=10); ax.annotate(f"{show(v['half']['pct'])}%", (l, v["half"]["pct"]), (0, -18), textcoords="offset points", fontsize=10, ha="center")
ax.set_ylim(0, 58); ax.set_xlabel("黄色の平均の日が、赤よりおそい日数（どちらの色も標準偏差1日でばらつく）"); ax.set_ylabel("先に落ちた赤の割合（%）"); ax.legend(frameon=False, loc="lower left")
ax.set_title("200枚ずつ：赤は広さと半分以上で減り、4日のずれで減り方がほぼ止まる", fontsize=12.5); save(fig, "a4036_share_by_lag.png", "作成者が置いた架空の地面（記事4036。乱数の種 4036、別の種の地面1,000枚）")

# ---- 図2：枚数 ----
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), sharey=True); hs = (100, 200, 400, 800)
for ax, w, name in zip(axes, ("area", "half"), ("見える広さ", "半分以上見える葉")):
    for l, st, mk in ((1, "-", "o"), (2, "--", "s"), (4, ":", "^")):
        v = [(OUT["main"] if h == 200 else OUT["leaves_each"][h])[lag_name(l)][w]["pct"] for h in hs]; ax.plot(range(4), v, st, marker=mk, color=ORANGE, lw=2.2, ms=7, label=f"ずれ{l}日")
        ax.annotate(f"{show(v[-1])}%", (3, v[-1]), (8, -3), textcoords="offset points", fontsize=10)
    ax.axhline(50, color=GRAY, lw=1); ax.set_xticks(range(4), [f"{h}枚ずつ" for h in hs]); ax.set_xlim(-.2, 3.7); ax.set_ylim(0, 58); ax.set_title(name, fontsize=12.5)
axes[0].set_ylabel("先に落ちた赤の割合（%）"); axes[0].legend(frameon=False, loc="lower left"); fig.suptitle("赤と黄色は同じ枚数でも、葉が多い地面ほど赤は少なく見える", fontsize=13, y=1.02); save(fig, "a4036_share_by_leaves.png", "作成者が置いた架空の地面（記事4036。乱数の種 4036、地面100枚ずつ）")

# ---- 図3：地面の絵 ----
off = sum(abs(a[:, i, j, 0] / a[:, i, j, 1] - a[:, i, j, 0].sum() / a[:, i, j, 1].sum()) for i in (2, 4, 6) for j in (0, 1)); g = int(np.argmin(off)); rng = ground_rng(NO, g); leaves = drop(rng, 400); p, q = rng.normal(0, 1, 200), rng.normal(0, 1, 200)
fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.7)); OUT["example"] = {"ground": g}
for ax, i in zip(axes, (2, 4, 6)):
    red = np.argsort(np.r_[p, LAGS[i] + q]) < 200; draw_ground(ax, leaves, np.where(red, ORANGE, YELLOW), lw=.5); ax.set_xticks([]); ax.set_yticks([]); s = 100 * a[g, i, :, 0] / a[g, i, :, 1]; OUT["example"][lag_name(LAGS[i])] = {"area": s[0], "half": s[1]}
    ax.set_title(f"ずれ{LAGS[i]}日：赤は広さの{show(s[0])}%\n半分以上見える葉の{show(s[1])}%", fontsize=11.5)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=ORANGE, label="赤い葉（200枚、先に落ちた）"), Patch(color=YELLOW, label="黄色い葉（200枚）")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.02)); fig.subplots_adjust(bottom=.07)
save(fig, "a4036_ground.png", "作成者が置いた架空の地面（記事4036。乱数の種 4036）。1m四方・400枚。100枚のうち、3つのずれの割合が平均にいちばん近い地面", y=-.04)
(RES / "a4036_main.json").write_text(json.dumps(tidy(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
