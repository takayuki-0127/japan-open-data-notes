"""記事4034：丸い葉と、同じ広さで縦横4対1の細長い葉とで、丸見えの葉と半分以上見える葉の枚数を比べる"""
import csv, json
from math import hypot
from common import *
NO, OUT = 4034, {}
NAMES = ["uncovered", "half", "any", "ninety", "three_quarters", "quarter", "hidden_pct"]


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
    return f"{round_half_up(x, nd):,.{nd}f}"


def uncovered_count(leaves, seen):
    """丸見えの葉の枚数。ますが1つでも隠れた葉は丸見えでないと分かるので、残った葉だけ形で確かめる（common の uncovered と同じ数になる）"""
    n, total = len(leaves), 0
    x, y, a, b, t = leaves.T; s = np.linspace(0, 2 * pi, 180, endpoint=False); co, si = np.cos(s), np.sin(s)
    for i in np.nonzero(seen == 1)[0]:
        dx, dy = apart(x[i + 1:] - x[i]), apart(y[i + 1:] - y[i]); j = np.nonzero(dx ** 2 + dy ** 2 < (a[i] + a[i + 1:]) ** 2)[0]
        if not len(j): total += 1; continue
        if a[i] == b[i]: continue
        dx, dy = dx[j, None], dy[j, None]; j = j + i + 1; ex, ey = a[j, None] * co, b[j, None] * si; c, d = np.cos(t[j, None]), np.sin(t[j, None])
        px, py = dx + ex * c - ey * d, dy + ex * d + ey * c; u, w = px * np.cos(t[i]) + py * np.sin(t[i]), -px * np.sin(t[i]) + py * np.cos(t[i])
        total += not ((u / a[i]) ** 2 + (w / b[i]) ** 2 < 1).any()
    return total


def one_ground(rng, n, ratio, grid=GRID, shape=True):
    leaves = drop(rng, n, ratio=ratio); cells = cells_of(leaves, grid); top, layers, seen = look_down(cells, grid)
    return [uncovered_count(leaves, seen) if shape else 0, (seen >= .5).sum(), (seen > 0).sum(), (seen >= .9).sum(), (seen >= .75).sum(), (seen >= .25).sum(), 100 * (layers > 0).mean()]


def count(n, ratio, grounds, remake=0, **kw):
    return np.array([one_ground(ground_rng(NO, g, remake), n, ratio, **kw) for g in range(grounds)], float)


def compare(rounds, longs):
    """差＝細長い葉の合計÷丸い葉の合計−1（%）。±は地面1枚を1つの単位にした1.96×標準誤差"""
    k = len(rounds); out = {"grounds": k}
    for i, name in enumerate(NAMES[:6]):
        a, b = rounds[:, i], longs[:, i]
        if a.sum() == 0: continue
        q = b.sum() / a.sum(); one = (b / a - 1) * 100
        out[name] = {"round": a.mean(), "long": b.mean(), "diff_pct": 100 * (q - 1), "pm": 196 * (b - q * a).std(ddof=1) / np.sqrt(k) / a.mean(),
                     "mean_of_ground_pct": one.mean(), "grounds_long_more_pct": 100 * (b > a).mean(), "grounds_same_pct": 100 * (b == a).mean()}
    out["hidden_pct"] = [rounds[:, 6].mean(), longs[:, 6].mean()]
    return out


def formula(n, ratio=4.0):
    a, b = uncovered_by_formula(n), uncovered_by_formula(n, 3 * sqrt(ratio), 3 / sqrt(ratio))
    return {"round": a, "long": b, "diff_pct": 100 * (b / a - 1), "hidden_pct": 100 * hidden_share(n)}


def slow_check(n, grounds):
    """別の作り：ますを使わず、葉の中の400点を、あとの葉の形の式に1枚ずつ当てる。ふちは720点で見る"""
    bad = [0, 0, 0]; r, w = np.sqrt((np.arange(400) + .5) / 400), np.arange(400) * pi * (3 - sqrt(5)); s = np.arange(720) * 2 * pi / 720; gap = 0.0
    for ratio in (1.0, 4.0):
        for g in range(grounds):
            leaves = drop(ground_rng(NO, g), n, ratio=ratio); cells = cells_of(leaves); seen = look_down(cells)[2]; free = half = 0
            for i, (x, y, a, b, t) in enumerate(leaves):
                turn = lambda e, f: (x + e * np.cos(t) - f * np.sin(t), y + e * np.sin(t) + f * np.cos(t))
                spots, edge = turn(a * r * np.cos(w), b * r * np.sin(w)), turn(a * np.cos(s), b * np.sin(s)); show_, touch = np.ones(400, bool), False
                for q in leaves[i + 1:]:
                    dx, dy = abs(x - q[0]), abs(y - q[1])
                    if hypot(min(dx, 100 - dx), min(dy, 100 - dy)) < a + q[2]:
                        show_ &= ~covers(q[None], *spots)[0]; touch = touch or covers(q[None], *edge)[0].any()
                free += not touch; half += show_.mean() >= .5; gap = max(gap, abs(show_.mean() - seen[i]))
            f = one_ground(ground_rng(NO, g), n, ratio); same = int(uncovered(overlaps(leaves)).sum())
            bad[0] += abs(f[0] - free); bad[1] += abs(int(f[1]) - half); bad[2] += abs(f[0] - same)
    return {"leaves": n, "grounds_each_shape": grounds, "uncovered_gap_total": int(bad[0]), "half_gap_total": int(bad[1]), "same_as_common_gap": int(bad[2]), "largest_seen_gap": float(gap)}


# ---- 数える ----
OUT["field_check"] = checked_field(); COUNTS = (200, 400, 800); main = {}
for n in COUNTS:
    a, b = count(n, 1.0, 100), count(n, 4.0, 100); main[n] = (a, b); s = compare(a, b); s["formula"] = formula(n)
    z = [compare(count(n, 1.0, 100, r), count(n, 4.0, 100, r)) for r in range(1, 6 if n < 800 else 4)]   # 800枚は重いので3通り
    for key in NAMES[:6]: s[key]["remake"] = [min(v[key]["diff_pct"] for v in z), max(v[key]["diff_pct"] for v in z)]
    OUT.setdefault("main", {})[n] = s
BIG = (200, 300, 400, 500, 600, 700, 800, 1600); other = {}     # 別の種。200・400・800枚は500枚の地面、間の枚数は150枚。向きが変わる枚数を見る
for n in BIG:
    k = 500 if n in COUNTS else 150; other[n] = count(n, 1.0, k, 9); OUT.setdefault("other_seed", {})[n] = {**compare(other[n], count(n, 4.0, k, 9)), "formula": formula(n)}
for ratio in (2.0, 8.0):
    for n in COUNTS: k = 300 if n == 400 else 100; OUT.setdefault("ratio", {}).setdefault(f"{ratio:g}対1", {})[n] = {**compare(other[n][:k], count(n, ratio, k, 9)), "formula": formula(n, ratio)}
for grid, mm in ((200, "5mm"), (400, "2.5mm"), (800, "1.25mm")):
    for n in COUNTS: OUT.setdefault("cell_size_40", {}).setdefault(mm, {})[n] = compare(count(n, 1.0, 40, grid=grid, shape=False), count(n, 4.0, 40, grid=grid, shape=False))
OUT["slow_check"] = slow_check(200, 6)
OUT["edge_length_cm"] = [edge_length(3, 3), edge_length(6, 1.5)]
rows = []
for way, part in [("4対1・主な置き方", OUT["main"]), ("4対1・別の種", OUT["other_seed"])] + [(k + "・別の種", v) for k, v in OUT["ratio"].items()] + [(f"4対1・ます{k}", v) for k, v in OUT["cell_size_40"].items()]:
    for n, s in part.items():
        for key in NAMES[:6]:
            if key in s: rows.append([way, n, s["grounds"], key] + [s[key][q] for q in ("round", "long", "diff_pct", "pm", "mean_of_ground_pct", "grounds_long_more_pct")])
write_csv(RES / "round_and_long.csv", ["way", "leaves", "grounds", "line", "round_mean", "long_mean", "diff_pct", "diff_pm", "mean_of_ground_pct", "grounds_long_more_pct"], rows)
write_csv(DATA / "leaves_per_ground.csv", ["leaves", "ground", "round_uncovered", "long_uncovered", "round_half", "long_half"],
          [[n, g] + [int(v) for v in (a[g, 0], b[g, 0], a[g, 1], b[g, 1])] for n, (a, b) in main.items() for g in range(100)])

# ---- 図1：半分以上見える葉の差は向きが変わる ----
fig, ax = plt.subplots(figsize=(7.6, 4.3)); o = OUT["other_seed"]; at = np.arange(len(BIG))
ax.axhline(0, color=INK, lw=1.2); v = [o[n]["half"]["diff_pct"] for n in BIG]; ax.errorbar(at, v, yerr=[o[n]["half"]["pm"] for n in BIG], color=PURPLE, marker="o", ms=7, lw=2, capsize=4, ecolor=INK)
for i, q in enumerate(v): ax.text(i + .1, q + .55, f"{'＋' if q > 0 else '−'}{show(abs(q))}%", fontsize=10)
ax.set_xticks(at, [f"{n:,}" for n in BIG]); ax.set_xlabel("1m四方に落ちた葉（枚。1,600枚だけ間が広い）"); ax.set_ylabel("細長い葉と丸い葉の差（%）"); ax.set_ylim(min(v) - 2, 8.5); ax.set_xlim(-.4, len(BIG) - .4)
ax.set_title("半分以上見える葉：少ない地面では細長い葉が多く、多い地面では少ない", fontsize=12)
save(fig, "a4034_half_flips.png", "作成者が置いた架空の地面（記事4034。乱数の種 4034、別の種の地面。200・400・800枚は500枚ずつ、ほかは150枚ずつ）。縦の線は±1.96×標準誤差")

# ---- 図2：丸見えの葉 ----
fig, ax = plt.subplots(figsize=(7.2, 4.2)); at = np.arange(3); m = OUT["main"]
for dx, key, c, lab in ((-.2, "round", BLUE, "丸い葉"), (.2, "long", PURPLE, "4対1の細長い葉")):
    v = [m[n]["uncovered"][key] for n in COUNTS]; ax.bar(at + dx, v, .38, color=c, label=lab)
    for i, n in enumerate(COUNTS):
        ax.text(i + dx, v[i] - 6.5, f"{show(v[i])}枚", ha="center", fontsize=10.5, color="white"); f = m[n]["formula"][key]; ax.plot([i + dx - .19, i + dx + .19], [f, f], color=INK, ls=":", lw=2, label="式の値" if i == 0 and dx > 0 else None)
ax.set_xticks(at, [f"{n}枚" for n in COUNTS]); ax.set_xlabel("1m四方に落ちた葉"); ax.set_ylabel("丸見えの葉（枚）"); ax.set_ylim(0, 118); ax.legend(frameon=False, ncol=3, loc="upper center")
ax.set_title("丸見えの葉：細長い葉は、どの枚数でも2割半〜3割少ない（式どおり）", fontsize=12)
save(fig, "a4034_uncovered.png", "作成者が置いた架空の地面（記事4034。乱数の種 4034、地面100枚ずつ）")

# ---- 図3：地面の絵（200枚） ----
a, b = main[200]; off = sum(abs(z[:, i] - z[:, i].mean()) / z[:, i].std() for z in (a, b) for i in (0, 1)); g = int(np.argmin(off))
OUT["example"] = {"ground": g, "round": a[g, :3], "long": b[g, :3]}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.3))
for ax, ratio, name, z in zip(axes, (1.0, 4.0), ("丸い葉", "4対1の細長い葉"), (a, b)):
    leaves = drop(ground_rng(NO, g), 200, ratio=ratio); seen = look_down(cells_of(leaves))[2]; free = uncovered(overlaps(leaves))
    draw_ground(ax, leaves, np.where(free, GREEN, np.where(seen >= .5, BLUE, LIGHT))); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{name}：丸見え{int(z[g, 0])}枚・半分以上{int(z[g, 1])}枚", fontsize=11.5)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=GREEN, label="丸見え（半分以上にも入る）"), Patch(color=BLUE, label="丸見えではないが、半分以上見える"), Patch(color=LIGHT, label="見えるのが半分に届かない")], loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, .01))
fig.suptitle("同じ所に落ちた200枚（1m四方）", fontsize=13, y=.97)
save(fig, "a4034_ground_200.png", "作成者が置いた架空の地面（記事4034。乱数の種 4034）。100枚のうち、4つの枚数が平均にいちばん近い地面", y=.0)
(RES / "a4034_main.json").write_text(json.dumps(tidy(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
