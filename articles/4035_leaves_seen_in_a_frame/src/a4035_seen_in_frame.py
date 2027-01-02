"""記事4035：20cm四方の枠の中に見えている葉を数えて1平方mに直した数が、落ちた枚数の何倍になるか"""
import csv, json
from common import *
NO, OUT = 4035, {}
FRAMES = {10: [(x, y) for x in (15., 65.) for y in (15., 65.)], 20: [(x, y) for x in (15., 65.) for y in (15., 65.)], 50: [(20., 20.)]}   # 枠の1辺（cm）：左下の角
NAMES = ["seen_1cm2", "seen_any", "seen_quarter_cm2", "seen_4cm2", "all_leaves", "centre_in", "centre_in_seen_1cm2", "centre_out_seen_1cm2", "centre_in_seen_any"]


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


def one_ground(rng, n, grid=GRID, frames=(10, 20, 50), **kw):
    """枠ごとの、1平方mに直した枚数÷落ちた枚数。並びは NAMES"""
    leaves = drop(rng, n, **kw); c = SIDE / grid; top = look_down(cells_of(leaves, grid), grid)[0].reshape(grid, grid); out = {}
    for w in frames:
        m, v = int(round(w / c)), []
        for x, y in FRAMES[w]:
            i, j = int(round(x / c)), int(round(y / c)); part = top[i:i + m, j:j + m]; area = np.bincount(part[part >= 0], minlength=n) * c * c
            dx, dy = np.abs(apart(leaves[:, 0] - x - w / 2)) - w / 2, np.abs(apart(leaves[:, 1] - y - w / 2)) - w / 2
            touch = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) < leaves[:, 2]; mid = (dx < 0) & (dy < 0); one = area >= 1
            v.append([one.sum(), (area > 0).sum(), (area >= .25).sum(), (area >= 4).sum(), touch.sum(), mid.sum(), (one & mid).sum(), (one & ~mid).sum(), ((area > 0) & mid).sum()])
        out[w] = np.array(v) * (SIDE / w) ** 2 / n
    return out


def count(n, grounds, remake=0, frames=(10, 20, 50), **kw):
    got = [one_ground(ground_rng(NO, g, remake), n, frames=frames, **kw) for g in range(grounds)]
    return {w: np.array([v[w] for v in got]) for w in frames}                                                  # 地面×枠×量


def summary(a, long_leaf=False):
    """±は地面1枚を1つの単位にした1.96×標準誤差"""
    m = a.mean(1); k = len(m); out = {"grounds": k}
    for i, name in enumerate(NAMES):
        if name == "all_leaves" and long_leaf: continue           # 細長い葉は、枠にかかるかを円の形で決められないので出さない
        out[name] = {"times": m[:, i].mean(), "pm": 1.96 * m[:, i].std(ddof=1) / np.sqrt(k)}
    one = a[:, :, 0].ravel(); out["single_frame"] = {"p10": np.quantile(one, .1, method="inverted_cdf"), "p90": np.quantile(one, .9, method="inverted_cdf"), "within_10pct_pct": 100 * (abs(one - 1) <= .1 + 1e-9).mean()}
    return out


def slow_check(n, grounds):
    """別の作り：枠の中のますを、あとに落ちた葉から順に塗り、まだ塗られていない所だけをその葉の分にする"""
    bad = total = 0
    for g in range(grounds):
        leaves = drop(ground_rng(NO, g), n); fast = one_ground(ground_rng(NO, g), n, frames=(20,))[20]
        for s, (x, y) in enumerate(FRAMES[20]):
            u, v = np.meshgrid(x + (np.arange(80) + .5) * .25, y + (np.arange(80) + .5) * .25); free = np.ones(u.shape, bool); some = one = 0
            for q in leaves[::-1]:
                dx, dy = abs(u - q[0]), abs(v - q[1]); new = free & (np.minimum(dx, 100 - dx) ** 2 + np.minimum(dy, 100 - dy) ** 2 <= 9); free &= ~new; some += new.any(); one += new.sum() >= 16
            bad += abs(one - round(fast[s, 0] * n / 25)) + abs(some - round(fast[s, 1] * n / 25)); total += 1
    return {"leaves": n, "frames": total, "gap_total": int(bad)}


# ---- 数える ----
OUT["field_check"] = checked_field(); COUNTS = (400, 800, 1600); main = {}
for n in (200, 400, 800, 1200, 1600, 2400):
    a = count(n, 100); main[n] = a; z = [count(n, 100, r, (20,)) for r in range(1, 6)] if n in COUNTS else []
    OUT.setdefault("main", {})[n] = {f"{w}cm": summary(a[w]) for w in FRAMES}
    if z:
        for i, name in enumerate(NAMES): v = [q[20][:, :, i].mean() for q in z]; OUT["main"][n]["20cm"][name]["remake"] = [min(v), max(v)]
OUT["all_leaves_formula"] = {f"{w}cm": (w * w + 4 * w * 3 + 9 * pi) / w / w for w in FRAMES}
STEPS = tuple(range(400, 1700, 100))
for n in STEPS: b = count(n, 300 if n in COUNTS else 100, 9); OUT.setdefault("other_seed", {})[n] = {f"{w}cm": summary(b[w]) for w in FRAMES}
for kind, name in (("long", "4対1の細長い葉"), ("mixed", "半径2cmと4cmが半分ずつ")):
    for n in COUNTS: OUT.setdefault("shapes", {}).setdefault(name, {})[n] = summary(count(n, 40, frames=(20,), kind=kind)[20], kind == "long")
for grid, mm in ((200, "5mm"), (400, "2.5mm"), (800, "1.25mm")):
    for n in COUNTS: OUT.setdefault("cell_size_40", {}).setdefault(mm, {})[n] = summary(count(n, 40, frames=(20,), grid=grid)[20])
OUT["slow_check"] = [slow_check(400, 10), slow_check(1600, 5)]
rows = []
for way, part in (("主な置き方", OUT["main"]), ("別の種", OUT["other_seed"])): rows += [[way, f, n, s] for n, v in part.items() for f, s in v.items()]
rows += [[k, "20cm", n, s] for k, v in OUT["shapes"].items() for n, s in v.items()] + [[f"ます{k}", "20cm", n, s] for k, v in OUT["cell_size_40"].items() for n, s in v.items()]
write_csv(RES / "frame_times.csv", ["way", "frame", "leaves", "grounds"] + [f"{q}_{e}" for q in NAMES for e in ("times", "pm")],
          [[w, f, n, s["grounds"]] + [s[q][e] if q in s else "" for q in NAMES for e in ("times", "pm")] for w, f, n, s in rows])
write_csv(DATA / "frames_20cm.csv", ["leaves", "ground", "frame", "seen_1cm2", "seen_any", "all_leaves", "centre_in"],
          [[n, g, s + 1] + [int(round(main[n][20][g, s, i] * n / 25)) for i in (0, 1, 4, 5)] for n in COUNTS for g in range(100) for s in range(4)])

# ---- 図1：葉の枚数と倍 ----
o = OUT["other_seed"]; x = list(STEPS); SOURCE = "作成者が置いた架空の地面（記事4035。乱数の種 4035、別の種の地面100枚ずつ、400・800・1,600枚は300枚ずつ）"
fig, ax = plt.subplots(figsize=(7.6, 4.5)); f = [o[n]["20cm"] for n in x]
for key, c, lab in (("all_leaves", BROWN, "下の葉まで全部"), ("seen_any", LIGHT, "少しでも見える葉"), ("seen_1cm2", BLUE, "1平方cm以上見える葉")): ax.plot(x, [s[key]["times"] for s in f], "-o", color=c, lw=2.2, ms=5, label=lab)
ax.axhline(1, color=INK, ls=":", lw=1.6); ax.text(1610, 1.02, "本当の数", fontsize=9.5, ha="right")
for n in COUNTS: v = o[n]["20cm"]["seen_1cm2"]["times"]; ax.annotate(f"{show(v, 2)}倍", (n, v), (4, 8), textcoords="offset points", ha="center", fontsize=10.5, fontweight="bold")
ax.set_ylim(0, 1.95); ax.set_xticks(range(400, 1700, 200), [f"{n:,}" for n in range(400, 1700, 200)]); ax.set_xlabel("1m四方に落ちた葉（枚）"); ax.set_ylabel("1平方mに直した数÷落ちた枚数（倍）"); ax.legend(frameon=False, loc="lower left")
ax.set_title("20cm四方の枠：見える葉だけなら、多い側から少ない側へ変わる", fontsize=12.5); save(fig, "a4035_times_by_leaves.png", SOURCE)

# ---- 図2：枠の大きさ ----
fig, ax = plt.subplots(figsize=(7.6, 4.3))
for w, st, mk in ((10, "--", "s"), (20, "-", "o"), (50, "-.", "^")):
    v = [o[n][f"{w}cm"]["seen_1cm2"]["times"] for n in x]; ax.plot(x, v, st, marker=mk, color=BLUE, lw=2, ms=6, mfc="white" if w != 20 else BLUE, label=f"{w}cm四方の枠")
ax.axhline(1, color=INK, ls=":", lw=1.6); ax.text(1610, 1.02, "本当の数", fontsize=9.5, ha="right"); ax.set_ylim(0, 1.95); ax.set_xticks(range(400, 1700, 200), [f"{n:,}" for n in range(400, 1700, 200)])
ax.set_xlabel("1m四方に落ちた葉（枚）"); ax.set_ylabel("1平方mに直した数÷落ちた枚数（倍）"); ax.legend(frameon=False, loc="lower left"); ax.set_title("1平方cm以上見える葉：枠が大きいほど、少ない枚数で1倍を下回る", fontsize=12.5); save(fig, "a4035_times_by_frame.png", SOURCE)

# ---- 図3：枠の絵 ----
from matplotlib.lines import Line2D
fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.5)); OUT["example"] = {}
for ax, n in zip(axes, COUNTS):
    v = main[n][20][:, :, 0]; g, s = np.unravel_index(np.argmin(abs(v - v.mean())), v.shape); x0, y0 = FRAMES[20][s]; leaves = drop(ground_rng(NO, int(g)), n)
    top = look_down(cells_of(leaves))[0].reshape(GRID, GRID)[int(x0 * 4):int(x0 * 4) + 80, int(y0 * 4):int(y0 * 4) + 80]; one = np.bincount(top[top >= 0], minlength=n) >= 16
    draw_ground(ax, leaves, np.where(one, BLUE, LIGHT), lw=.7); ax.set_xlim(x0 - 5, x0 + 25); ax.set_ylim(y0 - 5, y0 + 25); ax.set_xticks([]); ax.set_yticks([])
    ax.add_patch(plt.Rectangle((x0, y0), 20, 20, fill=False, ec=INK, lw=2.6, zorder=20)); OUT["example"][n] = {"ground": int(g), "frame": int(s) + 1, "counted": int(one.sum()), "per_m2": int(one.sum()) * 25}
    ax.set_title(f"{n:,}枚の地面\n枠に{int(one.sum())}枚→25倍で{int(one.sum()) * 25:,}枚", fontsize=11.5)
fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", ms=11, label="枠の中に1平方cm以上見える（数える）"), Line2D([], [], marker="o", color=LIGHT, ls="", ms=11, label="数えない葉")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.01))
fig.subplots_adjust(bottom=.1); save(fig, "a4035_frame.png", "作成者が置いた架空の地面（記事4035。乱数の種 4035）。100枚の地面×枠4か所のうち、直した数の倍が平均にいちばん近い枠。太い線が20cm四方の枠", y=-.03)
(RES / "a4035_main.json").write_text(json.dumps(tidy(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
