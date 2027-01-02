"""4022 片側に出やすいきのこの並びが「輪だ」と見える割合"""
import csv, json, time
from math import comb
from common import *

T0 = time.time()
COUNTS = (5, 8, 12)
MANY = 200000


def widest(t):
    """1周の中のいちばん広いすき間（ラジアン）。t は 回×本 の向き"""
    s = np.sort(t % TURN, 1)
    return np.maximum(np.diff(s, axis=1).max(1), s[:, 0] + TURN - s[:, -1])


def even(rng, k, m=MANY):
    return rng.random((m, k)) * TURN


def lean(rng, k, m=MANY, strength=1.0):
    """出やすさが exp(strength×向きの差の余弦) に比例"""
    return rng.vonmises(0, strength, (m, k))


def seen(t, line=120):
    return 100 * float((widest(t) < np.deg2rad(line)).mean())


def formula(k, line=120):
    """どの向きにも同じように出るときの式"""
    return 100 * sum((-1) ** j * comb(k, j) * max(1 - j * line / 360, 0) ** (k - 1) for j in range(k + 1))


def by_hand(rng, k, m=MANY):
    """片側の場の別の作り：同じように引いて、出やすさに比べて捨てる"""
    out = np.empty(0)
    while len(out) < m * k:
        t = rng.random(m * k) * TURN
        out = np.r_[out, t[rng.random(m * k) < np.exp(np.cos(t) - 1)]]
    return out[:m * k].reshape(m, k)


def three_sides(rng, k, m):
    """120度おきの3つの向きに出やすい（出やすさは exp(向きの差の3倍の余弦)）"""
    return rng.vonmises(0, 1.0, (m, k)) / 3 + rng.integers(0, 3, (m, k)) * TURN / 3


def half_three(rng, k, m):
    """片側の半円で3倍出やすい"""
    side = rng.random((m, k)) < 0.75
    return rng.random((m, k)) * np.pi + np.where(side, 0, np.pi)


def apart(rng, k, m, strength, gap):
    """片側に出やすく、しかも前に出たきのこから gap 度以上離れて出る。近ければ引き直す"""
    t = np.full((m, k), np.nan)
    for i in range(k):
        todo = np.arange(m)
        while len(todo):
            x = rng.vonmises(0, strength, len(todo))
            d = np.abs((t[todo, :i] - x[:, None] + np.pi) % TURN - np.pi)
            ok = (d >= np.deg2rad(gap)).all(1)
            t[todo[ok], i] = x[ok]
            todo = todo[~ok]
    return t


def one_run(seed, m=MANY):
    rng = np.random.default_rng([seed, 1])
    r = {}
    for k in COUNTS:
        a = seen(even(rng, k, m)); b = seen(lean(rng, k, m))
        r[str(k)] = {"even": a, "lean": b, "tenths": 10 * b / formula(k)}
    return r


got = rounded(field_check())
out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
main = one_run(4022)
for k in COUNTS:
    d = main[str(k)]; p = d["lean"] / 100
    d["formula_even"] = formula(k); d["lean_width"] = 196 * float(np.sqrt(p * (1 - p) / MANY)); d["tenths_width"] = 10 * d["lean_width"] / d["formula_even"]
out["main"] = main
out["most_over_least"] = float(np.exp(2))
rem = {str(s): one_run(s) for s in range(402201, 402206)}
out["remake_range"] = {str(k): {q: [min(v[str(k)][q] for v in rem.values()), max(v[str(k)][q] for v in rem.values())] for q in ("lean", "tenths")} for k in COUNTS}
rng = np.random.default_rng([4022, 4])
out["by_hand"] = {str(k): seen(by_hand(rng, k)) for k in COUNTS}

# 置き方を変える
M = 100000
rows = []
def add(name, make, line=120, base=None):
    rng = np.random.default_rng([4022, 2])
    for k in COUNTS:
        v = seen(make(rng, k), line); f = formula(k, line)
        rows.append([name, line, k, v, f, 10 * v / f])
add("かたより弱め（最大が反対の約2.7倍）", lambda r, k: lean(r, k, M, 0.5))
add("主なかたより（約7.4倍）", lambda r, k: lean(r, k, M, 1.0))
add("かたより強め（約54.6倍）", lambda r, k: lean(r, k, M, 2.0))
add("片側の半円で3倍出やすい", lambda r, k: half_three(r, k, M))
add("主なかたより（約7.4倍）", lambda r, k: lean(r, k, M, 1.0), 90)
add("主なかたより（約7.4倍）", lambda r, k: lean(r, k, M, 1.0), 150)
add("主なかたより（約7.4倍）", lambda r, k: lean(r, k, M, 1.0), 180)
add("片側に出やすく、互いに10度以上離れる", lambda r, k: apart(r, k, M, 1.0, 10))
add("片側に出やすく、互いに15度以上離れる", lambda r, k: apart(r, k, M, 1.0, 15))
add("どの向きにも同じように出て、互いに10度以上離れる", lambda r, k: apart(r, k, M, 0.0, 10))
add("どの向きにも同じように出て、互いに15度以上離れる", lambda r, k: apart(r, k, M, 0.0, 15))
add("片側でなく、120度おきの3つの向きに出やすい", lambda r, k: three_sides(r, k, M))
out["variants"] = [dict(zip(("name", "line_deg", "mushrooms", "seen_pct", "formula_even_pct", "tenths"), r)) for r in rows]
pick = lambda n: [r[3] for r in rows if r[0] == n]
out["apart_same_rule_tenths"] = {f"{g}度": dict(zip(map(str, COUNTS), [10 * a / b for a, b in zip(pick(f"片側に出やすく、互いに{g}度以上離れる"), pick(f"どの向きにも同じように出て、互いに{g}度以上離れる"))])) for g in (10, 15)}
with open(RES / "variants.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["置き方", "すき間の線(度)", "本数", "輪だと見える割合(%)", "同じように出るとき_式(%)", "何割か"])
    w.writerows([r[:3] + [round_half_up(x, 4) for x in r[3:]] for r in rows])

# 本数を増やす・9割に届く本数：1つの輪に1本ずつ足し、初めて「輪だ」と見えた本数を調べる（足して見えなくなることはない）
RINGS, UPTO = 50000, 200
def first_seen(strength):
    t = lean(np.random.default_rng([4022, 3]), UPTO, RINGS, strength)
    lo, hi = np.full(RINGS, 2), np.full(RINGS, UPTO + 1)          # lo 本では見えず、hi 本では見える
    while True:
        todo = np.flatnonzero(hi - lo > 1)
        if not len(todo):
            return hi
        mid = (lo[todo] + hi[todo]) // 2; m = mid.max()
        x = t[todo, :m]
        x = np.where(np.arange(m) < mid[:, None], x, x[:, :1])      # まだ出ていない分は1本目に重ねておく
        yes = widest(x) < TURN / 3
        hi[todo[yes]] = mid[yes]; lo[todo[~yes]] = mid[~yes]
first = {"弱め": first_seen(0.5), "主な": first_seen(1.0), "強め": first_seen(2.0)}
NS = list(range(3, 41))
line = [[k, formula(k)] + [100 * float((v <= k).mean()) for v in first.values()] for k in NS]
with open(DATA / "seen_by_count.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["本数", "同じように出る_式(%)", "かたより弱め(%)", "主なかたより(%)", "かたより強め(%)"])
    w.writerows([[r[0]] + [round_half_up(x, 4) for x in r[1:]] for r in line])
def reach(share):
    n = next(k for k in range(3, UPTO + 1) if share(k) >= 90)
    return {"first_count": n, "one_less_pct": share(n - 1), "pct": share(n)}
out["nine_tenths"] = {"同じように出る（式）": reach(formula), **{n: reach(lambda k, v=v: 100 * float((v <= k).mean())) for n, v in first.items()}}

SRC = "出典：作成者が置いた架空のデータ（記事4022）。架空の輪（乱数の種 4022。線は5万の輪、丸は20万回）"
L = np.array(line)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(L[:, 0], L[:, 1], color=INK, ls=":", lw=1.6, label="どの向きにも同じように出る（式）")
ax.plot(L[:, 0], L[:, 3], color=ORANGE, lw=2.6, label="片側に出やすい（約7.4倍）")
ax.plot(L[:, 0], L[:, 2], color=GRAY, lw=1.5, ls="--", label="片側、弱め（約2.7倍）"); ax.plot(L[:, 0], L[:, 4], color=GRAY, lw=1.5, label="片側、強め（約54.6倍）")
for k in COUNTS:
    ax.plot(k, formula(k), "o", color=BLUE); ax.plot(k, main[str(k)]["lean"], "o", color=ORANGE)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.5, 0.58), fontsize=10)
ax.set_ylim(0, 102); ax.set_xlim(2, 41); ax.set_xlabel("出たきのこの本数（本）"); ax.set_ylabel("「輪だ」と見える割合（%）")
ax.set_title("1本ずつ別々に出るこの場では、片側に出やすいほど「輪だ」と見えにくい", fontsize=12)
fig.text(0.01, -0.06, "倍は、いちばん出やすい向きの出やすさ÷反対の向きの出やすさ。見える＝いちばん広いすき間が120度に届かない", fontsize=8, color=INK, va="top")
save(fig, "a4022_seen_by_count.png", SRC)

fig, ax = plt.subplots(figsize=(8.6, 4.4))
names = [("弱め\n（約2.7倍）", 0, GRAY), ("主な\n（約7.4倍）", 3, ORANGE), ("強め\n（約54.6倍）", 6, GRAY), ("片側の半円で\n3倍", 9, GRAY)]
for x, (nm, at, col) in enumerate(names):
    for i in range(3):
        v = main[str(COUNTS[i])]["tenths"] if at == 3 else rows[at + i][5]
        ax.bar(x + (i - 1) * 0.27, v, 0.25, color=col, alpha=(0.5, 0.75, 1)[i])
        ax.text(x + (i - 1) * 0.27, v + 0.12, f"{round_half_up(v, 2):.2f}\n{COUNTS[i]}本", ha="center", va="bottom", fontsize=9)
ax.axhline(10, color=INK, lw=1, ls=":"); ax.text(3.55, 10.1, "同じように出るとき＝10割", ha="right", va="bottom", fontsize=9.5)
ax.set_xticks(range(4), [n[0] for n in names]); ax.set_ylim(0, 11.6); ax.set_ylabel("同じように出るときの何割か")
ax.set_title("何割になるかは、かたよりの強さで大きく動く")
save(fig, "a4022_tenths_by_lean.png", "出典：作成者が置いた架空のデータ（記事4022）。架空の輪（乱数の種 4022。オレンジは20万回、灰色は10万回）")

rng = np.random.default_rng([4022, 1]); a = even(rng, 5); lean(rng, 5); a = even(rng, 8); b = lean(rng, 8)
fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.5))
for ax, t, col, nm in ((axs[0], a, BLUE, "どの向きにも同じように出る"), (axs[1], b, ORANGE, "片側（右）に出やすい")):
    g = np.degrees(widest(t)); i = int(np.argmin(np.abs(g - np.median(g)))); s = np.sort(t[i] % TURN)
    d = np.r_[np.diff(s), s[0] + TURN - s[-1]]; j = int(d.argmax()); u = np.linspace(s[j], s[j] + d[j], 90)
    z = np.linspace(0, TURN, 200); ax.plot(np.cos(z), np.sin(z), color=LIGHT, lw=1)
    ax.plot(np.cos(u), np.sin(u), color=BROWN, lw=3); ax.plot(np.cos(s), np.sin(s), "o", ms=11, color=col)
    ax.text(0, 0, f"いちばん広い\nすき間 {round_half_up(g[i], 1)}度", ha="center", va="center"); ax.set_title(nm, fontsize=12)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    out.setdefault("median_gap_8", {})[nm] = float(np.median(g))
fig.suptitle("8本のきのこの並び（すき間が20万回の真ん中の値に近い回）", fontsize=12.5)
save(fig, "a4022_two_rings.png", "出典：作成者が置いた架空のデータ（記事4022）。架空の輪（乱数の種 4022）", y=0.1)
json.dump(rounded(out), open(RES / "a4022_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(rounded({k: v for k, v in out.items() if k != "field_check"}), ensure_ascii=False)); print(out["field_check"]["all_equal"], time.time() - T0)
