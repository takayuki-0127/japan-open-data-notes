"""記事4155：先頭の鐘は、うしろから始まった鐘より先に末尾へ着くか"""
import csv, json
import numpy as np
from common import *

r4 = lambda v: round_half_up(float(v), 4)
pct = lambda v: r4(100 * float(np.mean(v)))
g1 = lambda v, d=1: f"{round_half_up(v, d):.{d}f}"


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8") as f:            # 読み直して、列の数がそろっているか確かめる
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def dump(path, d):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def name_of(m):
    """動きの名前。場所は1から数える"""
    return "と".join(f"{a + 1}・{a + 2}" for a in m)


def draw_row(ax, y, row, follow=(), x0=0, color=BLUE, size=230):
    """1つの行を、番号の入った丸で横に並べる。follow の鐘だけ色を付ける（鐘は0から数える）"""
    for i, b in enumerate(row):
        on = b in follow
        ax.scatter(x0 + i + 1, y, s=size, facecolor=color if on else "white", edgecolor=color if on else GRAY, lw=1.3, zorder=3)
        ax.text(x0 + i + 1, y, str(b + 1), ha="center", va="center", fontsize=9, color="white" if on else INK, zorder=4)


SEED, N = 4155, 40000
RULES = (("12種類の全部", 6, "all"), ("2組以上の決まり", 6, "two"), ("1組だけの決まり", 6, "one"), ("5つの鐘", 5, "all"), ("7つの鐘", 7, "all"))


# ---- 乱数を使わない作り ----
def places_to(n, rule):
    """動きごとの、場所の移り先"""
    C = [moves_of(n)[j] for j in move_set(n, rule)]
    to = np.tile(np.arange(n), (len(C), 1))
    for i, m in enumerate(C):
        for a in m:
            to[i, a], to[i, a + 1] = a + 1, a
    return to


def mean_rows(to):
    """場所ごとの、末尾に初めて着くまでの平均の行（連立の式を解く）"""
    n = to.shape[1]; A = np.zeros((n, n))
    for t in to:
        A[np.arange(n), t] += 1 / len(to)
    return np.linalg.solve(np.eye(n - 1) - A[:-1, :-1], np.ones(n - 1))


def reached_by(to, a, rows):
    """場所 a で始まった鐘が、r 行目までに末尾へ着いた割合（r＝0〜rows）"""
    n = to.shape[1]; p = np.zeros(n); p[a] = 1; out = [0.0]
    for _ in range(rows):
        q = np.zeros(n)
        for t in to:
            np.add.at(q, t, p / len(to))
        out.append(out[-1] + q[-1]); q[-1] = 0; p = q
    return np.array(out)


def first_of_two(to, a, b):
    """場所 a と b で始まった2つの鐘の場所の組を1行ずつ進め、a の鐘が先に末尾へ着く割合"""
    n = to.shape[1]; p = np.zeros((n, n)); p[a, b] = 1; win = 0.0
    while p.sum() > 1e-13:
        q = np.zeros((n, n))
        for t in to:
            q[np.ix_(t, t)] += p / len(to)
        win += q[-1].sum(); q[-1] = 0; q[:, -1] = 0; p = q
    return win


def lead_or_last(to, a):
    """場所 a で始まった鐘が、末尾へ着く前に先頭へ着く割合"""
    n = to.shape[1]; A = np.zeros((n, n))
    for t in to:
        A[np.arange(n), t] += 1 / len(to)
    h = np.linalg.solve(np.eye(n - 2) - A[1:-1, 1:-1], A[1:-1, 0]); return h[a - 1]


def first_newcomer(n=BELLS):
    """別の作り：6の鐘が末尾を離れた行に、代わりに末尾へ来た鐘の割合（720通りの並びの割合を進める）"""
    P, C, T = field(n); p = np.zeros(len(P)); p[0] = 1; got = np.zeros(n)
    while p.sum() > 1e-13:
        p = step_share(p, n); away = P[:, -1] != n - 1
        got += np.bincount(P[away, -1], weights=p[away], minlength=n); p = np.where(away, 0, p)
    return got[:-1]


# ---- 引いて数える作り ----
def arrive(rng, runs=N, no_repeat=False):
    """5つの鐘が、それぞれ初めて末尾に来る行"""
    P, C, T = field(); x = np.zeros(runs, dtype=np.int64); t = np.zeros((runs, 5), dtype=int); r, last = 0, None
    while (t == 0).any():
        r += 1
        j = rng.integers(12, size=runs) if last is None or not no_repeat else (last + 1 + rng.integers(11, size=runs)) % 12
        last = j; x = T[x, j]; e = P[x, 5]; i = np.flatnonzero(e < 5); i = i[t[i, e[i]] == 0]; t[i, e[i]] = r
    return t


def count(seed, **kw):
    t = arrive(np.random.default_rng(seed), **kw); a, b = t[:, 0], t[:, 1]
    return t, {"seed": seed, "lead_mean": r4(a.mean()), "lead_half_width": r4(half_width(a)), "before_2_pct": pct(a < b), "before_2_half_width": r4(half_width(100.0 * (a < b))),
               "before_3_pct": pct(a < t[:, 2]), "before_4_pct": pct(a < t[:, 3]), "before_5_pct": pct(a < t[:, 4]), "means": [r4(v) for v in t.mean(0)], "medians": [r4(v) for v in np.median(t, 0)],
               "first_to_arrive_pct": [pct(t.argmin(1) == i) for i in range(5)], "same_row_runs": int((a == b).sum()),
               "gap_median_when_lead_first": r4(np.median((b - a)[a < b])), "gap_median_when_2_first": r4(np.median((a - b)[a > b]))}


to = places_to(6, "all"); h = mean_rows(to); up = [reached_by(to, a, 400) for a in range(5)]
main = [{"start_place": a + 1, "mean_rows": r4(h[a]), "median_row": int(np.argmax(up[a] >= .5)), "lead_first_pct": None if a == 0 else r4(100 * first_of_two(to, 0, a))} for a in range(5)]
lead = {"fewest_rows": 5, "mean_div_fewest": r4(h[0] / 5), **{f"within_{k}_pct": r4(100 * up[0][k]) for k in (5, 10, 20, 47, 100)}, "mean_gap_to_2": r4(h[0] - h[1]),
        "half_point_2": r4(100 - 100 * first_of_two(to, 0, 1))}
middle = {"bell_3_to_first_before_last_pct": r4(100 * lead_or_last(to, 2)), "bell_4_to_first_before_last_pct": r4(100 * lead_or_last(to, 3)), "bell_2_to_first_before_last_pct": r4(100 * lead_or_last(to, 1))}
varied = []
for label, n, rule in RULES:
    q = places_to(n, rule); v = mean_rows(q)
    varied.append({"setting": label, "lead_mean": r4(v[0]), "second_mean": r4(v[1]), **{f"before_{b + 1}_pct": r4(100 * first_of_two(q, 0, b)) for b in (1, 2, 3)}})
t, counted = count([SEED, 1]); remakes = [count([SEED * 100 + i, 1])[1] for i in range(1, 6)]
no_repeat = count([SEED, 2], no_repeat=True)[1]
newcomer = [r4(100 * v) for v in first_newcomer()]

dump(RES / "a4155_main.json", {"field_check": check(), "main": main, "lead": lead, "counted_40000": counted, "remakes": remakes, "varied": varied, "no_same_move_twice_40000": no_repeat,
                               "first_newcomer_by_orders_pct": newcomer, "middle_bells": middle})
write_csv(RES / "by_start_place.csv", ["start_place", "mean_rows", "median_row", "lead_first_pct", "first_to_arrive_pct"], [[r["start_place"], r["mean_rows"], r["median_row"], "" if r["lead_first_pct"] is None else r["lead_first_pct"], newcomer[i]] for i, r in enumerate(main)])
write_csv(RES / "varied.csv", list(varied[0]), [list(r.values()) for r in varied])
keys = ["lead_mean", "lead_half_width", "before_2_pct", "before_2_half_width", "before_3_pct", "before_4_pct"]
write_csv(RES / "remakes.csv", ["seed"] + keys, [["-".join(map(str, c["seed"]))] + [c[k] for k in keys] for c in [counted] + remakes])
write_csv(DATA / "reached_by_row.csv", ["row"] + [f"bell_{a + 1}_pct" for a in range(5)], [[r] + [r4(100 * up[a][r]) for a in range(5)] for r in range(201)])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の6つの鐘（1行ごとに12種類の動きからでたらめに選ぶ。足し進めた値で、乱数は使わない。記事4155）"
fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.3), gridspec_kw={"wspace": .3}); i = np.arange(4)
v = [r["lead_first_pct"] for r in main[1:]]
axs[0].bar(i, v, color=BLUE, width=.6); axs[0].axhline(50, color=INK, ls=":", lw=1.4); axs[0].text(3.45, 51.5, "半々", ha="right", fontsize=10)
for a, b in zip(i, v):
    axs[0].text(a, b - 1.5, g1(b) + "%", ha="center", va="top", color="white", fontsize=10.5)
axs[0].set_xticks(i); axs[0].set_xticklabels([f"{a}番目" for a in range(2, 6)]); axs[0].set_xlabel("相手の鐘が始まった場所"); axs[0].set_ylim(0, 60); axs[0].set_ylabel("先頭の鐘が先に末尾へ着く回（%）"); axs[0].set_title("どちらが先に末尾へ着くか", fontsize=11.5)
i = np.arange(5); v = [r["mean_rows"] for r in main]
axs[1].bar(i, v, color=[BLUE] + ["white"] * 4, edgecolor=[BLUE] + [GRAY] * 4, lw=1.5, width=.6)
for a, b in zip(i, v):
    axs[1].text(a, b + 1, g1(b), ha="center", fontsize=10.5)
axs[1].set_xticks(i); axs[1].set_xticklabels(["先頭"] + [f"{a}番目" for a in range(2, 6)]); axs[1].set_xlabel("始まった場所"); axs[1].set_ylim(0, 56); axs[1].set_ylabel("末尾に初めて着くまでの行（平均）"); axs[1].set_title("末尾に着くまでの平均（式どおり）", fontsize=11.5)
fig.suptitle("1か所うしろの2番目とは、先に着く回がほぼ半々", fontsize=13, y=1.02)
save(fig, "a4155_who_is_first.png", SRC, y=-.06)

fig, ax = plt.subplots(figsize=(8.6, 4.3)); r = np.arange(121)
for a, ls in ((1, "-"), (2, "--"), (3, "-."), (4, ":")):
    ax.plot(r, 100 * up[a][:121], color=GRAY, ls=ls, lw=1.8, label=f"{a + 1}番目で始まった鐘")
ax.plot(r, 100 * up[0][:121], color=BLUE, lw=2.6, label="先頭で始まった鐘")
ax.axvline(h[0], color=INK, ls=":", lw=1.2); ax.text(h[0] + 1, 4, f"先頭の鐘の平均 {g1(h[0])}行", fontsize=10)
ax.set_ylim(0, 102); ax.set_xlim(0, 120); ax.set_xlabel("行"); ax.set_ylabel("その行までに末尾へ着いた回（%）"); hd, lb = ax.get_legend_handles_labels(); ax.legend(hd[-1:] + hd[:-1], lb[-1:] + lb[:-1], frameon=False, loc="lower right", bbox_to_anchor=(1, .1))
ax.set_title("先頭の鐘と2番目の鐘の線は近く、5番目の鐘だけ大きく早い")
save(fig, "a4155_reached_by_row.png", SRC, y=-.04)

# 1回の例：2番目の鐘が先に着き、早さの差が真ん中の値に近い始めの回
P, C, T = field(); a, b = t[:, 0], t[:, 1]; g = int(round_half_up(counted["gap_median_when_2_first"], 0))
e = int(np.flatnonzero((a - b == g) & (a <= 60))[0]); rng = np.random.default_rng([SEED, 1]); x, path = np.zeros(N, dtype=np.int64), [0]
for _ in range(int(a[e])):
    x = T[x, rng.integers(12, size=N)]; path.append(int(x[e]))
where = np.array([[int(np.flatnonzero(P[v] == k)[0]) + 1 for k in (0, 1)] for v in path])
fig, ax = plt.subplots(figsize=(9, 3.9)); r = np.arange(len(path))
ax.plot(r, where[:, 1], color=GRAY, lw=2, marker="o", ms=4, markerfacecolor="white", label="2番目で始まった鐘"); ax.plot(r, where[:, 0], color=BLUE, lw=2, marker="o", ms=4, label="先頭で始まった鐘")
ax.scatter([b[e]], [6], s=170, facecolor="none", edgecolor=INK, lw=1.6, zorder=4); ax.scatter([a[e]], [6], s=170, facecolor="none", edgecolor=INK, lw=1.6, zorder=4)
ax.text(b[e], 6.42, f"{b[e]}行目", ha="center", va="top", fontsize=10); ax.text(a[e], 6.42, f"{a[e]}行目", ha="center", va="top", fontsize=10)
ax.set_ylim(6.9, .6); ax.set_yticks(range(1, 7)); ax.set_yticklabels(["先頭"] + [f"{k}番目" for k in range(2, 6)] + ["末尾"]); ax.set_xlabel("行"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
ax.set_title(f"順番はほぼ半々でも、1回ごとの差は大きい（この回は{a[e] - b[e]}行）", fontsize=12)
fig.text(.5, -.2, "2番目の鐘が先に着き、差が真ん中の値になる始めの回を選んだ。丸は、初めて末尾に来た行", ha="center", fontsize=9.5)
save(fig, "a4155_one_run.png", "作成者が置いた架空の6つの鐘（乱数の種 4155。記事4155）", y=-.26)
