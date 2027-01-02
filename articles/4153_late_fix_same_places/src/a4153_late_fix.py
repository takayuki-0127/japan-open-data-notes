"""記事4153：1組の入れかえ忘れを、気づいたときに同じ場所の2つを入れかえて直すと、並びは正しく戻るか"""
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


SEED, N = 4153, 40000
LATE = [0, 1, 2, 3, 4, 5, 6, 10, 20, 60]


# ---- 足し進める作り（乱数を使わない） ----
def places_to(n, rule):
    """動きごとの、場所の移り先"""
    C = [moves_of(n)[j] for j in move_set(n, rule)]
    to = np.tile(np.arange(n), (len(C), 1))
    for i, m in enumerate(C):
        for a in m:
            to[i, a], to[i, a + 1] = a + 1, a
    return C, to


def late_fix(n=BELLS, rule="all", late=LATE):
    """入れちがった2つの鐘の場所の割合を、忘れた組ごとに1行ずつ進める。
    返り値：行ごとの、忘れた組の左の場所ごとの［正しく戻る・3個・4個が正しくない・2つが隣にいる］と、忘れた組の割合"""
    C, to = places_to(n, rule)
    w = np.zeros(n - 1)
    for m in C:
        for a in m:
            w[a] += 1 / len(C) / len(m)
    P = []
    for a in range(n - 1):
        p = np.zeros((n, n)); p[a, a + 1] = 1; P.append(p)
    out = {}
    for k in range(max(late) + 1):
        if k:
            P = [sum(p[np.ix_(t, t)] for t in to) / len(C) for p in P]
        if k in late:
            row = []
            for a, p in enumerate(P):
                rest = [i for i in range(n) if i not in (a, a + 1)]
                good, four = p[a, a + 1] + p[a + 1, a], p[np.ix_(rest, rest)].sum()
                row.append([good, 1 - good - four, four, sum(p[i, i + 1] + p[i + 1, i] for i in range(n - 1))])
            out[k] = np.array(row)
    return out, w


def table(n=BELLS, rule="all", late=LATE):
    out, w = late_fix(n, rule, late); rows = []
    for k in late:
        good, three, four, near = w @ out[k]
        rows.append({"rows_late": k, "right_pct": r4(100 * good), "three_wrong_pct": r4(100 * three), "four_wrong_pct": r4(100 * four),
                     "wrong_bells_mean": r4(3 * three + 4 * four), "two_bells_adjacent_pct": r4(100 * near)})
    return rows


# ---- 引いて数える作り（並びをそのまま動かす） ----
def count_runs(rng, late, n=BELLS, rule="all", runs=N, before=20, keep=False):
    """before 行でたらめに進んだあとの1行で、選んだ動きの1組を忘れる。late 行目ごとに、同じ2か所を入れかえて比べる"""
    P, C, T = field(n); J = move_set(n, rule); K = len(J); i = np.arange(runs)
    x = np.zeros(runs, dtype=np.int64)
    for _ in range(before):
        x = T[x, J[rng.integers(K, size=runs)]]
    j, u = rng.integers(K, size=runs), rng.random(runs)
    left = np.array([C[J[a]][int(b * len(C[J[a]]))] for a, b in zip(j, u)])

    def swap(v):
        q = P[v].copy(); q[i, left], q[i, left + 1] = q[i, left + 1].copy(), q[i, left].copy(); return number_of(q)
    x = T[x, J[j]]; y = swap(x); out, steps = {}, [(x, y)]
    for k in range(max(late) + 1):
        if k:
            a = J[rng.integers(K, size=runs)]; x, y = T[x, a], T[y, a]; steps.append((x, y))
        if k in late:
            bad = (P[swap(y)] != P[x]).sum(1)
            out[k] = {"right_pct": pct(bad == 0), "three_wrong_pct": pct(bad == 3), "four_wrong_pct": pct(bad == 4), "other_pct": pct(~np.isin(bad, (0, 3, 4))), "wrong_bells_mean": r4(bad.mean()),
                      "not_fixed_wrong_bells": [int(v) for v in np.unique((P[y] != P[x]).sum(1))]}
    return (out, steps, left, swap) if keep else out


def enumerate_all(k):
    """別の作り：動き12種類×忘れる組×そのあとの k 行の動きを全部並べ、並びを文字の組で持って数える"""
    C = moves_of(BELLS); good = bad = 0.0

    def act(row, m):
        row = list(row)
        for a in m:
            row[a], row[a + 1] = row[a + 1], row[a]
        return tuple(row)
    for m in C:
        for a in m:
            weight = 1 / len(C) / len(m) / len(C) ** k
            pairs = [(act(range(BELLS), m), act(range(BELLS), tuple(b for b in m if b != a)))]
            for _ in range(k):
                pairs = [(act(p, c), act(q, c)) for p, q in pairs for c in C]
            for p, q in pairs:
                d = sum(s != t for s, t in zip(p, act(q, (a,))))
                good += weight * (d == 0); bad += weight * d
    return {"rows_late": k, "right_pct": r4(100 * good), "wrong_bells_mean": r4(bad)}


main = table()
by = {r["rows_late"]: r for r in main}
every = table(late=list(range(0, 61)))
over = [r["rows_late"] for r in every if r["wrong_bells_mean"] > 2]
place, w = late_fix()
by_place = [{"forgotten_places": f"{a + 1}・{a + 2}", "forgotten_share_pct": r4(100 * w[a]), **{f"right_{k}_rows_pct": r4(100 * place[k][a, 0]) for k in (1, 3, 6)},
             **{f"wrong_mean_{k}_rows": r4(3 * place[k][a, 1] + 4 * place[k][a, 2]) for k in (1, 3, 6)}} for a in range(BELLS - 1)]
varied = []
for label, n, rule in (("6つの鐘・12種類の全部", 6, "all"), ("2組以上の決まり", 6, "two"), ("1組だけの決まり", 6, "one"), ("5つの鐘", 5, "all"), ("7つの鐘", 7, "all")):
    t = table(n, rule, list(range(0, 21)))
    varied.append({"setting": label, **{f"right_{k}_pct": t[k]["right_pct"] for k in (1, 3, 6)}, **{f"wrong_mean_{k}": t[k]["wrong_bells_mean"] for k in (1, 2, 3, 4, 6)},
                   "first_row_over_2": next(r["rows_late"] for r in t if r["wrong_bells_mean"] > 2)})
counted = [{"seed": [SEED, 1], "late": count_runs(np.random.default_rng([SEED, 1]), [0, 1, 2, 3, 4, 6, 10, 20, 60])}]
counted += [{"seed": [SEED * 100 + i, 1], "late": count_runs(np.random.default_rng([SEED * 100 + i, 1]), [1, 3, 6])} for i in range(1, 6)]
another = [enumerate_all(k) for k in (0, 1, 2, 3)]

# 前置き：直さずに、60行の中で m 回忘れたとき、60行目に正しくない鐘
rng = np.random.default_rng([SEED, 2])
for n, rule in ((5, "all"), (7, "all"), (6, "two"), (6, "one")):
    count_runs(rng, [60], n, rule)                       # 乱数の列を、決まりを変えた確かめの順に使う
P, C, T = field()
number = {m: i for i, m in enumerate(C)}
less = np.array([[(number[m[:i] + m[i + 1:]] if len(m) > 1 else len(C)) if i < len(m) else -1 for i in range(3)] for m in C])
T2, size = np.concatenate([T, np.arange(len(P))[:, None]], 1), np.array([len(m) for m in C])
never = []
for m in (1, 2, 4, 8):
    n = 20000; J = rng.integers(len(C), size=(n, 60)); e = np.zeros((n, 60), dtype=bool)
    e[np.arange(n)[:, None], np.argsort(rng.random((n, 60)), 1)[:, :m]] = True
    x = y = np.zeros(n, dtype=np.int64)
    for r in range(60):
        j = J[:, r]; i = (rng.random(n) * size[j]).astype(int); x, y = T[x, j], T2[y, np.where(e[:, r], less[j, i], j)]
    b = (P[x] != P[y]).sum(1); never.append({"forgotten_times": m, "wrong_bells_mean": r4(b.mean()), "half_width": r4(half_width(b)), "all_right_pct": pct(b == 0)})

# 例：始めの並びからすぐに忘れる回のうち、6行あとで直すと3個が正しくなくなる始めの回（3個はいちばん多い結果）
out, steps, left, swap = count_runs(np.random.default_rng([SEED, 3]), [6], runs=200, before=0, keep=True)
last = (P[swap(steps[6][1])] != P[steps[6][0]]).sum(1)
e = int(np.flatnonzero(last == 3)[0])
show = lambda v: "・".join(str(b + 1) for b in P[v[e]])
example = {"forgotten_places": f"{left[e] + 1}・{left[e] + 2}", "rows": [{"rows_after": k, "right_row": show(a), "forgotten_row": show(b), "wrong_bells": int((P[a[e]] != P[b[e]]).sum())} for k, (a, b) in enumerate(steps)],
           "fixed_row": show(swap(steps[6][1])), "wrong_after_fix": int(last[e])}

dump(RES / "a4153_main.json", {"field_check": check(), "main": main, "first_row_over_2": over[0], "always_over_2_after_that_to_60": over == list(range(over[0], 61)), "counted_40000": counted, "another_method_all_choices": another,
                               "varied": varied, "by_forgotten_places": by_place, "never_fixed": never, "example": example})
write_csv(RES / "by_rows_late.csv", list(main[0]), [list(r.values()) for r in main])
write_csv(RES / "varied.csv", list(varied[0]), [list(r.values()) for r in varied])
write_csv(RES / "by_forgotten_places.csv", list(by_place[0]), [list(r.values()) for r in by_place])
write_csv(RES / "remakes.csv", ["seed", "rows_late", "right_pct", "three_wrong_pct", "four_wrong_pct", "wrong_bells_mean"],
          [["-".join(map(str, c["seed"])), k] + [v[h] for h in ("right_pct", "three_wrong_pct", "four_wrong_pct", "wrong_bells_mean")] for c in counted for k, v in c["late"].items()])
write_csv(DATA / "every_row_to_60.csv", list(every[0]), [list(r.values()) for r in every])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の6つの鐘（1行ごとに12種類の動きからでたらめに選ぶ。足し進めた値で、乱数は使わない。記事4153）"
fig, axs = plt.subplots(2, 1, figsize=(8.4, 6.6), sharex=True, gridspec_kw={"hspace": .22})
k = np.arange(0, 13)
axs[0].plot(k, [every[i]["right_pct"] for i in k], color=BLUE, marker="o", lw=2.2)
for i in (0, 1, 3, 6, 10):
    axs[0].text(i + .12, every[i]["right_pct"] + 3, g1(every[i]["right_pct"]) + "%", fontsize=10)
axs[0].set_ylim(0, 112); axs[0].set_yticks(range(0, 101, 25)); axs[0].set_ylabel("正しく戻る回（%）"); axs[0].set_title("同じ場所の2つを入れかえて直しても、気づくのが遅いほど戻らない")
axs[1].plot(k, [every[i]["wrong_bells_mean"] for i in k], color=BLUE, marker="o", lw=2.2)
axs[1].axhline(2, color=INK, ls=":", lw=1.4); axs[1].text(12.3, 1.86, "直さない＝いつも2個", ha="right", va="top", fontsize=10)
for i in (1, 3, 6, 10):
    axs[1].text(i + .1, every[i]["wrong_bells_mean"] + (.14 if i > 3 else -.24), g1(every[i]["wrong_bells_mean"], 2) + "個", fontsize=10, ha="left")
axs[1].set_ylim(0, 3.4); axs[1].set_ylabel("直しても正しくない鐘（平均、個）"); axs[1].set_xticks(k); axs[1].set_xlabel("忘れてから気づくまでの行")
save(fig, "a4153_rows_late.png", SRC, y=.02)

fig, ax = plt.subplots(figsize=(8.4, 4.4))
for (label, rule, c, mk) in (("2組以上の決まり", "two", GREEN, "^"), ("12種類の全部", "all", BLUE, "o"), ("1組だけの決まり", "one", PURPLE, "s")):
    t = table(6, rule, list(range(0, 13))); ax.plot(k, [r["wrong_bells_mean"] for r in t], color=c, marker=mk, lw=2, label=label)
ax.axhline(2, color=INK, ls=":", lw=1.4); ax.text(12.2, 1.93, "直さない＝いつも2個", ha="right", va="top", fontsize=10)
ax.set_ylim(0, 3.4); ax.set_xticks(k); ax.set_xlabel("忘れてから気づくまでの行"); ax.set_ylabel("直したあとに正しくない鐘（平均、個）"); ax.legend(frameon=False, loc="lower right")
ax.set_title("直さない方がましになるのは、動きの決まりで3〜5行あとから")
save(fig, "a4153_by_rule.png", SRC, y=-.03)

fig, ax = plt.subplots(figsize=(9.6, 5.6)); a = int(left[e])
for r, (s, t) in enumerate(steps):
    s, t = P[s[e]], P[t[e]]; wrong = [int(b) for b in t[s != t]]
    draw_row(ax, r, s, wrong); draw_row(ax, r, t, wrong, x0=8)
fix = P[swap(steps[6][1])[e]]; s = P[steps[6][0][e]]
draw_row(ax, 7.5, s, [int(b) for b in fix[s != fix]]); draw_row(ax, 7.5, fix, [int(b) for b in fix[s != fix]], x0=8)
for y in (0, 7.5):
    ax.plot([8 + a + .62, 8 + a + 2.38, 8 + a + 2.38, 8 + a + .62, 8 + a + .62], [y - .42, y - .42, y + .42, y + .42, y - .42], color=ORANGE, lw=2)
ax.text(3.5, -.85, "正しい並び（忘れなかったとき）", ha="center"); ax.text(11.5, -.85, "忘れたあとの並び", ha="center")
for y, t in [(0, "忘れた行")] + [(i, f"{i}行あと") for i in range(1, 7)] + [(7.5, "直した後")]:
    ax.text(.3, y, t, ha="right", va="center", fontsize=10)
ax.annotate("", (11.5, 7.0), (11.5, 6.45), arrowprops={"arrowstyle": "->", "color": INK})
ax.set_xlim(-1.3, 14.8); ax.set_ylim(8.2, -1.3); ax.axis("off")
ax.set_title("6行あとに同じ2か所を入れかえると、正しくない鐘は2個から3個に増えた回", fontsize=12)
fig.text(.5, .07, "青は正しくない場所にいる鐘。だいだいの枠は、忘れた2か所と、あとで入れかえた2か所。\nいちばん多い結果（3個が正しくない）になる始めの回を選んだ", ha="center", va="top", fontsize=9.5)
save(fig, "a4153_example.png", "作成者が置いた架空の6つの鐘（乱数の種 4153。記事4153）", y=-.03)
