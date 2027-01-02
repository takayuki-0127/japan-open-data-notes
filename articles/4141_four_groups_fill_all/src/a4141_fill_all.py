"""4141：4拍の型を4組がずらして打ち、ぶつからずに16拍を全部埋められる型の割合（数え上げ。乱数は使わない）"""
import csv, json, math, itertools
from collections import Counter
from common import *


def r4(v):
    return round_half_up(v, 4)


def pct(a):
    return r4(float(np.mean(a)) * 100)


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
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


# ---------------- 数え上げ ----------------
def ways(x):
    """4組で16拍が全部埋まる、2・3・4組目の始まり3つの選び方の数（型ごと）と、2組・3組でぶつからない型、同じ拍ずつで埋まるずらし方"""
    hit = np.zeros(len(x), int); two = np.zeros(len(x), bool); three = two.copy(); equal = np.zeros((len(x), 15), bool)
    for s in range(1, 16):
        a = x | turn(x, s); two |= COUNT[a] == 8
        equal[:, s - 1] = COUNT[a | turn(x, 2 * s) | turn(x, 3 * s)] == 16
        for t in range(s + 1, 16):
            u = a | turn(x, t); three |= COUNT[u] == 12
            for v in range(t + 1, 16):
                hit += COUNT[u | turn(x, v)] == 16
    return hit, two, three, equal


def free(u, t):
    """もう埋まった拍 u にぶつからない、型 t の始まり（1〜15拍）"""
    return [s for s in range(1, 16) if u & int(turn(t, s)) == 0]


def finish(u, t, left):
    """残り left 組が、ぶつからない始まりから1つずつでたらめに選ぶとき、埋め切る割合"""
    if left == 0:
        return 1.
    c = free(u, t)
    return sum(finish(u | int(turn(t, s)), t, left - 1) for s in c) / len(c) if c else 0.


def earliest(t):
    """2・3・4組目が、ぶつからない始まりのうちいちばん早いものを順に選ぶと、埋め切るか"""
    u = t
    for _ in range(3):
        c = free(u, t)
        if not c:
            return False
        u |= int(turn(t, c[0]))
    return True


def full(u, t, beats=BEATS):
    """別の作り：空いた拍を前から1つずつ、型のどれかのずらし方で埋めていく"""
    if u == (1 << beats) - 1:
        return True
    i = next(i for i in range(beats) if not u >> i & 1)
    return any(full(u | w, t, beats) for w in {int(turn(t, s, beats)) for s in range(beats)} if w >> i & 1 and u & w == 0)


def one_way(t):
    """埋め切る始まりの組を1つ（いちばん早いもの）"""
    for c in itertools.combinations(range(1, 16), 3):
        if COUNT[t | turn(t, c[0]) | turn(t, c[1]) | turn(t, c[2])] == 16:
            return list(c)


x = types(4)
hit, two, three, equal = ways(x)
ok = hit > 0; eq = equal.any(1)
assert not (eq & ~ok).any()
p = np.array([finish(int(t), int(t), 3) for t in x[ok]])
second = []                                   # 2組目だけを先に決め、3・4組目はでたらめに選ぶ
for t in x[ok]:
    t = int(t); c = free(t, t)
    second.append([(s, finish(t | int(turn(t, s)), t, 2)) for s in c])
best = np.array([max(v for _, v in c) for c in second])
dead = np.array([np.mean([v == 0 for _, v in c]) for c in second])
early = np.array([earliest(int(t)) for t in x[ok]])
at = {s: np.array([dict(c).get(s, -1.) for c in second]) for s in range(1, 16)}      # 2組目を s 拍ずらすとき（−1はぶつかる）

y = types(8)
pair = np.stack([COUNT[y | turn(y, s)] == 16 for s in range(1, 16)], 1)
z = types(2)
small = {}
for k in (3, 4, 6):
    m = [sum(1 << i for i in c) for c in itertools.combinations(range(12), k)]
    f = [full(v, v, 12) for v in m]; small[k] = [sum(f), len(f), pct(f)]
again = [sum(full(int(v), int(v)) for v in types(k)) for k in (4, 8)]
assert again == [int(ok.sum()), int(pair.any(1).sum())]

main = {
    "types": len(x), "filled_by_4_groups": int(ok.sum()), "filled_by_4_groups_pct": pct(ok),
    "equal_steps": int(eq.sum()), "equal_steps_pct": pct(eq), "equal_steps_share_of_filled_pct": pct(eq[ok]),
    "only_unequal_steps": int((ok & ~eq).sum()), "only_unequal_steps_pct": pct(ok & ~eq),
    "no_clash_2_groups_pct": pct(two), "no_clash_3_groups": int(three.sum()), "no_clash_3_groups_pct": pct(three),
    "three_ok_but_not_four": int((three & ~ok).sum()),
    "equal_steps_by_shift": {str(s): int(equal[:, s - 1].sum()) for s in range(1, 16)},
    "ways_count": {str(k): v for k, v in sorted(Counter(hit[ok].tolist()).items())}}
order = {
    "random_levels": {str(k): v for k, v in sorted(Counter(np.round(p * 100, 4).tolist()).items())}, "random_mean_pct": pct(p), "random_min_pct": r4(p.min() * 100), "always_filled_types": int((p > 1 - 1e-9).sum()),
    "all_types_mean_pct": r4(p.sum() / len(x) * 100), "half_or_less_types": int((p <= .5).sum()),
    "second_fixed_best_mean_pct": pct(best), "second_fixed_best_always_types": int((best > 1 - 1e-9).sum()), "second_fixed_best_min_pct": r4(best.min() * 100),
    "second_choice_dead_share_pct": pct(dead), "types_with_dead_second": int((dead > 0).sum()),
    "earliest_types": int(early.sum()), "earliest_pct_of_filled": pct(early),
    "second_at": {str(s): {"no_clash_types": int((v >= 0).sum()), "can_fill_types": int((v > 0).sum()), "always_fill_types": int((v > 1 - 1e-9).sum()), "mean_pct": r4(np.maximum(v, 0).mean() * 100)} for s, v in at.items()}}
other = {"two_groups_8_beats": [int(pair.any(1).sum()), len(y), pct(pair.any(1))], "two_groups_8_beats_by_shift": pair.sum(0).tolist(),
         "eight_groups_2_beats": [sum(full(int(v), int(v)) for v in z), len(z)],
         "lap_12_beats": {str(k): v for k, v in small.items()}}
ex = {"filled": [pattern(1, 2, 3, 4), pattern(1, 3, 4, 6)], "not_filled": [pattern(1, 2, 3, 5), pattern(1, 2, 4, 5)]}
examples = {}
for k, v in ex.items():
    for t in v:
        i = int(np.flatnonzero(x == t)[0]); examples[show(t)] = {"can_fill": bool(ok[i]), "equal_steps": bool(eq[i]), "ways": int(hit[i]), "first_way": one_way(t), "three_groups": bool(three[i])}
odd = int(x[ok & ~eq][0]); examples[show(odd)] = {"can_fill": True, "equal_steps": False, "ways": int(hit[x == odd][0]), "first_way": one_way(odd), "three_groups": True}
dump(RES / "a4141_main.json", {"field_check": check(), "main": main, "order": order, "other": other, "examples": examples, "another_method": {"four_groups_4_beats": again[0], "two_groups_8_beats": again[1]}})
write_csv(RES / "by_shift.csv", ["shift_beats", "equal_steps_types", "second_no_clash_types_of_380", "second_can_fill_types_of_380", "second_always_fill_types_of_380", "second_fixed_filled_pct"],
          [[s, main["equal_steps_by_shift"][str(s)], *order["second_at"][str(s)].values()] for s in range(1, 16)])
write_csv(DATA / "filled_types.csv", ["pattern", "ways", "equal_steps", "random_order_filled_pct", "second_fixed_best_pct", "earliest_filled"],
          [[show(t), int(h), int(e), r4(a * 100), r4(b * 100), int(c)] for t, h, e, a, b, c in zip(x[ok], hit[ok], eq[ok], p, best, early)])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の型（1周16拍のうち4拍を打つ型1,820通りの全部。記事4141）"
COL = [BLUE, ORANGE, GREEN, PURPLE]


def rows(ax, groups, top, title):
    ax.set_title(title, fontsize=11, loc="left")
    union = np.zeros(16, int)
    for g, t in enumerate(groups):
        for i in range(16):
            on = t >> i & 1; union[i] += on
            ax.scatter(i + 1, -g, s=120 if on else 10, color=COL[g] if on else GRAY)
        ax.text(0.2, -g, f"{g + 1}組目", ha="right", va="center", fontsize=9.5)
    g = len(groups)
    for i in range(16):
        c = GRAY if union[i] == 0 else BROWN if union[i] > 1 else COL[next(j for j, t in enumerate(groups) if t >> i & 1)]
        ax.scatter(i + 1, -g - .35, s=120 if union[i] else 10, color=c, marker="s" if union[i] else "o")
    ax.text(0.2, -g - .35, "重ねる", ha="right", va="center", fontsize=9.5)
    ax.set_xlim(-1.3, 16.6); ax.set_ylim(-g - .9, .6); ax.set_yticks([]); ax.set_xticks(range(1, 17)); ax.tick_params(length=0, labelsize=8.5)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)


fig, axs = plt.subplots(3, 1, figsize=(8.6, 8.8), gridspec_kw={"hspace": .42})
a = ex["filled"][1]; w = one_way(a)
rows(axs[0], [a] + [int(turn(a, s)) for s in w], 0, f"全部埋まる型：始まりを{w[0]}・{w[1]}・{w[2]}拍ずらす（同じ拍ずつ）")
w = one_way(odd)
rows(axs[1], [odd] + [int(turn(odd, s)) for s in w], 0, f"全部埋まるが、同じ拍ずつでは埋まらない型：{w[0]}・{w[1]}・{w[2]}拍ずらす")
b = ex["not_filled"][1]
c = max(itertools.combinations(range(1, 16), 3), key=lambda q: int(COUNT[b | turn(b, q[0]) | turn(b, q[1]) | turn(b, q[2])]))
g = [b] + [int(turn(b, s)) for s in c]; n = int(COUNT[g[0] | g[1] | g[2] | g[3]])
rows(axs[2], g, 0, f"どうずらしても全部は埋まらない型：いちばんよくて{n}拍（茶色は2組以上が打つ拍）")
axs[2].set_xlabel("拍")
save(fig, "a4141_examples.png", SRC, y=.03)

fig, ax = plt.subplots(figsize=(8.2, 3.9))
lab = ["2組なら\nぶつからない", "3組なら\nぶつからない", "4組で\n全部埋まる", "4組を同じ拍ずつ\nずらして全部埋まる"]
v = [main["no_clash_2_groups_pct"], main["no_clash_3_groups_pct"], main["filled_by_4_groups_pct"], main["equal_steps_pct"]]
b = ax.bar(lab, v, color=["white", "white", BLUE, LIGHT], edgecolor=[BLUE, BLUE, BLUE, LIGHT], width=.6)
for r, t in zip(b, v):
    ax.text(r.get_x() + r.get_width() / 2, t + 1.5, f"{round_half_up(t, 1):g}%", ha="center")
ax.set_ylim(0, 112); ax.set_ylabel("4拍の型のうちの割合（%）"); ax.set_title("組を足すほど、ぶつからずに置ける型は減る")
save(fig, "a4141_share.png", SRC, y=-.04)

fig, ax = plt.subplots(figsize=(8.2, 4))
q = np.round(p * 100, 4); lev = sorted(set(q.tolist())); k = np.arange(len(lev))
n1 = [int((q == v).sum()) for v in lev]; n2 = [0] * (len(lev) - 1) + [int((best > 1 - 1e-9).sum())]
assert sum(n1) == sum(n2) == len(p)
for n, d, c, t in ((n1, -.2, BLUE, "2・3・4組目とも、でたらめに選ぶ"), (n2, .2, LIGHT, "2組目だけをよい始まりに決め、3・4組目はでたらめに選ぶ")):
    ax.bar(k + d, n, width=.38, color=c, label=t)
    for i, m in enumerate(n):
        if m:
            ax.text(i + d, m + 4, str(m), ha="center", fontsize=9)
ax.set_xticks(k); ax.set_xticklabels([f"{round_half_up(v, 1):g}%" for v in lev]); ax.set_xlabel("埋め切る割合（型ごと）"); ax.set_ylabel("型の数（全部埋められる380のうち）")
ax.set_ylim(0, 470); ax.legend(frameon=False, loc="upper left"); ax.set_title("ぶつからない始まりから順に選ぶと、行き止まりになることがある")
save(fig, "a4141_dead_end.png", SRC, y=-.04)
