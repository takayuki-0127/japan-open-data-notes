"""4143：打ちそこねがあるとき、でたらめな型となるべく等しい型の、いちばん長い間の延びと差"""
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


SEED, N, MISS, LAPS = 4143, 40000, .1, 8


def longest_gap(rng, x, miss=MISS, laps=LAPS):
    """型の列 x を laps 周つづけ、1打ごとに miss の割合で抜けたときの、始めの打から最後の打までの間の最大（拍）"""
    on = np.tile(GRID[x] == 1, (1, laps)) & (rng.random((len(x), 16 * laps)) >= miss)
    return widest(on)


def widest(on):
    last = np.where(on[:, 0], 0, -1); best = np.zeros(len(on), int)
    for i in range(1, on.shape[1]):
        best = np.maximum(best, np.where(on[:, i] & (last >= 0), i - last, 0)); last = np.where(on[:, i], i, last)
    return best


def longest_gap_pairs(rng, x, hits=5, miss=MISS, laps=LAPS):
    """打ちそこねが続けて2打まとまって起きる場合。抜ける打の割合は miss のまま（まとまりどうしが重なることもある）"""
    start = rng.random((len(x), hits * laps + 1)) < 1 - math.sqrt(1 - miss)
    out = start[:, 1:] | start[:, :-1]                      # 何番目の打が抜けるか
    on = np.tile(GRID[x] == 1, (1, laps)); r, c = np.nonzero(on)
    on[r, c] = ~out.ravel()
    return widest(on), float(out.mean())


def exact_mean(x, hits=5, miss=MISS, laps=LAPS):
    """別の作り：「いちばん長い間が g 拍以内」の確率を、打を1つずつ進めて足し合わせ、型ごとの平均を出す（乱数を使わない）"""
    pos = np.nonzero(GRID[x])[1].reshape(len(x), hits); pos = (pos[:, None] + 16 * np.arange(laps)[:, None]).reshape(len(x), -1)
    n = hits * laps; mean = np.zeros(len(x))
    for g in range(16 * laps):
        m = min(n, hits * (g // 16 + 1) + 1)                # これより多く抜けると、次に鳴る打との間は必ず g 拍を超える
        none = np.ones(len(x)); v = np.zeros((len(x), m)); lost = np.zeros(len(x))    # まだ1打も鳴っていない／最後に鳴った打から何打抜けたか／m 打以上抜けた
        for h in range(n):
            k = min(h, m)
            heard = (1 - miss) * (none + (v[:, :k] * (pos[:, h:h + 1] - pos[:, h - k:h][:, ::-1] <= g)).sum(1))
            lost = miss * (lost + v[:, -1]); v[:, 1:] = miss * v[:, :-1]; v[:, 0] = heard; none = none * miss
        over = 1 - (none + lost + v.sum(1)); mean += over
        if over.max() < 1e-12:
            break
    return mean


def one(seed, k=5, miss=MISS, laps=LAPS):
    rng = np.random.default_rng(seed)
    a = longest_gap(rng, draw(rng, k, N), miss, laps); b = longest_gap(rng, np.full(N, even(k)), miss, laps)
    n0, e0 = float((QUIET_RUN[types(k)] + 1).mean()), int(QUIET_RUN[even(k)] + 1)
    return a, b, {"random": r4(a.mean()), "random_half_width": r4(half_width(a)), "even": r4(b.mean()), "even_half_width": r4(half_width(b)),
                  "random_no_miss": r4(n0), "even_no_miss": e0, "diff_no_miss": r4(n0 - e0), "diff": r4(a.mean() - b.mean()), "ratio_no_miss": r4(n0 / e0), "ratio": r4(a.mean() / b.mean()),
                  "random_longer_by": r4(a.mean() - n0), "even_longer_by": r4(b.mean() - e0), "random_8_or_more_pct": pct(a >= 8), "even_8_or_more_pct": pct(b >= 8)}


x = types(5); first = QUIET_RUN[x] + 1
a, b, main = one([SEED, 1]); main["even_type"] = show(even(5)); main["random_is_shorter_pct"] = pct(a < b); main["same_pct"] = pct(a == b)
redo = [{"seed": [SEED * 100 + i, 1], **one([SEED * 100 + i, 1])[2]} for i in range(1, 6)]
ex = exact_mean(x); e = float(exact_mean(np.array([even(5)]))[0])
exact = {"random": r4(ex.mean()), "even": r4(e), "diff": r4(ex.mean() - e), "ratio": r4(ex.mean() / e), "random_longer_by": r4(ex.mean() - first.mean()), "even_longer_by": r4(e - 4),
         "best_type_mean": r4(ex.min()), "best_type": show(x[ex.argmin()]), "types_shorter_than_even": int((ex < e - 1e-9).sum()), "worst_type_mean": r4(ex.max()),
         "by_first_gap": [{"first_gap": int(g), "types": int((first == g).sum()), "types_pct": pct(first == g), "after": r4(ex[first == g].mean()), "longer_by": r4(ex[first == g].mean() - g)} for g in np.unique(first)]}
by_laps = []
for l in (1, 2, 4, 8, 16, 32):
    u, w = float(exact_mean(x, laps=l).mean()), float(exact_mean(np.array([even(5)]), laps=l)[0]); by_laps.append({"laps": l, "random": r4(u), "even": r4(w), "diff": r4(u - w), "ratio": r4(u / w)})
sets = [(f"打ちそこね{round(m * 100)}%", 5, m, 8) for m in (.02, .05, .1, .2, .3, .5)] + [(f"{l}周", 5, .1, l) for l in (2, 4, 16, 32)] + [(f"{k}拍の型", k, .1, 8) for k in (4, 6, 8)]
varied = [{"setting": t, "claps": k, "miss_pct": round(m * 100), "laps": l, **one([SEED, 1], k, m, l)[2]} for t, k, m, l in sets]
rng = np.random.default_rng([SEED, 2]); p, share = longest_gap_pairs(rng, draw(rng, 5, N)); q, share2 = longest_gap_pairs(rng, np.full(N, even(5)))
pairs = {"missed_pct": r4((share + share2) * 50), "random": r4(p.mean()), "random_half_width": r4(half_width(p)), "even": r4(q.mean()), "even_half_width": r4(half_width(q)), "diff": r4(p.mean() - q.mean()), "ratio": r4(p.mean() / q.mean()),
         "random_longer_by": r4(p.mean() - first.mean()), "even_longer_by": r4(q.mean() - 4)}
rng = np.random.default_rng([SEED, 9]); other = []                 # 別の作り：打の拍の番号を並べ、間の最大を取る
for f in (lambda: sorted(rng.choice(16, 5, replace=False)), lambda: [0, 3, 6, 9, 12]):
    v = []
    for _ in range(8000):
        c = f(); h = [l * 16 + i for l in range(LAPS) for i in c if rng.random() >= MISS]
        v.append(max(j - i for i, j in zip(h, h[1:])))
    other.append(r4(np.mean(v)))

dump(RES / "a4143_main.json", {"field_check": check(), "main": main, "remakes": redo, "exact": exact, "exact_by_laps": by_laps, "varied": varied, "missed_in_pairs": pairs, "another_method_8000": {"random": other[0], "even": other[1]}})
write_csv(RES / "exact_by_laps.csv", ["laps", "random", "even", "diff", "ratio"], [list(r.values()) for r in by_laps])
write_csv(RES / "by_first_gap.csv", ["first_gap", "types", "types_pct", "after", "longer_by"], [list(r.values()) for r in exact["by_first_gap"]])
keys = ["random_no_miss", "random", "even_no_miss", "even", "diff_no_miss", "diff", "ratio_no_miss", "ratio", "random_half_width", "even_half_width"]
write_csv(RES / "varied.csv", ["setting", "claps", "miss_pct", "laps"] + keys, [[r[c] for c in ["setting", "claps", "miss_pct", "laps"] + keys] for r in varied])
write_csv(RES / "remakes.csv", ["seed"] + keys, [["-".join(map(str, s))] + [r[c] for c in keys] for s, r in [([SEED, 1], main)] + [(r["seed"], r) for r in redo]])
write_csv(DATA / "longest_gap_counts.csv", ["longest_gap_beats", "random_no_miss_pct", "random_pct", "even_pct"], [[g, pct(first == g), pct(a == g), pct(b == g)] for g in range(0, max(a.max(), b.max()) + 1)])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の型（1周16拍のうち5拍を打つ。1打ごとに1割打ちそこね、8周。乱数の種 4143。記事4143）"
fig, ax = plt.subplots(figsize=(8.2, 4.3))
for c, v0, v1, t, ha, dx in ((BLUE, main["random_no_miss"], main["random"], "でたらめな型", "left", .05), (LIGHT, 4, main["even"], "なるべく等しい型", "left", .05)):
    ax.plot([0, 1], [v0, v1], color=c, lw=3, label=t); ax.scatter([0], [v0], s=110, facecolor="white", edgecolor=c, lw=2.5, zorder=3); ax.scatter([1], [v1], s=110, color=c, zorder=3)
    ax.text(-.05, v0, f"{round_half_up(v0, 1):g}拍", ha="right", va="center"); ax.text(1.05, v1, f"{round_half_up(v1, 1):g}拍", ha="left", va="center")
for i, (u, v, d) in enumerate(((4, main["random_no_miss"], main["diff_no_miss"]), (main["even"], main["random"], main["diff"]))):
    ax.text([-.28, 1.28][i], (u + v) / 2, f"差 {round_half_up(d, 1):g}拍", ha="center", va="center", fontsize=12)
ax.set_xlim(-.5, 1.5); ax.set_ylim(0, 11); ax.set_xticks([0, 1]); ax.set_xticklabels(["打ちそこねなし", "1割打ちそこねて8周"]); ax.set_ylabel("いちばん長い間の平均（拍）"); ax.legend(frameon=False, loc="lower right")
ax.set_title("等しい型の方が長く延び、差は縮む")
save(fig, "a4143_before_after.png", SRC, y=-.03)

fig, axs = plt.subplots(1, 2, figsize=(9.2, 4), sharey=True, gridspec_kw={"wspace": .08})
for ax, rows, key, lab in ((axs[0], [{"miss_pct": 0, "random": main["random_no_miss"], "even": 4}] + varied[:6], "miss_pct", "打ちそこねる割合（%。8周）"), (axs[1], sorted(varied[6:10] + [varied[2]], key=lambda r: r["laps"]), "laps", "続ける周の数（1割の打ちそこね）")):
    i = np.arange(len(rows))
    ax.plot(i, [r["random"] for r in rows], color=BLUE, marker="o", label="でたらめな型"); ax.plot(i, [r["even"] for r in rows], color=LIGHT, marker="s", label="なるべく等しい型")
    for j, r in zip(i, rows):
        ax.text(j, r["random"] + .5, f"{round_half_up(r['random'], 1):g}", ha="center", fontsize=9); ax.text(j, r["even"] - (2 if r["even"] > 15 else 1.25), f"{round_half_up(r['even'], 1):g}", ha="center", fontsize=9)
    ax.set_xticks(i); ax.set_xticklabels([r[key] for r in rows]); ax.set_xlabel(lab); ax.set_ylim(0, 20); ax.set_yticks(range(0, 21, 4))
axs[0].set_ylabel("いちばん長い間の平均（拍）"); axs[0].legend(frameon=False, loc="upper left")
fig.suptitle("確かめたどの置き方でも、等しい型の方が平均は短い", fontsize=13, y=.97)
save(fig, "a4143_miss_and_laps.png", SRC.replace("1打ごとに1割打ちそこね、8周", "左は8周、右は1割の打ちそこね"), y=-.04)

# 1回の例：でたらめな型の打ちそこねなしの間が7拍、8周のいちばん長い間が9拍になる始めの回と、等しい型でいちばん長い間が7拍になる始めの回
def replay(even_type, before, after):
    rng = np.random.default_rng([SEED, 1]); t = draw(rng, 5, N); u = rng.random((N, 16 * LAPS))
    if even_type:
        u = rng.random((N, 16 * LAPS)); t = np.full(N, even(5))
    full = np.tile(GRID[t] == 1, (1, LAPS)); on = full & (u >= MISS); w = widest(on)
    i = int(np.flatnonzero((QUIET_RUN[t] + 1 == before) & (w == after))[0])
    return int(t[i]), full[i], on[i]


fig, axs = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"wspace": .1})
for ax, even_type, before, after, c, name in ((axs[0], False, 7, 9, BLUE, "でたらめな型"), (axs[1], True, 4, 7, LIGHT, "なるべく等しい型")):
    t, f, on = replay(even_type, before, after); h = np.flatnonzero(on); j = int(np.diff(h).argmax()); lo, hi = h[j], h[j + 1]
    for i in range(128):
        r, col = divmod(i, 16)
        if lo < i < hi:
            ax.add_patch(plt.Rectangle((col + .5, r - .5), 1, 1, color="#e9e7df", zorder=0))
        if f[i]:
            ax.scatter(col + 1, r, s=75, color=c if on[i] else "white", edgecolor=c if on[i] else INK, lw=1.2)
        else:
            ax.scatter(col + 1, r, s=6, color=GRAY)
    ax.set_xlim(.4, 16.6); ax.set_ylim(7.6, -.6); ax.set_xticks(range(1, 17)); ax.set_yticks(range(8)); ax.set_yticklabels([f"{i + 1}周目" for i in range(8)] if ax is axs[0] else [""] * 8)
    ax.tick_params(length=0, labelsize=9); ax.set_xlabel("拍")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{name}：いちばん長い間が{before}拍から{after}拍に延びた回", fontsize=11)
fig.text(.5, -.02, "白い丸は打ちそこね、灰色の地はいちばん長い間。平均に近い延び方をした始めの回を選んだ", ha="center", fontsize=9.5)
save(fig, "a4143_one_run.png", SRC, y=-.07)
