"""4142：4拍・8拍の型を途中から聞いた人が、今が何拍目かを決めるまでに聞く拍数（数え上げ。聞きまちがいと、知っている型が2つの場合だけ乱数）"""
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


NEVER = 99
SEED = 4142


def need(x):
    """型×聞き始めの拍の、1か所に決まるまでに聞く拍数（16拍聞いても決まらなければ99）"""
    r = np.stack([turn(x, -s) for s in range(16)], 1); out = np.full(r.shape, NEVER)
    for n in range(16, 0, -1):
        w = r & ((1 << n) - 1)
        out = np.where((w[:, :, None] == w[:, None, :]).sum(2) == 1, n, out)
    return out


def by_text(k):
    """別の作り：型を文字の列で書き、同じ続きがほかの場所にあるかを1拍ずつ延ばして探す"""
    tot = n = 0
    for c in itertools.combinations(range(16), k):
        s = "".join("1" if i in c else "0" for i in range(16)); d = s + s
        if len({d[i:i + 16] for i in range(16)}) < 16:
            continue
        for i in range(16):
            m = 1
            while sum(d[j:j + m] == d[i:i + m] for j in range(16)) > 1:
                m += 1
            tot += m; n += 1
    return tot / n


def mishear(rng, k, p, n=20000):
    """1拍ごとに p の割合で、打つ・打たないを逆に聞く。合う場所が1つになったらそこに決め、1つもなくなったらやめる"""
    x = types(k); x = x[~repeats(x)]; t = x[rng.integers(0, len(x), n)]; s = rng.integers(0, 16, n)
    r = np.stack([turn(t, -j) for j in range(16)], 1)
    bits = GRID[turn(t, -s)] ^ (rng.random((n, 16)) < p); left = np.ones((n, 16), bool); state = np.zeros(n, int)
    for b in range(16):
        left &= ((r >> b) & 1) == bits[:, b:b + 1]; c = left.sum(1); go = state == 0
        state = np.where(go & (c == 1), np.where(left[np.arange(n), s], 1, 2), np.where(go & (c == 0), 3, state))
    return {"right_pct": pct(state == 1), "wrong_place_pct": pct(state == 2), "no_place_pct": pct((state == 3) | (state == 0))}


def two_types(rng, k, n=20000):
    """どちらか1つを打っている型を2つ知っている。回すと重なる2つは引き直す。型も拍も1つに決まるまでの拍数（組×聞き始め）"""
    x = types(k); x = x[~repeats(x)]
    a, b = x[rng.integers(0, len(x), n)], x[rng.integers(0, len(x), n)]
    same = lambda: np.any([turn(b, s) == a for s in range(16)], 0)
    bad = same()
    while bad.any():
        b[bad] = x[rng.integers(0, len(x), int(bad.sum()))]; bad = same()
    r = np.concatenate([np.stack([turn(t, -s) for s in range(16)], 1) for t in (a, b)], 1)
    place = np.full((n, 16), NEVER); which = place.copy()
    for m in range(16, 0, -1):
        w = r & ((1 << m) - 1); eq = w[:, :16, None] == w[:, None, :]
        place = np.where(eq.sum(2) == 1, m, place); which = np.where(~eq[:, :, 16:].any(2), m, which)
    return place, which


out, rows, keep = {}, [], {}
for k in (4, 5, 6, 7, 8, 10, 12):
    x = types(k); n = need(x); ok = (n < NEVER).all(1); assert (ok == ~repeats(x)).all()
    m = n[ok]; on = GRID[x[ok]] == 1; g = m.mean(1); keep[k] = (x[ok], m)
    out[str(k)] = {"types": len(x), "left_out": int((~ok).sum()), "left_out_pct": pct(~ok), "mean_beats": r4(m.mean()),
                   "latest_start_mean": r4(m.max(1).mean()), "earliest_start_mean": r4(m.min(1).mean()), "max": int(m.max()), "min": int(m.min()),
                   "within_4_pct": pct(m <= 4), "within_6_pct": pct(m <= 6), "within_8_pct": pct(m <= 8), "all_starts_within_8_pct": pct(m.max(1) <= 8), "all_starts_within_6_pct": pct(m.max(1) <= 6),
                   "start_on_clap": r4(m[on].mean()), "start_on_quiet": r4(m[~on].mean()),
                   "type_mean_min": r4(g.min()), "type_mean_max": r4(g.max()), "type_mean_p10": r4(np.sort(g)[math.ceil(.1 * len(g)) - 1]), "type_mean_p90": r4(np.sort(g)[math.ceil(.9 * len(g)) - 1]),
                   "fastest_type": show(x[ok][g.argmin()]), "slowest_type": show(x[ok][g.argmax()]), "fastest_types": int((g == g.min()).sum()), "slowest_types": int((g == g.max()).sum())}
    v = out[str(k)]; rows.append([k] + [v[c] for c in ("types", "left_out", "mean_beats", "earliest_start_mean", "latest_start_mean", "max", "within_4_pct", "within_8_pct", "start_on_clap", "start_on_quiet", "type_mean_min", "type_mean_max")])
e5 = need(np.array([even(5)]))[0]; even_need = {"pattern": show(even(5)), "beats": e5.tolist(), "mean": r4(e5.mean())}      # なるべく等しい間の5拍の型
text = {str(k): r4(by_text(k)) for k in (4, 8)}
assert all(text[k] == out[k]["mean_beats"] for k in text)

wrong = []
for sd in [[SEED, 1]] + [[SEED * 100 + i, 1] for i in range(1, 6)]:
    rng = np.random.default_rng(sd)
    wrong += [{"seed": sd, "claps": k, "mishear_pct": round(p * 100), **mishear(rng, k, p)} for k in (4, 8) for p in (.02, .05)]
pairs = []
for sd in [[SEED, 2]] + [[SEED * 100 + i, 2] for i in range(1, 6)]:
    rng = np.random.default_rng(sd)
    for k in (4, 8):
        a, b = two_types(rng, k); never = a == NEVER
        assert not never.any()
        pairs.append({"seed": sd, "claps": k, "place_mean": r4(a.mean()), "half_width": r4(half_width(a.mean(1))), "which_type_mean": r4(b.mean()), "within_8_pct": pct(a <= 8)})

dump(RES / "a4142_main.json", {"field_check": check(), "by_claps": out, "even_5_claps": even_need, "another_method": text, "mishear": wrong, "two_known_types": pairs})
write_csv(RES / "by_claps.csv", ["claps", "types", "left_out", "mean_beats", "earliest_start", "latest_start", "max", "within_4_pct", "within_8_pct", "start_on_clap", "start_on_quiet", "type_mean_min", "type_mean_max"], rows)
write_csv(RES / "mishear.csv", ["seed", "claps", "mishear_pct", "right_pct", "wrong_place_pct", "no_place_pct"], [["-".join(map(str, r["seed"]))] + [r[c] for c in ("claps", "mishear_pct", "right_pct", "wrong_place_pct", "no_place_pct")] for r in wrong])
write_csv(RES / "two_types.csv", ["seed", "claps", "place_mean", "half_width", "which_type_mean", "within_8_pct"], [["-".join(map(str, r["seed"]))] + [r[c] for c in ("claps", "place_mean", "half_width", "which_type_mean", "within_8_pct")] for r in pairs])
write_csv(DATA / "beats_needed.csv", ["beats", "claps4_pct", "claps4_up_to_pct", "claps8_pct", "claps8_up_to_pct"],
          [[b] + [v for k in (4, 8) for v in (pct(keep[k][1] == b), pct(keep[k][1] <= b))] for b in range(1, 16)])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の型（1周16拍。くり返す型を除いた全部の型と、16か所の聞き始め。記事4142）"
fig, axs = plt.subplots(2, 1, figsize=(8.2, 6), sharex=True, gridspec_kw={"hspace": .32})
for ax, k in zip(axs, (4, 8)):
    m = keep[k][1]; b = np.arange(1, 14); v = [float((m == i).mean() * 100) for i in b]
    ax.bar(b, v, color=BLUE, width=.7)
    for i, t in zip(b, v):
        if t > 0:
            ax.text(i, t + .8, f"{round_half_up(t, 1):g}" if t >= .05 else "0.05未満", ha="center", fontsize=9)
    a = float(m.mean()); ax.plot([a, a], [30, 46], color=INK, ls=":"); ax.text(a + .12, 43, f"平均{round_half_up(a, 1):g}拍", fontsize=10)
    ax.set_ylim(0, 48); ax.set_ylabel("聞き始めの割合（%）"); ax.set_title(f"{k}拍を打つ型（{len(m):,}通り×16か所）", fontsize=11, loc="left")
axs[1].set_xticks(b); axs[1].set_xlabel("今が何拍目かが決まるまでに聞く拍数")
save(fig, "a4142_beats_needed.png", SRC, y=.02)

fig, axs = plt.subplots(4, 1, figsize=(8.8, 6.6), gridspec_kw={"hspace": .75})
for ax, (k, far) in zip(axs, ((4, 0), (4, 1), (8, 0), (8, 1))):
    x, m = keep[k]; g = m.mean(1); i = int(g.argmax() if far else g.argmin()); t = int(x[i])
    for j in range(16):
        on = t >> j & 1
        ax.scatter(j + 1, 1, s=130 if on else 12, color=BLUE if on else GRAY); ax.text(j + 1, 0, str(m[i, j]), ha="center", va="center", fontsize=10)
    ax.text(.2, 1, "型", ha="right", va="center", fontsize=9.5); ax.text(.2, 0, "決まるまで", ha="right", va="center", fontsize=9.5)
    ax.set_title(f"{k}拍の型で、平均がいちばん{'長い' if far else '短い'}型の1つ：{round_half_up(g[i], 2):g}拍", fontsize=10.5, loc="left")
    ax.set_xlim(-1.6, 16.6); ax.set_ylim(-.5, 1.5); ax.set_yticks([]); ax.set_xticks(range(1, 17)); ax.tick_params(length=0, labelsize=8.5, colors=GRAY)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
axs[-1].set_xlabel("聞き始める拍（黒い数字は、そこから聞いて決まるまでの拍数）")
save(fig, "a4142_fast_slow.png", SRC, y=.01)

fig, ax = plt.subplots(figsize=(8.2, 4.1))
ks = [4, 5, 6, 7, 8]; w = .25
for d, key, kw, t in ((-w, "earliest_start_mean", dict(color=LIGHT), "いちばん早い聞き始め"), (0, "mean_beats", dict(color=BLUE), "16か所の平均"), (w, "latest_start_mean", dict(color="white", edgecolor=BLUE, hatch="///"), "いちばん遅い聞き始め")):
    v = [out[str(k)][key] for k in ks]; ax.bar(np.arange(5) + d, v, width=w * .92, label=t, **kw)
    for i, u in enumerate(v):
        ax.text(i + d, u + .12, f"{round_half_up(u, 1):.1f}", ha="center", fontsize=9)
ax.set_xticks(range(5)); ax.set_xticklabels([f"{k}拍" for k in ks]); ax.set_xlabel("1周に打つ拍の数"); ax.set_ylabel("決まるまでに聞く拍数"); ax.set_ylim(0, 10.8)
ax.legend(frameon=False, ncol=3, loc="upper center"); ax.set_title("打つ拍が8拍に近いほど、平均は短くなる")
save(fig, "a4142_by_claps.png", SRC, y=-.04)
