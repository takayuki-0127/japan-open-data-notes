"""4148 6拍の型を1〜4組と重ねると、だれも打たない拍はいちばん長くて平均何拍続くか"""
import csv, itertools, json
from common import *

NO = 4148
SRC = "出典：作成者が置いた架空の型（記事4148。重ねた形65,536通りの割合の数え上げ）"
R4 = lambda x: round_half_up(round(float(x), 9), 4) + 0.    # 足し算の端数（−0 や 12.09374999…）を消してから丸める
pc = lambda x: R4(float(x) * 100)


def mixed_weights(hits):
    """組ごとに打つ拍の数が違うときの、重ねた形の割合（hits は組ごとの打つ拍の数）"""
    w = np.ones(1 << BEATS)
    for h in hits:
        w = w * (np.array([math.comb(n, h) for n in range(BEATS + 1)]) / math.comb(BEATS, h))[COUNT]
    for i in range(BEATS):
        w = w.reshape(-1, 2, 1 << i); w[:, 1] -= w[:, 0]; w = w.reshape(-1)
    return w


def summary(w):
    return {"quiet_mean": R4(w @ QUIET_RUN), "filled_mean": R4(w @ COUNT), "left_pct": pc(1 - w[-1]), "three_or_more_pct": pc(w @ (QUIET_RUN >= 3)), "four_or_more_pct": pc(w @ (QUIET_RUN >= 4))}


def drawn(seed, n=200000):
    rng = np.random.default_rng(seed); u = np.zeros(n, int); o = []
    for _ in range(4):
        u = u | draw(rng, 6, n); o.append(R4(QUIET_RUN[u].mean()))
    return o


def same_type(seed, n=200000):
    """全組が同じ型で、始まりはでたらめ"""
    rng = np.random.default_rng(seed); x = draw(rng, 6, n); o = []
    for g in (1, 2, 3, 4):
        u = x.copy()
        for _ in range(g - 1):
            u = u | turn(x, rng.integers(0, BEATS, n))
        o.append(R4(QUIET_RUN[u].mean()))
    return o


def add_well(x, groups=4):
    """同じ型を1組ずつ足し、そのたびに、いちばん長い空きが最も短くなる所へずらす（同じなら小さい拍）"""
    u = x.copy(); seq = [u]; how = []
    for _ in range(groups - 1):
        c = np.stack([u | turn(x, s) for s in range(BEATS)], 1); k = QUIET_RUN[c].argmin(1)
        u = c[np.arange(len(x)), k]; seq.append(u); how.append(k)
    return seq, how


def best_together(x):
    """3組まで、始まりの組み合わせを全部試したときの、いちばん短い「続く空きの最長」"""
    two = np.min([QUIET_RUN[x | turn(x, s)] for s in range(BEATS)], 0)
    three = np.min([QUIET_RUN[x | turn(x, s) | turn(x, t)] for s in range(BEATS) for t in range(s, BEATS)], 0)
    return [R4(two.mean()), R4(three.mean())]


def other_way(n=20000):
    """別の作り：打つ拍を集合で持ち、空きを1拍ずつたどる"""
    rng = np.random.default_rng([NO, 9]); tot = np.zeros(4)
    for _ in range(n):
        s = set()
        for g in range(4):
            s |= set(rng.choice(16, 6, replace=False).tolist()); best = run = 0
            for i in range(32):
                run = 0 if i % 16 in s else run + 1; best = max(best, run)
            tot[g] += min(best, 16)
    return [R4(v) for v in tot / n]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    W = {g: union_weights(6, g) for g in range(1, 7)}
    one = np.array([QUIET_RUN[types(n)].mean() for n in range(BEATS + 1)])       # 同じ数の拍を打つ1つの型の平均
    rows = [{"groups": g, **summary(W[g]), "filled_formula": R4(16 * (1 - (10 / 16) ** g)), "one_type_same_filled": R4(W[g] @ one[COUNT])} for g in W]
    base = float(W[1] @ QUIET_RUN)
    for r, g in zip(rows, W):
        r["down_from_1_pct"] = pc(1 - float(W[g] @ QUIET_RUN) / base)
        r["cut_by_this_group"] = R4(float(W[g - 1] @ QUIET_RUN) - float(W[g] @ QUIET_RUN)) if g > 1 else ""
    wcsv(RES / "by_groups.csv", rows); out["main"] = {str(r["groups"]): r for r in rows}
    wcsv(DATA / "longest_share.csv", [{"groups": g, "longest_quiet": k, "share_pct": pc(W[g] @ (QUIET_RUN == k))} for g in range(1, 5) for k in range(0, 11)])
    wcsv(RES / "by_hits.csv", [{"hits": h, "groups": g, **summary(union_weights(h, g))} for h in (4, 5, 6, 8) for g in range(1, 5)])
    wcsv(DATA / "by_filled.csv", [{"filled": n, "quiet_mean": R4(one[n])} for n in range(4, BEATS + 1)])
    # 組ごとに打つ拍の数が違う（合計は同じ）
    mix = []
    for case in ((6, 6), (4, 8), (2, 10), (6, 6, 6), (5, 6, 7), (3, 6, 9), (2, 4, 12), (6, 6, 6, 6), (3, 5, 7, 9)):
        mix.append({"hits": "・".join(map(str, case)), "groups": len(case), "total": sum(case), **summary(mixed_weights(case))})
    wcsv(RES / "by_mix.csv", mix); out["mix"] = mix
    # 引いて数えた値・全組が同じ型
    d = [drawn([NO, 1])] + [drawn([NO * 100 + i, 1]) for i in range(1, 6)]; R = np.array(d[1:])
    s = [same_type([NO, 1])] + [same_type([NO * 100 + i, 2]) for i in range(1, 6)]; S = np.array(s[1:])
    x = types(6); seq, how = add_well(x)
    out["drawn"] = {"mean": d[0], "remake_low": R.min(0).tolist(), "remake_high": R.max(0).tolist()}
    out["same_type_any_shift"] = {"mean": s[0], "remake_low": S.min(0).tolist(), "remake_high": S.max(0).tolist()}
    out["same_type_well_shifted"] = {"mean": [R4(QUIET_RUN[u].mean()) for u in seq], "filled": [R4(COUNT[u].mean()) for u in seq],
                                     "left_pct": [pc((u != 65535).mean()) for u in seq], "three_or_more_pct": [pc((QUIET_RUN[u] >= 3).mean()) for u in seq],
                                     "all_shifts_2_3_groups": best_together(x)}
    out["other_way_20000"] = other_way()
    with open(RES / "a4148_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1
    X = np.arange(1, 5); m = [r["quiet_mean"] for r in rows[:4]]; w = out["same_type_well_shifted"]["mean"]
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    for dx, h, c, n in ((-.2, m, BLUE, "組ごとに、でたらめに型を選ぶ"), (.2, w, LIGHT, "同じ型を、空きが縮む所へずらす")):
        ax.bar(X + dx, h, .38, color=c, label=n)
        for p, v in zip(X, h):
            ax.text(p + dx, v + .08, f"{round_half_up(v, 2):.2f}", ha="center", fontsize=10)
    ax.set_xticks(X); ax.set_xticklabels([f"{g}組" for g in X]); ax.set_ylim(0, 5.5); ax.set_ylabel("続く空きの最長の平均（拍）")
    ax.set_title("組を足すほど空きは短くなるが、縮み方は小さくなる（6拍の型）"); ax.legend(frameon=False)
    save(fig, "a4148_by_groups.png", SRC)
    # 図2
    fig, axes = plt.subplots(4, 1, figsize=(8.4, 6.2), sharex=True, sharey=True); K = np.arange(0, 11)
    for g, ax in zip(range(1, 5), axes):
        h = [float(W[g] @ (QUIET_RUN == k)) * 100 for k in K]; ax.bar(K, h, .7, color=BLUE)
        for k, v in zip(K, h):
            if v >= .05:
                ax.text(k, v + 2, f"{round_half_up(v, 1)}", ha="center", fontsize=9)
        ax.axvline(m[g - 1], color=INK, ls=":", lw=1.3); ax.set_ylim(0, 80); ax.set_ylabel("割合（%）", fontsize=9.5)
        ax.text(10.4, 52, f"{g}組　平均{round_half_up(m[g - 1], 2)}拍", ha="right", fontsize=11)
    axes[-1].set_xticks(K); axes[-1].set_xlabel("いちばん長く続く空き（拍）。点線は平均"); axes[0].set_title("続く空きの最長の出方（6拍の型）")
    fig.tight_layout(); save(fig, "a4148_spread.png", SRC)
    # 図3：4組の例（1〜4組の最長がどれも平均の四捨五入になる回の始めのもの）
    rng = np.random.default_rng([NO, 3]); T = np.stack([draw(rng, 6, 2000) for _ in range(4)], 1); U = np.bitwise_or.accumulate(T, axis=1)
    k = int(np.flatnonzero((QUIET_RUN[U] == np.round(m)).all(1))[0]); C = (BLUE, ORANGE, GREEN, PURPLE); i = np.arange(BEATS)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2))
    for r in range(4):
        on = GRID[T[k, r]] == 1
        axes[0].scatter(i[on] + 1, np.full(6, 3 - r), s=120, color=C[r]); axes[0].scatter(i[~on] + 1, np.full(10, 3 - r), s=12, color=GRAY)
        hits = GRID[T[k, :r + 1]]; n = hits.sum(0); col = [GRAY if n[j] == 0 else BROWN if n[j] > 1 else C[int(hits[:, j].argmax())] for j in i]
        axes[1].scatter(i + 1, np.full(BEATS, 3 - r), s=np.where(n > 0, 120, 12), color=col)
        axes[1].text(17, 3 - r, f"最長{int(QUIET_RUN[U[k, r]])}拍", va="center", fontsize=10.5)
    axes[0].set_yticks([3, 2, 1, 0]); axes[0].set_yticklabels([f"{g}組目" for g in X]); axes[0].set_title("組ごとの型", loc="left", fontsize=11)
    axes[1].set_yticks([3, 2, 1, 0]); axes[1].set_yticklabels([f"{g}組まで" for g in X]); axes[1].set_title("重ねた音（茶色は2組以上が同時、小さい点は空く拍）", loc="left", fontsize=11)
    for ax in axes:
        ax.set_xticks(i + 1); ax.set_xlim(.3, 18.6); ax.set_ylim(-.6, 3.6)
    axes[1].set_xlabel("何拍目か（16拍目の次は1拍目につながる）")
    fig.suptitle("続く空きの最長が、平均を丸めた拍になる例", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a4148_example.png", SRC)


if __name__ == "__main__":
    main()
