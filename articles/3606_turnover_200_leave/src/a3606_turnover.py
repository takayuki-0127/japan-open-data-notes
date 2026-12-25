"""3606 満員のあと、1組が帰るたびに、空いた所へ入れるだけ次の組が入る出入りが200回続くと、敷かれている枚数は、
最初の満員のときより何%増えるのか？（敷物の場所取り）

帰る組は、敷いてある敷物から同じ確率で1つ。次の組は、敷ける位置がなくなるまで、でたらめに敷く。待っている組はいつもいる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from common import (fill, draw_field, field_check, rounded, round_half_up, mean_band, ratio_band, q_inv, FIELD_EXPECTED, FIELD_SEED, RUNS, WIDTH, DEPTH,
                    MAT, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

NO = 3606
SEEDS = [FIELD_SEED, 359701, 359702, 359703, 359704, 359705]
TIMES, MAIN = 400, 200
SRC = "出典：作成者が置いた架空のデータ（記事3606。共通の場の乱数の種 3597、出入りの乱数の種 3606）"


def draw(k, n):
    return np.random.default_rng([NO, 0 if k == 0 else 100 + k]).random((RUNS, n))


def turnover(u, w, times, snap=None, **kw):
    """返り値：枚数［回×0〜times 回の出入りのあと］、出入りごとに入った組の数［回×出入り］、はじめの満員から残る敷物の数［回×出入りのあと］、
    1回目の芝生（はじめと snap 回のあと。敷物と、はじめから敷いてある印）"""
    count, came, stay, view = [], [], [], None
    for i, (r, f) in enumerate(zip(u, w)):
        lawn = fill(r, **kw); old = [True] * len(lawn.mats); j = 0; c, e, s = [len(old)], [], [len(old)]
        if i == 0:
            view = [(list(lawn.mats), list(old))]
        for t in range(1, times + 1):
            g = int(f[j] * len(lawn.mats)); lawn.take(g); old.pop(g); j += 1; n = 0
            while lawn.pick(lawn.free(), f[j]):
                j += 1; n += 1; old.append(False)
            j += 1; e.append(n); c.append(len(old)); s.append(sum(old))
            if i == 0 and t == snap:
                view.append((list(lawn.mats), list(old)))
        count.append(c); came.append(e); stay.append(s)
    return np.array(count), np.array(came), np.array(stay), view


def r4(v):
    if isinstance(v, (list, tuple)):
        return [r4(i) for i in v]
    if isinstance(v, dict):
        return {k: r4(i) for k, i in v.items()}
    return round_half_up(v, 4) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, np.integer) else v)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join("" if v is None else str(v) for v in x.values()) + "\n")


def at(n, t):
    r = ratio_band(n[:, t], n[:, 0])
    return {"mats": mean_band(n[:, t]), "gain": mean_band(n[:, t] - n[:, 0]), "gain_pct": [100 * (v - 1) for v in r], "not_more_runs": int((n[:, t] <= n[:, 0]).sum()),
            "sd": float(n[:, t].std(ddof=1)), "min": int(n[:, t].min()), "max": int(n[:, t].max())}


def steps(n, times):
    """50回ごとの増え"""
    return {f"{a + 1}-{a + 50}": mean_band(n[:, a + 50] - n[:, a]) for a in range(0, times, 50)}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    u = draw_field(); w = draw(0, 1600); n, came, stay, view = turnover(u, w, TIMES, MAIN)
    out["first_full"] = mean_band(n[:, 0])
    out["after"] = {str(t): at(n, t) for t in (10, 20, 50, 100, 150, 200, 250, 300, 350, 400)}
    out["gain_per_50"] = steps(n, TIMES)
    g = n[:, MAIN] - n[:, 0]; out["after"]["200"] |= {"gain_q10": int(q_inv(g, .1)), "gain_q90": int(q_inv(g, .9)), "gain_min": int(g.min()), "gain_max": int(g.max()),
                                                       "down_runs_at_any_time": int((np.diff(n, axis=1) < 0).any(1).sum())}
    out["share_of_exits_by_groups_in_pct"] = {f"{a + 1}-{a + 50}": {"1": float(100 * (came[:, a:a + 50] == 1).mean()), "2": float(100 * (came[:, a:a + 50] == 2).mean()),
                                                                     "3_or_more": float(100 * (came[:, a:a + 50] >= 3).mean()), "max": int(came[:, a:a + 50].max()),
                                                                     "min": int(came[:, a:a + 50].min())} for a in range(0, TIMES, 50)}
    out["mats_left_from_first_full"] = {str(t): float(stay[:, t].mean()) for t in (50, 100, 200, 400)}
    print(out["after"]["200"]["gain_pct"], out["gain_per_50"], flush=True)
    re = []
    for k in range(1, 6):
        m = turnover(draw_field(SEEDS[k]), draw(k, 800), MAIN)[0]; re.append((m.mean(0), at(m, MAIN)["gain_pct"][0], {s: v[0] for s, v in steps(m, MAIN).items()}))
        print("remake", k, re[-1][1], flush=True)
    out["remake"] = {"first_full": [min(r[0][0] for r in re), max(r[0][0] for r in re)], "mats_200": [min(r[0][200] for r in re), max(r[0][200] for r in re)],
                     "gain_pct_200": [min(r[1] for r in re), max(r[1] for r in re)], "gain_per_50": {s: [min(r[2][s] for r in re), max(r[2][s] for r in re)] for s in re[0][2]}}
    # 置き方の確かめ（はじめの300回）
    out["by_setting"] = {"main_first_300_runs": at(n[:300], MAIN) | {"first_full": mean_band(n[:300, 0]), "gain_per_50": steps(n[:300], MAIN)}}
    for name, kw in (("no_edge", dict(wrap=True)), ("lawn_40x15", dict(width=400, depth=150)), ("step_5cm", dict(sizes=((2 * MAT,) * 2,), width=2 * WIDTH, depth=2 * DEPTH))):
        m = turnover(u[:300], w[:300], MAIN, **kw)[0]; out["by_setting"][name] = at(m, MAIN) | {"first_full": mean_band(m[:, 0]), "gain_per_50": steps(m, MAIN)}
        print(name, out["by_setting"][name]["gain_pct"], flush=True)
    out = r4(out)
    with open(RES / "a3606_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "gain_per_50.csv", [{"exits": s, "gain": v[0], "gain_low": v[1], "gain_high": v[2],
                                    "remake_min": out["remake"]["gain_per_50"].get(s, [None] * 2)[0], "remake_max": out["remake"]["gain_per_50"].get(s, [None] * 2)[1]}
                                   | {"exits_with_" + k: v2 for k, v2 in out["share_of_exits_by_groups_in_pct"][s].items()} for s, v in out["gain_per_50"].items()])
    wcsv(DATA / "mean_mats_by_exit.csv", [{"exits": t, "mats": r4(float(n[:, t].mean())), "left_from_first_full": r4(float(stay[:, t].mean()))} for t in range(0, TIMES + 1)])
    wcsv(DATA / "runs.csv", [{"run": i + 1} | {f"after_{t}": int(n[i, t]) for t in (0, 10, 50, 100, 200, 400)} for i in range(RUNS)])

    # 図1：出入りの回数と枚数、50回ごとの増え
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]}); ax = axes[0]
    ax.plot(range(TIMES + 1), n.mean(0), color=ORANGE, lw=2, label="出入りのあと（1,000回の平均）")
    for i, r in enumerate(re):
        ax.plot(range(0, MAIN + 1, 50), r[0][::50], "o", color=GRAY, ms=4, zorder=1, label="作り直し5通り（200回まで）" if i == 0 else None)
    ax.plot(0, n[:, 0].mean(), "o", color=BLUE, ms=8, label="最初の満員", zorder=4); ax.axhline(n[:, 0].mean(), color=BLUE, lw=.8, ls=":")
    ax.axvline(200, color=INK, lw=.8, ls=":"); a = out["after"]["200"]
    ax.annotate(f"200回：{round_half_up(a['mats'][0], 1)}枚\n（+{round_half_up(a['gain_pct'][0], 1)}%）", (200, a["mats"][0]), (215, 88), fontsize=10)
    ax.set_ylim(0, 112); ax.set_xlim(-8, 408); ax.set_xlabel("出入りの回数（帰った組の数）"); ax.set_ylabel("敷かれている枚数（枚）"); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("枚数は200回のあとも増え続ける", fontsize=12)
    ax = axes[1]; v = np.array(list(out["gain_per_50"].values())); xs = np.arange(len(v)); ax.bar(xs, v[:, 0], color=ORANGE, width=.65); ax.vlines(xs, v[:, 1], v[:, 2], color=INK, lw=1)
    for x, y in zip(xs, v):
        ax.text(x, y[2] + .1, f"{round_half_up(y[0], 2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(xs, [s.replace("-", "〜\n") for s in out["gain_per_50"]], fontsize=9); ax.set_ylim(0, 7.2); ax.set_xlabel("出入りの回数"); ax.set_ylabel("50回の間に増えた枚数（枚）"); ax.set_title("50回ごとの増えは小さくなっていく", fontsize=12)
    fig.tight_layout(); save(fig, "a3606_mats_by_exit.png", SRC + "。縦の細い線は平均の95%の幅")

    # 図2：1回目の芝生
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (mats, old), tt in zip(axes, view, ("最初の満員", "出入り200回のあと")):
        ax.add_patch(Rectangle((0, 0), WIDTH, DEPTH, fc="white", ec=INK, lw=1.2))
        for (x, y, _), o in zip(mats, old):
            ax.add_patch(Rectangle((x, y), MAT, MAT, fc=BLUE if o else ORANGE, ec=INK, lw=.5))
        ax.set_xlim(-3, WIDTH + 3); ax.set_ylim(-3, DEPTH + 3); ax.set_aspect("equal"); ax.set_xticks(range(0, 301, 50), range(0, 31, 5)); ax.set_yticks(range(0, 201, 50), range(0, 21, 5))
        ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）"); ax.set_title(f"{tt}：{len(mats)}枚", fontsize=12)
    fig.legend(handles=[Patch(fc=BLUE, ec=INK, label="最初の満員から敷いてある"), Patch(fc=ORANGE, ec=INK, label="出入りの間に敷かれた")], ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, .04), fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, 1)); save(fig, "a3606_lawn_from_above.png", SRC + "。1回目の芝生", y=-.05)

    # 図3：1,000回の分布
    fig, ax = plt.subplots(figsize=(8.5, 4.3)); bins = np.arange(n.min() - .5, n[:, [0, 200]].max() + 1.5)
    ax.hist(n[:, 0], bins=bins, color=BLUE, alpha=.85, label="最初の満員", rwidth=.9); ax.hist(n[:, 200], bins=bins, color=ORANGE, alpha=.75, label="出入り200回のあと", rwidth=.9)
    ax.set_xlabel("敷かれている枚数（枚）"); ax.set_ylabel("回の数（1,000回のうち）"); ax.legend(frameon=False); ax.set_title("1,000回の散らばり", fontsize=12)
    save(fig, "a3606_spread.png", SRC)


if __name__ == "__main__":
    main()
