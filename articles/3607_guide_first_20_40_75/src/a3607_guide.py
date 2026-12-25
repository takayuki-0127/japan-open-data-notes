"""3607 最初の20組・40組・75組だけを係が隅から詰めて案内し、あとは好きに敷いてもらうと、満員の枚数は何枚ずつ増え、
同じ20組を途中から案内すると増えは何枚に減るのか？（敷物の場所取り）

隅から詰める：下の行の左から横に並べる。途中からの案内：好きに敷かれたあとで、敷ける位置のうち下の行のいちばん左へ1組ずつ。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from common import (Lawn, fill, full_counts, draw_field, field_check, rounded, round_half_up, mean_band, ratio_band, FIELD_EXPECTED, FIELD_SEED, RUNS,
                    WIDTH, DEPTH, MAT, TILES, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

SEEDS = [FIELD_SEED, 359701, 359702, 359703, 359704, 359705]
LATE20 = [0, 10, 20, 30, 40, 50, 55]
LATE40 = [0, 20, 35]
SRC = "出典：作成者が置いた架空のデータ（記事3607。乱数の種 3597）"


def spots(order, width=WIDTH, depth=DEPTH, mat=MAT):
    """案内する位置の順。row：横に1行ずつ、col：縦に1列ずつ、block：隅から四角く、ring：ふちに沿って"""
    X, Y = range(0, width - mat + 1, mat), range(0, depth - mat + 1, mat)
    if order == "col":
        return [(x, y) for x in X for y in Y]
    p = [(x, y) for y in Y for x in X]
    if order == "block":
        p.sort(key=lambda q: (max(q), q[1], q[0]))
    if order == "ring":
        p.sort(key=lambda q: (min(q[0], width - mat - q[0], q[1], depth - mat - q[1]), q[1], q[0]))
    return p


def guided(u, m, late=0, order="row", first=False, **kw):
    """late 組が好きに敷いたあとの m 組を係が案内し、残りは好きに敷く。返り値：満員の枚数と、案内できた組の数の合計（first なら1回目の芝生も）"""
    out, done, view = [], 0, None; p = spots(order, kw.get("width", WIDTH), kw.get("depth", DEPTH), kw["sizes"][0][0] if "sizes" in kw else MAT)
    for r in u:
        lawn = Lawn(**kw)
        if late:
            for v in r[:late]:
                lawn.pick(lawn.free(), v)
            done += sum(lawn.pick(lawn.free(), 0.0) for _ in range(m))     # 0.0 は一覧の1番目＝下の行のいちばん左
        else:
            for x, y in p[:m]:
                lawn.put(x, y)
            done += m
        fill(r, lawn=lawn, start=late + m); out.append(len(lawn.mats)); view = lawn.mats if view is None else view
    return (np.array(out), done, view) if first else (np.array(out), done)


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


def gain(n, n0, m, done=None):
    d = {"full": mean_band(n), "gain": mean_band(n - n0), "gain_per_group": float((n - n0).mean() / m), "not_more_runs": int((n <= n0).sum())}
    return d if done is None else d | {"guided_per_run": done / len(n)}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    u = draw_field(); n0 = full_counts(u); out["no_guide"] = mean_band(n0); keep = {}
    out["guide_20_by_start"], out["guide_40_by_start"] = {}, {}
    for m, lates, key in ((20, LATE20, "guide_20_by_start"), (40, LATE40, "guide_40_by_start")):
        for a in lates:
            n, done = guided(u, m, a); keep[m, a] = n; d = gain(n, n0, m, done)
            if a:
                d |= {"share_of_first_pct": [100 * v for v in ratio_band(n - n0, keep[m, 0] - n0)], "not_less_than_first_runs": int((n >= keep[m, 0]).sum())}
            out[key][str(a)] = d; print(m, a, d["gain"], done / RUNS, flush=True)
    out["guide_first"] = {}
    for m in (20, 40, 75):
        n = keep[m, 0] if m < 75 else guided(u, m)[0]; keep[m, 0] = n
        out["guide_first"][str(m)] = gain(n, n0, m) | {"guess_by_area": float(m - m * n0.mean() / TILES)} | {o: mean_band(guided(u, m, 0, o)[0] - n0) for o in ("col", "block", "ring")}
    out["ring_minus_block_75"] = mean_band(guided(u, 75, 0, "ring")[0] - guided(u, 75, 0, "block")[0])
    print(out["guide_first"], flush=True)
    re = []
    for k in range(1, 6):
        v = draw_field(SEEDS[k]); z = full_counts(v); re.append({f"{m}_{a}": float((guided(v, m, a)[0] - z).mean()) for m, a in [(20, a) for a in LATE20] + [(40, a) for a in LATE40] + [(75, 0)]}); print("remake", k, re[-1], flush=True)
    out["remake"] = {k: [min(r[k] for r in re), max(r[k] for r in re)] for k in re[0]}
    out["by_setting"] = {}
    for name, kw in (("lawn_40x15", dict(width=400, depth=150)), ("step_5cm", dict(sizes=((2 * MAT,) * 2,), width=2 * WIDTH, depth=2 * DEPTH))):
        z = full_counts(u[:300], **kw); out["by_setting"][name] = {"no_guide": mean_band(z)} | {f"20_{a}": mean_band(guided(u[:300], 20, a, **kw)[0] - z) for a in (0, 20, 40)}
        print(name, out["by_setting"][name], flush=True)
    out = r4(out)
    with open(RES / "a3607_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = []
    for m, key in ((20, "guide_20_by_start"), (40, "guide_40_by_start")):
        for a, d in out[key].items():
            r = out["remake"][f"{m}_{a}"]; s = d.get("share_of_first_pct", [None] * 3)
            rows.append({"guided": m, "after": a, "full": d["full"][0], "gain": d["gain"][0], "gain_low": d["gain"][1], "gain_high": d["gain"][2], "share_of_first_pct": s[0], "share_low": s[1], "share_high": s[2],
                         "not_more_runs": d["not_more_runs"], "not_less_than_first_runs": d.get("not_less_than_first_runs"), "remake_min": r[0], "remake_max": r[1]})
    wcsv(RES / "by_start.csv", rows)
    wcsv(RES / "remake.csv", [{"remake": i + 1} | r4(r) for i, r in enumerate(re)])
    wcsv(DATA / "runs.csv", [{"run": i + 1, "no_guide": int(n0[i])} | {f"guide{m}_after{a}": int(keep[m, a][i]) for m, a in ((20, 0), (20, 20), (20, 40), (20, 55), (40, 0), (75, 0))} for i in range(RUNS)])

    # 図1：いつ案内するか
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.8, 1]})
    for ax, m, lates, key, top in ((axes[0], 20, LATE20, "guide_20_by_start", 11), (axes[1], 40, LATE40, "guide_40_by_start", 22)):
        for i, a in enumerate(lates):
            g = out[key][str(a)]["gain"]
            ax.bar(i, g[0], width=.62, fc=ORANGE if a == 0 else "white", ec=ORANGE, hatch=None if a == 0 else "///", lw=1.2); ax.vlines(i, g[1], g[2], color=INK, lw=1.2)
            ax.plot([i + .2] * 5, [r[f"{m}_{a}"] for r in re], "o", color=GRAY, ms=3.5, zorder=4)
            ax.text(i, max(g[2], max(r[f"{m}_{a}"] for r in re)) + top * .015, f"+{round_half_up(g[0], 1)}", ha="center", fontsize=10)
        ax.set_xticks(range(len(lates)), ["はじめ\nから"] + [f"{a}組の\nあと" for a in lates[1:]]); ax.set_ylim(0, top); ax.set_ylabel("満員の枚数の増え（枚）"); ax.set_title(f"案内するのは{m}組だけ", fontsize=12); ax.set_xlabel("案内を始めるとき")
    fig.legend(handles=[Patch(fc=ORANGE, ec=ORANGE, label="はじめから案内"), Patch(fc="white", ec=ORANGE, hatch="///", label="途中から案内"), plt.Line2D([], [], marker="o", ls="", color=GRAY, ms=4, label="作り直し5通り")], ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, .04), fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, 1)); save(fig, "a3607_gain_by_start.png", SRC + "。1,000回の平均。縦の細い線は95%の幅。だれも案内しない芝生との差", y=-.05)

    # 図2：1回目から順に見て、3つの枚数（案内なし・はじめから・40組のあと）がどれも平均と1枚以内になる初めの回
    three = np.array([n0, keep[20, 0], keep[20, 40]]).T; t = int(np.flatnonzero((abs(three - three.mean(0)) <= 1).all(1))[0]); pic = {a: guided(u[t:t + 1], 20, a, first=True)[2] for a in (0, 40)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, a, tt in zip(axes, (0, 40), ("はじめの20組を案内", "40組のあとの20組を案内")):
        ax.add_patch(Rectangle((0, 0), WIDTH, DEPTH, fc="white", ec=INK, lw=1.2)); mats = pic[a]
        for i, (x, y, _) in enumerate(mats):
            g = a <= i < a + 20; ax.add_patch(Rectangle((x, y), MAT, MAT, fc=BLUE if not g else ORANGE if a == 0 else "white", ec=INK if not g or a == 0 else ORANGE, hatch="////" if g and a else None, lw=.5))
            if g and a:
                ax.add_patch(Rectangle((x, y), MAT, MAT, fc="none", ec=INK, lw=.5))
        ax.set_xlim(-3, WIDTH + 3); ax.set_ylim(-3, DEPTH + 3); ax.set_aspect("equal"); ax.set_xticks(range(0, 301, 50), range(0, 31, 5)); ax.set_yticks(range(0, 201, 50), range(0, 21, 5))
        ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）"); ax.set_title(f"{tt}：満員 {len(mats)}枚", fontsize=12)
    fig.legend(handles=[Patch(fc=BLUE, ec=INK, label="好きに敷いた組"), Patch(fc=ORANGE, ec=INK, label="案内した組（はじめから）"), Patch(fc="white", ec=ORANGE, hatch="////", label="案内した組（途中から）")], ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, .04), fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, 1)); save(fig, "a3607_lawn_from_above.png", SRC + f"。{t + 1}回目の芝生（だれも案内しないと{n0[t]}枚）。3つの枚数がどれも平均と1枚以内の、初めの回", y=-.05)

    # 図3：案内する組の数
    fig, ax = plt.subplots(figsize=(8, 4.4)); ms = (20, 40, 75)
    g = np.array([out["guide_first"][str(m)]["gain"] for m in ms]); ax.bar(ms, g[:, 0], width=9, color=ORANGE, label="数えた増え（はじめから案内）"); ax.vlines(ms, g[:, 1], g[:, 2], color=INK, lw=1.2)
    e = 1 - n0.mean() / TILES; ax.plot([0, 80], [0, 80 * e], ls=":", color=INK, label="広さの割合からの見込み")
    for m, v in zip(ms, g):
        ax.text(m, v[0] / 2, f"+{round_half_up(v[0], 1)}", ha="center", fontsize=11, color="white")
    ax.set_xticks(ms, [f"{m}組" for m in ms]); ax.set_xlim(0, 85); ax.set_ylim(0, 38); ax.set_xlabel("はじめに案内する組の数"); ax.set_ylabel("満員の枚数の増え（枚）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("増えは案内した組の数にほぼ比例する", fontsize=12)
    save(fig, "a3607_gain_by_groups.png", SRC + "。1,000回の平均。縦の細い線は95%の幅")


if __name__ == "__main__":
    main()
