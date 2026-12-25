"""3608 敷物の広さを4平方mのまま、2m角から4m×1mの細長い形に変えると、入る枚数は同じままなのか、
長い辺を横にそろえるのと、縦横まちまちに敷くのとで、何枚ずつ動くのか？（敷物の場所取り）

横：4mの辺が芝生の30mの辺に平行。縦：20mの辺に平行。まちまち：横向きと縦向きの、入る（位置・向き）の全部から同じ確率で1つ選ぶ。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from common import (Lawn, fill, full_counts, draw_field, field_check, rounded, round_half_up, mean_band, ratio_band, FIELD_EXPECTED, FIELD_SEED, RUNS,
                    WIDTH, DEPTH, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

NO = 3608
SEEDS = [FIELD_SEED, 359701, 359702, 359703, 359704, 359705]
SRC = "出典：作成者が置いた架空のデータ（記事3608。乱数の種 3597）"


def both_ways(u, a, b, coin=None, **kw):
    """a×b の敷物を横向き・縦向きのどちらでも敷く。coin［回×組］があれば、0.5より小さい組は横向き、ほかは縦向きを先に選び、
    その向きで入らないときだけもう片方で敷く。返り値：満員の枚数・横向きの枚数・1回目の敷物"""
    out, side, view = [], [], None
    for t, r in enumerate(u):
        lawn = Lawn(sizes=((a, b), (b, a)), **kw)
        for j, v in enumerate(r):
            f = [lawn.free(0), lawn.free(1)]
            if len(f[0]) + len(f[1]) == 0:
                break
            if coin is not None:
                c = int(coin[t, j] >= .5); c = c if len(f[c]) else 1 - c; f[1 - c] = f[c][:0]
            i = int(v * (len(f[0]) + len(f[1]))); k = int(i >= len(f[0])); s = int(f[k][i - k * len(f[0])]); w = lawn.cover[k].shape[1]
            lawn.put(s % w, s // w, k)
        out.append(len(lawn.mats)); side.append(sum(m[2] == 0 for m in lawn.mats)); view = lawn.mats if view is None else view
    return np.array(out), np.array(side), view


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


def versus(n, n0):
    return {"full": mean_band(n), "diff": mean_band(n - n0), "diff_pct": [100 * (v - 1) for v in ratio_band(n, n0)], "less_runs": int((n < n0).sum()), "same_runs": int((n == n0).sum())}


def three(u, a, b, n0, **kw):
    """横・縦・まちまちの、2m角との比べ"""
    x, y, z = full_counts(u, sizes=((a, b),), **kw), full_counts(u, sizes=((b, a),), **kw), both_ways(u, a, b, **kw)
    return {"sideways": versus(x, n0), "upright": versus(y, n0), "both": versus(z[0], n0) | {"sideways_mats": mean_band(z[1])}}, (x, y, z[0], z[2])


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    u = draw_field(); n0 = full_counts(u); out["square_2m"] = mean_band(n0)
    out["long_4x1"], (x, y, z, _) = three(u, 40, 10, n0); print(out["long_4x1"], flush=True)
    out["both_minus_sideways"] = mean_band(z - x)
    out["other_shapes"] = {name: three(u, a, b, n0)[0] for name, a, b in (("2.5x1.6", 25, 16), ("5x0.8", 50, 8))}; print(out["other_shapes"], flush=True)
    c = both_ways(u, 40, 10, np.random.default_rng([NO, 0]).random(u.shape)); out["half_choose_way_first"] = versus(c[0], n0)
    re = []
    for k in range(1, 6):
        v = draw_field(SEEDS[k]); re.append(three(v, 40, 10, full_counts(v))[0]); print("remake", k, [d["diff"] for d in re[-1].values()], flush=True)
    out["remake"] = {w: {"range": [min(r[w]["diff"][0] for r in re), max(r[w]["diff"][0] for r in re)], "bands": [r[w]["diff"] for r in re]} for w in ("sideways", "upright", "both")}
    # 置き方の確かめ（端のない芝生と形は400回、刻み5cmは200回）
    out["by_setting"] = {}
    for name, m, f, kw in (("no_edge", 400, 1, dict(wrap=True)), ("lawn_20x30", 400, 1, dict(width=200, depth=300)), ("lawn_40x15", 400, 1, dict(width=400, depth=150)), ("step_5cm", 200, 2, dict(width=600, depth=400))):
        q = full_counts(u[:m], sizes=((20 * f, 20 * f),), **kw); out["by_setting"][name] = {"runs": m, "square_2m": mean_band(q)} | three(u[:m], 40 * f, 10 * f, q, **kw)[0]
        print(name, {k: d["diff"] for k, d in out["by_setting"][name].items() if isinstance(d, dict)}, flush=True)
    # 端のない芝生で、置ける位置の刻みを変える
    out["no_edge_by_step"] = {}
    for name, m, f in (("20cm", 1000, .5), ("10cm", 1000, 1), ("5cm", 400, 2)):
        kw = dict(width=int(300 * f), depth=int(200 * f), wrap=True); q = full_counts(u[:m], sizes=((int(20 * f),) * 2,), **kw)
        out["no_edge_by_step"][name] = {"runs": m, "square_2m": mean_band(q), "sideways": versus(full_counts(u[:m], sizes=((int(40 * f), int(10 * f)),), **kw), q),
                                        "both": versus(both_ways(u[:m], int(40 * f), int(10 * f), **kw)[0], q)}
        print(name, out["no_edge_by_step"][name], flush=True)
    small = full_counts(u, sizes=((16, 16),)); out["square_1.6m"] = {"full": mean_band(small), "times": ratio_band(small, n0)}
    out = r4(out)
    with open(RES / "a3608_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    names = {"main_4x1": out["long_4x1"], "2.5x1.6": out["other_shapes"]["2.5x1.6"], "5x0.8": out["other_shapes"]["5x0.8"]} | out["by_setting"]
    wcsv(RES / "by_setting.csv", [{"setting": k, "way": w, "full": d[w]["full"][0], "diff": d[w]["diff"][0], "diff_low": d[w]["diff"][1], "diff_high": d[w]["diff"][2], "diff_pct": d[w]["diff_pct"][0]}
                                  for k, d in names.items() for w in ("sideways", "upright", "both")])
    wcsv(RES / "remake.csv", [{"remake": i + 1} | {f"{w}_{b}": r4(r[w]["diff"][j]) for w in ("sideways", "upright", "both") for j, b in enumerate(("diff", "low", "high"))} for i, r in enumerate(re)])
    wcsv(DATA / "runs.csv", [{"run": i + 1, "square_2m": int(n0[i]), "sideways": int(x[i]), "upright": int(y[i]), "both": int(z[i])} for i in range(RUNS)])

    sty = {"square": dict(fc=BLUE, ec=INK), "sideways": dict(fc="white", ec=ORANGE), "upright": dict(fc="white", ec=ORANGE, hatch="///"), "both": dict(fc=ORANGE, ec=INK)}
    lab = {"square": "2m角", "sideways": "4m×1m\n横にそろえる", "upright": "4m×1m\n縦にそろえる", "both": "4m×1m\n縦横まちまち"}
    # 図1：入る枚数と、2m角との差
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6)); ax = axes[0]
    for i, w in enumerate(sty):
        m = out["square_2m"] if w == "square" else out["long_4x1"][w]["full"]; ax.bar(i, m[0], width=.62, lw=1.5, **sty[w]); ax.vlines(i, m[1], m[2], color=INK, lw=1.2)
        ax.text(i, m[2] + 1.5, f"{round_half_up(m[0], 1)}枚", ha="center", fontsize=10)
    ax.set_xticks(range(4), lab.values(), fontsize=10); ax.set_ylim(0, 105); ax.set_ylabel("入る枚数（枚）"); ax.set_title("入る枚数（どれも1枚4平方m）", fontsize=12)
    ax = axes[1]; ax.axhline(0, color=BLUE, lw=1.5); ax.text(1, .15, "2m角の枚数", color=BLUE, fontsize=10, ha="center")
    for i, w in enumerate(("sideways", "upright", "both")):
        d = out["long_4x1"][w]["diff"]; ax.bar(i, d[0], width=.55, lw=1.5, **sty[w]); ax.vlines(i, d[1], d[2], color=INK, lw=1.4)
        ax.plot([i + .18] * 5, [r[w]["diff"][0] for r in re], "o", color=GRAY, ms=4, zorder=4, label="作り直し5通り" if i == 0 else None)
        up = max(d[2], *[r[w]["diff"][0] for r in re]); dn = min(d[1], *[r[w]["diff"][0] for r in re])
        ax.text(i, up + .15 if d[0] > 0 else dn - .4, f"{round_half_up(d[0], 2):+.2f}".replace("-", "−"), ha="center", fontsize=10)
    ax.set_xticks(range(3), list(lab.values())[1:], fontsize=10); ax.set_ylim(-2.5, 6); ax.set_ylabel("2m角との差（枚）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("2m角との差", fontsize=12)
    fig.tight_layout(); save(fig, "a3608_full_by_way.png", SRC + "。1,000回の平均。縦の細い線は95%の幅")

    # 図2：1回目から順に見て、4つの枚数がどれも平均と1枚以内になる初めの回
    four = np.array([n0, x, y, z]).T; t = int(np.flatnonzero((abs(four - four.mean(0)) <= 1).all(1))[0]); view = both_ways(u[t:t + 1], 40, 10)[2]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2)); sq, sw, up = fill(u[t]).mats, fill(u[t], sizes=((40, 10),)).mats, fill(u[t], sizes=((10, 40),)).mats
    for ax, w, mats, size in zip(axes.flat, sty, (sq, sw, up, view), (((20, 20),), ((40, 10),), ((10, 40),), ((40, 10), (10, 40)))):
        ax.add_patch(Rectangle((0, 0), WIDTH, DEPTH, fc="#f4f4f2", ec=INK, lw=1.2))
        for x0, y0, k in mats:
            ax.add_patch(Rectangle((x0, y0), *size[k], lw=.8, **sty[w]))
        ax.set_xlim(-3, WIDTH + 3); ax.set_ylim(-3, DEPTH + 3); ax.set_aspect("equal"); ax.set_xticks(range(0, 301, 50), range(0, 31, 5)); ax.set_yticks(range(0, 201, 50), range(0, 21, 5))
        ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）"); ax.set_title(f"{lab[w].replace(chr(10), ' ')}：{len(mats)}枚", fontsize=12)
    fig.tight_layout(); save(fig, "a3608_lawn_from_above.png", SRC + f"。{t + 1}回目の芝生。4つの枚数がどれも平均と1枚以内の、初めの回")

    # 図3：形と置き方を変えた、2m角との差
    rows = [("主な場（4m×1m）", "main_4x1"), ("2.5m×1.6m", "2.5x1.6"), ("5m×0.8m", "5x0.8"), ("端のない芝生", "no_edge"), ("芝生20m×30m", "lawn_20x30"), ("芝生40m×15m", "lawn_40x15"), ("置ける位置5cm刻み", "step_5cm")]
    fig, ax = plt.subplots(figsize=(9, 5)); mk = {"sideways": dict(marker="o", mfc="white", mec=ORANGE), "upright": dict(marker="^", mfc="white", mec=ORANGE), "both": dict(marker="o", mfc=ORANGE, mec=ORANGE)}
    for i, (_, key) in enumerate(rows):
        for j, w in enumerate(mk):
            d = names[key][w]["diff"]; yy = -i - (j - 1) * .22; ax.hlines(yy, d[1], d[2], color=INK, lw=1); ax.plot(d[0], yy, ls="", ms=7, **mk[w], label=lab[w].split("\n")[1] if i == 0 else None)
    ax.axvline(0, color=BLUE, lw=1.5); ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows]); ax.set_xlabel("2m角との差（枚）"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    ax.set_title("まちまちは試したどの場でも2m角より多い", fontsize=12); save(fig, "a3608_other_settings.png", SRC + "。横の細い線は95%の幅。青い線は同じ場の2m角", y=-.07)


if __name__ == "__main__":
    main()
