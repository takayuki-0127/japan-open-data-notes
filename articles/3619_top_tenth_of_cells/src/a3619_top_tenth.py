"""3619：よく踏まれた1割のマスの受け持ち（踏まれると歩きやすくなる草と、ならない草）"""
import copy, csv, json, sys
from common import *

VAR = {"別の6か所の出入り口": dict(gates=GATES_B), "感じ方のぶれを5%に": dict(feel=0.05), "踏まれていない草の歩きにくさを1.6に": dict(hard=1.6), "16方向に進める": dict(ways=16)}
SEEDS = (360901, 360902, 360903, 360904, 360905)
R4 = lambda v: round_half_up(v, 4)
band = lambda v: [R4(x) for x in mean_band(v)]                      # 平均・幅の下・幅の上
pct = lambda a, b: [R4(100 * x) for x in ratio_band(a, b)]          # 平均どうしの割り算（%）と幅
area = lambda s, line=LINE: cells(trail(s["trod"], line)).astype(float)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def write_json(name, d):
    (RES / name).write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def checked(s):
    got = rounded(field_check(s)); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def lawn_map(ax, layers, title, gates=GATES):
    """芝生の地図。layers は（マス, 色, 名前）の並びで、後のものを上に塗る"""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    im = np.ones((SIDE, SIDE, 3)) * np.array(to_rgb("#f3f5ee")); im[~GRASS] = to_rgb("#d6d5cf")
    for m, c, _ in layers:
        im[m] = to_rgb(c)
    ax.imshow(im, origin="lower", interpolation="nearest"); ax.set_title(title, fontsize=11, pad=15)
    for (x, y), n in zip(gates, "ABCDEF"):
        dx, dy = (0, -1.7) if y == 0 else (0, 1.7) if y == SIDE - 1 else (-1.7, 0) if x == 0 else (1.7, 0)
        ax.plot(x, y, "o", color=INK, ms=4, clip_on=False); ax.text(x + dx, y + dy, n, ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    for v in ax.spines.values():
        v.set_visible(False)
    return [Patch(color=c, label=n) for _, c, n in layers]


SOURCE = "作成者が置いた架空の芝生（乱数の種 3609）"


TENTH = 84                    # 841マスの1割


def blocks(runs, seed, grow, **kw):
    """300人ずつ10回に分けて続けて歩かせる。300人ごとの通った回数と、つないだ結果"""
    g = generators(runs, seed); trod = None; ps, ls, gs, keep = [], [], [], {}
    for b in range(10):
        s = simulate(runs, groups=30, gens=g, trod=trod, grow=grow, keep_at=(10,) if b == 3 else (), **kw); trod = s["trod"]; ps.append(s["passes"]); ls.append(s["length"]); gs.append(s["grass"])
        if b == 0: keep[30] = trod
        if b == 3: keep[100] = s["keep"][10]
    return ps, {"trod": trod, "passes": sum(ps), "length": np.concatenate(ls, 1), "grass": np.concatenate(gs, 1), "keep": keep}


def shares(p, n=TENTH):
    """芝生ごとの、上の n マスの割合（草を通った回数が0の芝生は nan）"""
    q = -np.sort(-p[:, GRASS], 1); t = q.sum(1).astype(float); return np.where(t > 0, q[:, :n].sum(1) / np.where(t > 0, t, 1), np.nan)


def half_cells(p):
    q = -np.sort(-p[:, GRASS], 1); c = q.cumsum(1); return (2 * c < c[:, -1:]).sum(1) + 1


def sp(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]; return [R4(100 * x) for x in mean_band(v)]


def pair(runs, seed, **kw):
    a, b = (simulate(runs, seed=seed, grow=g, **kw)["passes"] for g in (True, False))
    return {"grow": sp(shares(a)), "still": sp(shares(b)), "gap_points": sp(shares(a) - shares(b)), "half_grow": band(half_cells(a)), "half_still": band(half_cells(b)), "lawns_grow_higher": int((shares(a) > shares(b)).sum())}


def top_mask(p, n=TENTH):
    """よく踏まれた n マス（同じ回数なら下の行・左の列が先）"""
    q = np.where(GRASS, p, -1).reshape(len(p), -1); j = np.argsort(-q, 1, kind="stable")[:, :n]; m = np.zeros(q.shape, bool); np.put_along_axis(m, j, True, 1); return m.reshape(p.shape)


def main():
    pa, A = blocks(RUNS, FIELD_SEED, True); pb, B = blocks(RUNS, FIELD_SEED, False); fc = checked(A); a, b = A["passes"], B["passes"]; o = {"field_check": fc}
    m = trail(A["trod"]); ta, tb = top_mask(a), top_mask(b); G = lambda p: p[:, GRASS]
    for name, p in (("grow", a), ("still", b)):
        v = shares(p); o[name] = {"top_tenth": sp(v), "top_tenth_q10_q90_min_max": [R4(100 * float(x)) for x in (q_inv(v, .1), q_inv(v, .9), v.min(), v.max())], "cells_for_half": band(half_cells(p)), "cells_for_half_percent_of_841": R4(100 * half_cells(p).mean() / 841),
                                  "never_stepped": band((G(p) == 0).sum(1)), "grass_passes": band(G(p).sum(1)), "grass_cells_per_person": R4(G(p).sum(1).mean() / 3000), "top": {f"上の{k}マス": sp(shares(p, k)) for k in (8, 42, 84, 168, 252)}}
    o["gap_points"] = sp(shares(a) - shares(b)); o["lawns_grow_higher"] = int((shares(a) > shares(b)).sum())
    o["trail"] = {"cells": band(cells(m)), "share": sp(np.where(m, a, 0).sum((1, 2)) / G(a).sum(1))}
    o["same_top_cells"] = {"both_in_top84": band(cells(ta & tb)), "share_in_still_of_grow_top84": sp(np.where(ta, b, 0).sum((1, 2)) / G(b).sum(1)), "share_in_grow_of_still_top84": sp(np.where(tb, a, 0).sum((1, 2)) / G(a).sum(1))}
    t = []
    for i in range(10):
        t.append([f"{300 * i + 1}〜{300 * i + 300}人目", *sp(shares(pa[i])), *sp(shares(pb[i])), band((G(pa[i]) == 0).sum(1))[0], band((G(pb[i]) == 0).sum(1))[0], R4(G(pa[i]).sum(1).mean()), R4(G(pb[i]).sum(1).mean())])
    write_csv(RES / "by_300.csv", ["人", "歩きやすくなる草_上の84マスの%", "幅の下", "幅の上", "歩きやすくならない草_上の84マスの%", "幅の下2", "幅の上2", "通らないマス_なる草", "通らないマス_ならない草", "草を踏んだ回数_なる草", "草を踏んだ回数_ならない草"], t)
    o["by_300"] = {r[0]: r[1:] for r in t}; o["cum"] = {f"{300 * k}人まで": {"grow": sp(shares(sum(pa[:k]))), "still": sp(shares(sum(pb[:k])))} for k in (1, 3, 10)}; print(json.dumps(o, ensure_ascii=False), flush=True)
    o["remake"] = {str(s): pair(30, s) for s in SEEDS}; o["remake_range"] = {k: [f(v[k][0] for v in o["remake"].values()) for f in (min, max)] for k in ("grow", "still", "gap_points", "half_grow", "half_still")}; print(o["remake_range"], flush=True)
    o["cases"] = {k: pair(20, FIELD_SEED, **v) for k, v in VAR.items()}; print(o["cases"], flush=True)
    write_json("a3619_main.json", o)
    write_csv(RES / "check.csv", ["確かめ", "中身", "歩きやすくなる草_上の84マスの%", "幅の下", "幅の上", "歩きやすくならない草_上の84マスの%", "幅の下2", "幅の上2", "差_ポイント", "半分になるマス_なる草", "半分になるマス_ならない草"],
              [[g, k, *x["grow"], *x["still"], x["gap_points"][0], x["half_grow"][0], x["half_still"][0]] for g, t_ in (("作り直し", "remake"), ("置き方", "cases")) for k, x in o[t_].items()])
    write_csv(DATA / "lawns.csv", ["芝生", "歩きやすくなる草_上の84マスの割合", "歩きやすくならない草_上の84マスの割合", "半分になるマス_なる草", "半分になるマス_ならない草"], [[i + 1, round_half_up(shares(a)[i], 6), round_half_up(shares(b)[i], 6), int(half_cells(a)[i]), int(half_cells(b)[i])] for i in range(RUNS)])
    curve = lambda p: (np.cumsum(-np.sort(-G(p), 1), 1) / G(p).sum(1)[:, None]).mean(0) * 100
    ca, cb = curve(a), curve(b); write_csv(DATA / "curve.csv", ["上から何マス", "歩きやすくなる草_%", "歩きやすくならない草_%"], [[i + 1, R4(ca[i]), R4(cb[i])] for i in range(841)])
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(842); ax.plot(x, np.r_[0, ca], color=BLUE, lw=2.2, label="踏まれると歩きやすくなる草"); ax.plot(x, np.r_[0, cb], color=GREEN, lw=2.2, label="踏まれても歩きやすくならない草"); ax.axvline(84, color=INK, lw=1, ls=":")
    for c, col, dy in ((ca, BLUE, -7), (cb, GREEN, -5)):
        ax.plot(84, c[83], "o", color=col); ax.text(94, c[83] + dy, f"{c[83]:.1f}%", color=col, fontsize=11)
    ax.text(88, 3, "1割（84マス）", fontsize=9); ax.set_xlim(0, 841); ax.set_ylim(0, 103); ax.set_xlabel("よく踏まれた順のマスの数（全部で841）"); ax.set_ylabel("踏まれた回数の合計に占める割合（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("上の1割の受け持ちは、草が変わらなくても4割ある")
    save(fig, "a3619_curve.png", f"芝生60通りの平均。{SOURCE}")
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(1, 11) * 300; ax.plot(x, [r[1] for r in t], "o-", color=BLUE, lw=2, label="踏まれると歩きやすくなる草"); ax.plot(x, [r[4] for r in t], "o-", color=GREEN, lw=2, label="踏まれても歩きやすくならない草")
    ax.set_ylim(0, 103); ax.set_xticks(x, [f"{v:,}" for v in x], fontsize=9); ax.set_xlabel("歩いた人（300人ごと。目もりは区切りの終わり）"); ax.set_ylabel("その300人の、上の84マスの割合（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("歩きやすくなる草では、始めの数百人で集まり方が強まる"); save(fig, "a3619_by_300.png", f"芝生60通りの平均。84マスは300人ごとに選び直す。{SOURCE}")
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); names = ["主な置き方"] + list(VAR); lab = ["主な置き方", "別の6か所の\n出入り口", "感じ方のぶれを\n5%に", "歩きにくさを\n1.6に", "16方向に\n進める"]; y = np.arange(5)
    va = [o["grow"]["top_tenth"][0]] + [o["cases"][k]["grow"][0] for k in VAR]; vb = [o["still"]["top_tenth"][0]] + [o["cases"][k]["still"][0] for k in VAR]
    for d, v, c, l in ((-.2, va, BLUE, "踏まれると歩きやすくなる草"), (.2, vb, GREEN, "踏まれても歩きやすくならない草")):
        ax.bar(y + d, v, .38, color=c, label=l)
        for i, q in enumerate(v):
            ax.text(i + d, q + 1.5, f"{q:.1f}", ha="center", fontsize=9)
    ax.set_xticks(y, lab); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("上の84マスの割合（%）"); ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9.5); ax.set_title("どの置き方でも、歩きやすくなる草のほうが集まる"); save(fig, "a3619_cases.png", f"主な置き方は芝生60通り、ほかは20通り。{SOURCE}", y=-.04)


if __name__ == "__main__":
    main()
