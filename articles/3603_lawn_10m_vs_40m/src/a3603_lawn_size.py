"""3603 10m角と40m角の芝生で、敷いた割合は何ポイント違うか（敷物の場所取り）

共通の場（場の種3597）の乱数と敷き方のまま、芝生の広さだけを変える。この場面の乱数は引かない。
"""
import csv, json, time
from matplotlib.patches import Patch, Rectangle
from common import *

REMAKE = [359701, 359702, 359703, 359704, 359705]    # 場を作り直す5通りの種
SRC = "出典：作成者が置いた架空の芝生（乱数の種 3597）"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def num(v, nd=1):
    return f"{round_half_up(v, nd):,.{nd}f}"


def pct(b):
    return [100 * v for v in b]


def span(bands):
    """作り直しの、いちばん小さい値といちばん大きい値"""
    v = [b[0] for b in bands]
    return [min(v), max(v)]


def bars(ax, x, v, width=.6, nd=1, unit="", up=None, size=10, **kw):
    """幅の線と数字を付けた棒。v は（平均・幅の下・幅の上）の列"""
    ax.bar(x, [i[0] for i in v], width, **kw)
    ax.errorbar(x, [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, t in zip(x, v):
        ax.text(i, t[2] + up, num(t[0], nd) + unit, ha="center", va="bottom", fontsize=size)


def draw_lawn(ax, mats, sizes, colors, width=WIDTH, depth=DEPTH, late=None):
    """芝生を上から見た図（1マス10cmをmに直す）。late 番目より後の敷物は白抜きにする"""
    ax.add_patch(Rectangle((0, 0), width / 10, depth / 10, facecolor="none", edgecolor=INK, lw=1.4, zorder=3))
    for i, (x, y, k) in enumerate(mats):
        a, b = sizes[k]; white = late is not None and i >= late
        ax.add_patch(Rectangle((x / 10, y / 10), a / 10, b / 10, facecolor="white" if white else colors[k], edgecolor=INK, lw=.5, zorder=2))
    ax.set_xlim(-.3, width / 10 + .3); ax.set_ylim(-.3, depth / 10 + .3); ax.set_aspect("equal"); ax.set_yticks(range(0, depth // 10 + 1, 5)); ax.set_xticks(range(0, width // 10 + 1, 5)); ax.set_xlabel("横（m）"); ax.set_ylabel("奥行き（m）")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)


SIDE = (100, 200, 300, 400)            # 芝生の1辺（1マス10cm）


def share(u, side, **kw):
    """回ごとの、敷いた割合（%）。すき間なく敷ける枚数に対する、入った枚数"""
    n = full_counts(u, width=side, depth=side, **kw); a = kw.get("sizes", ((MAT, MAT),))[0][0]
    return 100 * n / (side / a) ** 2, n


def ring(u, side):
    """ふちから2mまでの帯と、その内側の、敷物に覆われた広さの割合（%）"""
    e, c = [], []
    for r in u:
        g = np.zeros((side, side), bool)
        for x, y, _ in fill(r, width=side, depth=side).mats:
            g[y:y + MAT, x:x + MAT] = True
        inn = g[MAT:-MAT, MAT:-MAT]; c.append(100 * inn.mean()); e.append(100 * (g.sum() - inn.sum()) / (g.size - inn.size))
    return {"edge": mean_band(e), "inside": mean_band(c), "edge_area_pct": 100 * (1 - (1 - 2 * MAT / side) ** 2)}


def main():
    t0 = time.time(); out = {"field_check": check()}; u = draw_field(); s, n = {}, {}
    for L in SIDE:
        s[L], n[L] = share(u, L)
    out["by_side"] = {f"{L // 10}m": dict(tiles=(L // MAT) ** 2, mats=mean_band(n[L]), share_pct=mean_band(s[L]), sd_point=float(s[L].std(ddof=1)), sd_mats=float(n[L].std(ddof=1)), min_mats=int(n[L].min()), max_mats=int(n[L].max())) for L in SIDE}
    out["steps_point"] = {f"{a // 10}m_to_{b // 10}m": mean_band(s[b] - s[a]) for a, b in zip(SIDE, SIDE[1:])}
    d = s[400] - s[100]; out["main"] = {"diff_point": mean_band(d), "reverse_or_same_runs": int((d <= 0).sum()), "reverse_runs": int((d < 0).sum()), "same_runs": int((d == 0).sum())}
    f = full_counts(u); out["field_30x20_share_pct"] = mean_band(100 * f / TILES)
    w = {L: share(u[:300], L, wrap=True)[0] for L in SIDE}; out["no_edge_300"] = {f"{L // 10}m": mean_band(w[L]) for L in SIDE} | {"diff_40m_minus_10m": mean_band(w[400] - w[100])}
    out["main_first300"] = {"10m": mean_band(s[100][:300]), "40m": mean_band(s[400][:300]), "diff": mean_band(d[:300])}
    out["ring"] = {"10m": ring(u, 100), "40m": ring(u[:300], 400) | {"runs": 300}}
    g = dict(sizes=((40, 40),)); a, b = share(u[:200], 200, **g)[0], share(u[:200], 800, **g)[0]; out["grid_5cm_200"] = {"10m": mean_band(a), "40m": mean_band(b), "diff": mean_band(b - a)}
    a, b = 100 * full_counts(u, width=200, depth=50) / 25, 100 * full_counts(u[:300], width=800, depth=200) / 400; out["long_shape"] = {"20x5m": mean_band(a), "80x20m_300": mean_band(b), "diff_300": mean_band(b - a[:300])}
    out["remake"] = {}
    for e in REMAKE:
        v = draw_field(e); a, b = share(v, 100)[0], share(v, 400)[0]; out["remake"][str(e)] = {"10m": mean_band(a), "40m": mean_band(b), "diff": mean_band(b - a), "reverse_or_same_runs": int((b <= a).sum())}
    out["remake_span"] = {k: span([r[k] for r in out["remake"].values()]) for k in ("10m", "40m", "diff")}
    dump(RES / "a3603_main.json", out)
    write_csv(RES / "by_side.csv", [dict(side=k, tiles=r["tiles"], mats=r["mats"][0], share_pct=r["share_pct"][0], low=r["share_pct"][1], high=r["share_pct"][2], sd_point=r["sd_point"], no_edge_pct_300=out["no_edge_300"][k][0]) for k, r in out["by_side"].items()])
    row = lambda name, r: dict(name=name, share_10m=r["10m"][0], share_40m=r["40m"][0], diff=r["diff"][0], low=r["diff"][1], high=r["diff"][2])
    ne = out["no_edge_300"]; ls = out["long_shape"]
    write_csv(RES / "checks.csv", [row("主な置き方", {"10m": out["by_side"]["10m"]["share_pct"], "40m": out["by_side"]["40m"]["share_pct"], "diff": out["main"]["diff_point"]}), row("端のない芝生（300回）", ne | {"diff": ne["diff_40m_minus_10m"]}), row("5cm刻み（200回）", out["grid_5cm_200"]), row("4対1の細長い芝生（20m×5m と 80m×20m。広いほうと差は300回）", {"10m": ls["20x5m"], "40m": ls["80x20m_300"], "diff": ls["diff_300"]})] + [row(f"作り直し（種 {e}）", r) for e, r in out["remake"].items()])
    write_csv(DATA / "share_per_run.csv", [dict(run=i + 1) | {f"mats_{L // 10}m": int(n[L][i]) for L in SIDE} for i in range(RUNS)])

    # 図1：1回目の芝生（同じ縮尺）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 6), gridspec_kw={"width_ratios": [1, 4]})
    for ax, L in zip(axes, (100, 400)):
        m = fill(u[0], width=L, depth=L).mats; draw_lawn(ax, m, ((MAT, MAT),), (BLUE,), L, L); ax.set_title(f"{L // 10}m角：{len(m)}枚\n（{(L // MAT) ** 2}枚の{num(100 * len(m) / (L // MAT) ** 2)}%）", fontsize=11.5)
    axes[0].set_xticks([0, 5, 10]); axes[0].set_yticks([0, 5, 10]); axes[0].set_anchor("S")
    fig.legend(handles=[Patch(facecolor=BLUE, edgecolor=INK, label="敷いた敷物（2m角）")], frameon=False, loc="upper left", bbox_to_anchor=(.06, .8), fontsize=10)
    save(fig, "a3603_lawn.png", SRC + "。どちらも1回目の芝生。左右とも同じ縮尺")

    # 図2：広さと敷いた割合
    fig, ax = plt.subplots(figsize=(8, 4.8)); x = [10, 20, 30, 40]
    for v, c, lab, mk in ((list(out["no_edge_300"].values())[:4], GREEN, "端のない芝生（300回）", "s"), ([r["share_pct"] for r in out["by_side"].values()], BLUE, "四方にふちのある芝生（1,000回）", "o")):
        ax.errorbar(x, [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3); ax.plot(x, [i[0] for i in v], mk + "-", color=c, lw=2, label=lab)
        for a, i in zip(x, v):
            ax.text(a, i[2] + .3 if c == GREEN else i[0] - 1.05, num(i[0]) + "%", ha="center", color=c, fontsize=10)
    q = out["field_30x20_share_pct"][0]; ax.plot([600 ** .5], [q], "o", mfc=BLUE, mec=INK, mew=1.6, ms=9, zorder=4, ls="none", label="30m×20m（同じ広さの正方形の所に置いた参考）")
    ax.set_xticks(x); ax.set_xticklabels([f"{a}m角" for a in x]); ax.set_xlim(7, 43); ax.set_ylim(48, 62.5); ax.set_xlabel("芝生の広さ（1辺）"); ax.set_ylabel("敷いた割合（%。縦軸は48%から）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=1); ax.set_title("ふちのある芝生では、広いほど敷いた割合が高い", fontsize=12.5)
    save(fig, "a3603_by_side.png", SRC + "。細い線は幅")

    # 図3：1回ごとの差
    fig, ax = plt.subplots(figsize=(8, 4.4)); e = np.ceil(d / 2) * 2; top = np.unique(e); c = np.array([(e == t).sum() for t in top]); neg = top <= 0      # 2ポイントずつ。ちょうど0は「同じ」として左に入れる
    ax.bar(top[neg] - 1, c[neg], 1.8, color=BROWN, label=f"狭いほうが高いか同じ（{c[neg].sum()}回）"); ax.bar(top[~neg] - 1, c[~neg], 1.8, color=LIGHT, label=f"広いほうが高い（{c[~neg].sum()}回）"); assert c[neg].sum() == out["main"]["reverse_or_same_runs"] and c.sum() == RUNS
    ax.axvline(d.mean(), color=INK, lw=1.2, ls="--", label=f"平均 {num(d.mean())}ポイント"); ax.set_xlabel("40m角の敷いた割合 − 10m角の敷いた割合（ポイント）"); ax.set_ylabel("回の数"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("1回ずつ比べると、狭いほうが高い回もある", fontsize=12.5); ax.set_ylim(0, c.max() * 1.3)
    save(fig, "a3603_per_run.png", SRC + "。1,000回。同じ番号の回どうしの差")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
