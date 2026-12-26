"""3780 南の塀の高さを0.9m・1.8m・3.6mと倍にすると、冬に4時間に届かない場所は庭の何%か（植木の日当たり）

塀だけの庭（乱数なし）を1分刻み・12.5cmおきに数える。家のある共通の場（種3777）は5分刻み・50cmおき。
"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空の庭（記事3780）"
HS = (0.9, 1.8, 3.6)
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
EPS = 1e-9


def wcsv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def wall_yard(h, day=WINTER, step=1.0, grid=0.125, side=0.0, **m):
    """塀だけの庭の時間 [y, x]。side は塀を東西へ延ばす長さ（m）"""
    return sun_hours(np.array([[[-side, WIDE + side, 0, 0, h]]], float), day, step=step, grid=grid, **m)[0, 0]


def short(h, line=4.0):
    return float(100 * (h < line - EPS).mean())


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    base = {h: wall_yard(h) for h in HS}
    p = [short(base[h]) for h in HS]
    out["main"] = dict(height_m=HS, below4h_pct=p, times=[p[1] / p[0], p[2] / p[1]], mean_h=[float(base[h].mean()) for h in HS], no_wall_h=float(wall_yard(0.0).mean()))
    print(out["main"])

    tab = [("主（1分・12.5cmおき、線4時間）", "主", p)]
    add = lambda n, k, line=4.0, **m: tab.append((n, k, [short(wall_yard(h, **m), line) for h in HS]))
    for s in (5.0, 2.0, .5, .25): add(f"{s:g}分刻み", "刻みを変える", step=s)
    for g in (.5, .25, .0625): add(f"場所を{100 * g:g}cmおき", "刻みを変える", grid=g)
    for L in (3.0, 5.0, 6.0): add(f"線{L:g}時間", "線を変える", line=L)
    for n, d in (("3月15日", MAR), ("10月15日", OCT)): add(n, "日を変える", day=d)
    for a in (30.0, 40.0): add(f"北緯{a:g}度", "決まりを変える", lat=a)
    for n, q in (("地面で調べる", 0.0), ("高さ60cmで調べる", .6)): add(n, "決まりを変える", pot=q)
    add("太陽が10度より上だけ", "決まりを変える", low=10.0)
    add("塀を東西へ30mずつ延ばす", "決まりを変える", side=30.0)

    # 塀が東西に長いとき、4時間に届かない所は塀から何mまでか（式：正午の前後2時間で、いちばん長い影）
    c = np.array([10.0, 12.0, 14.0]); s = sun_at(WINTER, c); reach = -s[1] / s[2]
    out["long_wall_formula"] = dict(shadow_per_1m_10_12_14=reach.tolist(), distance_m=[float((h - POT) * reach[0]) for h in HS], pct=[float(min(100, 100 * (h - POT) * reach[0] / DEEP)) for h in HS])
    longp = tab[-1][2]
    out["from_wall_ends_pt"] = [b - a for a, b in zip(p, longp)]
    out["mean_h_long_wall"] = [float(wall_yard(h, side=30.0).mean()) for h in HS]

    # 真ん中の2mと、東西の端から1mまでの列
    mid, edge = slice(24, 40), np.r_[0:8, 56:64]
    out["middle_and_edge_columns_pct"] = {"真ん中の2m": [short(base[h][:, mid]) for h in HS], "東西の端から1mまで": [short(base[h][:, edge]) for h in HS]}

    # 家のある共通の場
    def yards(seed):
        return np.array([100 * (sun_hours(field_yards(seed, wall=h), WINTER)[:, 0] < 4 - EPS).mean((1, 2)) for h in HS])
    H = yards(FIELD_SEED); R = np.array([yards(s).mean(1) for s in REMAKE])
    H0 = 100 * (sun_hours(field_yards(FIELD_SEED, wall=0.0), WINTER)[:, 0] < 4 - EPS).mean((1, 2))
    out["with_houses"] = dict(pct=[mean_band(v) for v in H], remake_min=R.min(0).tolist(), remake_max=R.max(0).tolist(), no_wall_pct=mean_band(H0), times=[ratio_band(H[1], H[0]), ratio_band(H[2], H[1])])
    tab.append(("家のある300の庭（5分・50cmおき）", "家を建てる", [float(v.mean()) for v in H]))
    out["settings"] = [dict(setting=n, kind=k, h09=v[0], h18=v[1], h36=v[2], times1=v[1] / v[0], times2=v[2] / v[1]) for n, k, v in tab]
    wcsv(RES / "settings.csv", ["置き方", "種類", "塀0.9m（%）", "塀1.8m（%）", "塀3.6m（%）", "0.9→1.8mの倍", "1.8→3.6mの倍"], [[n, k] + [f"{x:.6f}" for x in (*v, v[1] / v[0], v[2] / v[1])] for n, k, v in tab])

    # 高さを細かく変えた表
    fine = []
    for h in np.arange(.3, 4.81, .3):
        a = wall_yard(h); b = wall_yard(h, side=30.0); fine.append((round(float(h), 1), short(a), short(b), float(a.mean())))
    out["by_height"] = [dict(zip(("height_m", "below4h_pct", "long_wall_pct", "mean_h"), v)) for v in fine]
    wcsv(RES / "by_height.csv", ["塀の高さ（m）", "4時間に届かない（%）", "塀を東西へ30mずつ延ばす（%）", "庭の平均（時間）"], [[f"{v[0]:.1f}"] + [f"{x:.6f}" for x in v[1:]] for v in fine])
    json.dump(out, open(RES / "a3780_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for t in tab: print(t[0], np.round(t[2], 2))
    print({k: v for k, v in out.items() if k not in ("field_check", "settings", "by_height")}); print(fine)

    # 図1：庭の地図
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("sun", ["white", GOLD])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True); xs, ys = places(.125)
    for ax, h, q in zip(axes, HS, p):
        im = ax.imshow(base[h], origin="lower", extent=[0, WIDE, 0, DEEP], cmap=cm, vmin=0, vmax=10)
        ax.contour(xs, ys, base[h], [4 - 1e-6], colors=[INK], linewidths=1.4, linestyles="--"); ax.plot([0, WIDE], [0, 0], color=BROWN, lw=7, clip_on=False, solid_capstyle="butt")
        ax.set_title(f"塀{h}m：{round_half_up(q, 1):.1f}%が届かない", fontsize=12); ax.set_xlabel("東西（m）")
        ax.annotate("", (7.6, 5.75), (7.6, 4.9), arrowprops=dict(arrowstyle="->", color=INK)); ax.text(6.8, 5.15, "北", fontsize=10)
        for sp in ("top", "right"): ax.spines[sp].set_visible(True)
    axes[0].set_ylabel("南北（m）"); fig.colorbar(im, ax=axes, shrink=.85, pad=.015, label="日の当たる時間（時間）")
    fig.suptitle("冬のいちばん短い日。破線より塀の側が4時間に届かない（南の端の太い線が塀）", y=.97, x=.45)
    save(fig, "a3780_maps.png", SRC)

    # 図2：高さと割合
    fig, ax = plt.subplots(figsize=(8, 4.7)); f = np.array(fine)
    ax.plot(f[:, 0], f[:, 1], color=BLUE, lw=2, label="主な場（塀の長さ8m）"); ax.plot(f[:, 0], f[:, 2], color=BLUE, lw=1.6, ls="--", label="塀を東西へ30mずつ延ばした場")
    ax.plot(HS, p, "o", color=BLUE, ms=9)
    for h, q in zip(HS, p): ax.annotate(f"{round_half_up(q, 2):.2f}%", (h, q), (h - .08, q + 3), fontsize=11, ha="right")
    ax.plot([0, 4.3], [0, 4.3 * p[0] / .9], color=INK, ls=":", lw=1.2, label="0.9mの値から比例で延ばした線")
    ax.set_xlim(0, 5); ax.set_ylim(0, 105); ax.set_xlabel("塀の高さ（m）"); ax.set_ylabel("4時間に届かない場所（庭の%）"); ax.set_title("塀の高さと、冬に4時間に届かない場所"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    save(fig, "a3780_by_height.png", SRC)

    # 図3：線と家
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True); x = np.arange(3)
    look = {"線3時間": (":", "s"), "主（1分・12.5cmおき、線4時間）": ("-", "o"), "線5時間": ("--", "^"), "線6時間": ("-.", "D")}
    for n, k, v in tab:
        if n in look:
            axes[0].plot(x, v, color=BLUE, ls=look[n][0], marker=look[n][1], label="線4時間（主）" if n.startswith("主") else n)
    axes[0].set_title("塀だけの庭で、線を変える", fontsize=12); axes[0].legend(frameon=False, fontsize=9.5)
    axes[1].bar(x - .2, p, .38, color=BLUE, label="塀だけの庭"); axes[1].bar(x + .2, H.mean(1), .38, color=BLUE, alpha=.55, hatch="///", edgecolor="white", label="家もある300の庭")
    b = np.array([mean_band(v) for v in H]); axes[1].errorbar(x + .2, b[:, 0], [b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], fmt="none", color=INK, capsize=3, lw=1)
    axes[1].plot(np.tile(x + .33, 5), R.ravel(), ".", color=GRAY, ms=6, label="作り直し5通り")
    for i in range(3):
        axes[1].text(i - .2, p[i] + 1.5, f"{round_half_up(p[i], 1):.1f}", ha="center", fontsize=9.5); axes[1].text(i + .17, b[i, 2] + 1.5, f"{round_half_up(b[i, 0], 1):.1f}", ha="center", fontsize=9.5)
    axes[1].set_title("家もある庭と比べる（線4時間）", fontsize=12); axes[1].legend(frameon=False, fontsize=9.5, loc="upper left")
    for ax in axes: ax.set_xticks(x); ax.set_xticklabels([f"塀{h}m" for h in HS]); ax.set_ylim(0, 105)
    axes[0].set_ylabel("線に届かない場所（庭の%）"); fig.tight_layout(); save(fig, "a3780_lines_and_houses.png", SRC + "。家のある庭は乱数の種3777、作り直しは377701〜377705")
    wcsv(DATA / "hours_by_place.csv", ["東西（m）", "南北（m）"] + [f"塀{h}m（時間）" for h in HS], [[f"{a:.4f}", f"{b:.4f}"] + [f"{base[h][j, i]:.6f}" for h in HS] for j, b in enumerate(ys) for i, a in enumerate(xs)])


if __name__ == "__main__":
    main()
