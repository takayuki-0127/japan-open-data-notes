"""3640 土地の3割が株の育たない所で、1mごとに散らばるのと10m角にかたまるのとで、端はどちらが何m遠いか（種の飛び方）

共通の場（場の種3633）で、1m角・10m角などの区切りごとに、3割の割合ででたらめに育たない所にする。
真ん中の11m角はどの置き方でも育つ。育たない所の乱数は [3640, 回の番号]（作り直しは [3640, 場の種, 回の番号]）。
"""
import csv
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from common import (grow, distance, edge_mean, field_check, rounded, mean_band, ratio_band, share_band, q_inv, reach, pack, far_speed, beyond, round_half_up,
                    FIELD_EXPECTED, FIELD_SEED, START, HALF, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

REDO = (363301, 363302, 363303, 363304, 363305)
KINDS = {"もとのまま": {}, "ばらつく": {"kernel": "wide"}, "まれに遠くへ飛ぶ": {"kernel": "far"}, "種2粒": {"seeds": 2.0}, "種4粒": {"seeds": 4.0},
         "種の数がみな同じ": {"equal": True}, "親が枯れずに残る": {"stay": True}, "始めが25株": {"start": [(i, j) for i in range(-2, 3) for j in range(-2, 3)]}}


def write_csv(path, head, rows):
    """小数は6桁。名前にコンマが入れば囲む。書いたあと読み直して、列の数を確かめる"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}, path


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def ru(v, nd=1):
    """図に書く数字：四捨五入して、3けたごとにコンマ"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def dots(ax, x, y, color, size=1.0, **kw):
    ax.scatter(x, y, s=size, marker="s", lw=0, color=color, **kw); ax.set_aspect("equal")


SRC = "出典：作成者が置いた架空のデータ（記事3640）。場の乱数の種 3633"
RUNS, SIZES, SMALL_M, PAIRS = 400, (1, 3, 5, 10, 20), 30, ((10, 1), (20, 1), (20, 10))


def bad_land(share, size, tag, middle=11):
    """育つマスなら True。size m 角の区切りごとに share の割合で育たない。middle はいつも育つ真ん中の広さ：11m角・20m角・0なら始めの5株のマスだけ"""
    salt = np.random.default_rng(tag).integers(1 << 62, dtype=np.int64); off = size // 2
    def f(x, y):
        bx, by = (x + off) // size, (y + off) // size; a, b = (bx + HALF).astype(np.uint64), (by + HALF).astype(np.uint64)
        z = (a << np.uint64(32)) ^ b ^ np.uint64(salt)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); z ^= z >> np.uint64(31)
        ok = (z >> np.uint64(11)).astype(float) / (1 << 53) >= share
        return ok | (abs(x) + abs(y) <= 1 if middle == 0 else (abs(x) <= 5) & (abs(y) <= 5) if middle == 11 else (-10 <= x) & (x < 10) & (-10 <= y) & (y < 10) | (abs(x) <= 5) & (abs(y) <= 5))
    return f


def many(share, size, count=RUNS, seed=FIELD_SEED, middle=11, half=False, **kw):
    """20年目の端［回］・株の数［回］。half なら、マスの1辺を0.5mにする（育たない所の区切りと飛ぶ距離は同じmのまま）"""
    E, N = [], []
    if half:
        kw = kw | {"start": [(2 * a, 2 * b) for a, b in START], "dist": lambda u, r: 2 * distance("near", u)}
    for i in range(count):
        tag = [3640, i] if seed == FIELD_SEED else [3640, seed, i]
        f = bad_land(share, size, tag, middle) if share else None; g = (lambda x, y, f=f: f((x + 1) // 2, (y + 1) // 2)) if half else f
        n, e, _, _ = grow(i, seed=seed, land=g, **kw); E.append(e[-1] / (2 if half else 1)); N.append(n[-1])
    return np.array(E), np.array(N)


def level(a):
    e, n = a[:2]; return {"edge": edge_mean(e), "plants": mean_band(n), "gone_runs": int((n == 0).sum()), "p10": float(q_inv(e, .1)), "median": float(q_inv(e, .5)), "p90": float(q_inv(e, .9)), "runs_edge_under_30m": int((e < SMALL_M).sum())}


def diff(a, b):
    ok = (a[0] > 0) & (b[0] > 0); return mean_band((a[0] - b[0])[ok])


def bad_share_45m(size, count=RUNS):
    """真ん中から縦横45m までの、育たないマスの割合（%）を回ごとに数える"""
    g = np.arange(-45, 46); x, y = (v.ravel() for v in np.meshgrid(g, g)); return np.array([100 * (~bad_land(.3, size, [3640, i])(x, y)).mean() for i in range(count)])


def main():
    out = {"field_check": check(), "formula_beyond_5m_pct": {k: 100 * float(beyond(k, 5)) for k in ("near", "wide", "far")}}; none = many(0, 1); D = {(.3, s): many(.3, s) for s in SIZES}; print("main", flush=True)
    a, b, c = D[.3, 10], D[.3, 1], D[.3, 20]
    out["main"] = {"no_bad_land": level(none)} | {f"{s}m": level(D[.3, s]) for s in SIZES}
    out["main"] |= {"diff_10m_minus_1m": diff(a, b), "diff_20m_minus_1m": diff(c, b), "diff_20m_minus_10m": diff(c, a), "runs_10m_not_farther_than_1m": int((a[0] <= b[0]).sum()), "runs_20m_not_farther_than_1m": int((c[0] <= b[0]).sum()),
                    "plants_ratio_10m_over_1m": ratio_band(a[1], b[1]), "formula_1m_edge_m": 20 * far_speed("near", 3 * .7), "formula_no_bad_edge_m": 20 * far_speed("near", 3.0)}
    q = {s: bad_share_45m(s) for s in (1, 10, 20)}; out["bad_share_within_45m_pct"] = {f"{s}m": {"mean": float(v.mean()), "p10": float(q_inv(v, .1)), "p90": float(q_inv(v, .9))} for s, v in q.items()}
    # 20m角で縮む理由を数える：真ん中の区切り（20m角）が育たない所に当たったか、まわりの8つのうち何個が育たないか
    mid, ring = [], []
    for i in range(RUNS):
        f = bad_land(.3, 20, [3640, i]); g = np.array([-20, 0, 20]); bx, by = (v.ravel() for v in np.meshgrid(g, g)); far = ~f(bx + 8, by + 8); mid.append(far[4]); ring.append(int(far.sum() - far[4]))
    mid, ring = np.array(mid), np.array(ring); sub = lambda ok, v: {"runs": int(ok.sum()), "edge": edge_mean(v[0][ok]), "plants": mean_band(v[1][ok]), "runs_edge_under_30m": int((v[0][ok] < SMALL_M).sum()), "runs_still_inside_middle_11m": int((v[0][ok] < 7.08).sum()), "p10": float(q_inv(v[0][ok], .1)), "median": float(q_inv(v[0][ok], .5))}
    r = {"middle_block_bad": sub(mid, c), "middle_block_good": sub(~mid, c)}; r["same_good_runs_10m"] = sub(~mid, a); r["same_good_runs_1m"] = sub(~mid, b)
    r["good_diff_20m_minus_10m"] = mean_band((c[0] - a[0])[~mid]); r["good_diff_20m_minus_1m"] = mean_band((c[0] - b[0])[~mid])
    r["good_by_bad_neighbours"] = {n: sub((~mid) & ok, c) for n, ok in (("0-1", ring <= 1), ("2-3", (ring >= 2) & (ring <= 3)), ("4-8", ring >= 4))}
    out["why_20m"] = r; print("why", flush=True)
    # いつも育つ真ん中の広さを、1mごと・10m角・20m角でそろえて変える
    def trio(t):
        return {f"{s}m": level(t[s]) for s in t} | {f"diff_{p}m_minus_{q}m": diff(t[p], t[q]) for p, q in PAIRS} | {f"diff_{p}m_minus_{q}m_gone_as_0": mean_band(t[p][0] - t[q][0]) for p, q in PAIRS} | {"runs_10m_not_farther_than_1m": int((t[10][0] <= t[1][0]).sum())}
    mids = {m: {s: many(.3, s, middle=m) for s in (1, 10, 20)} for m in (20, 0)}; mids[11] = {s: D[.3, s] for s in (1, 10, 20)}
    out["middle"] = {str(m): trio(mids[m]) for m in (11, 20, 0)}
    out["middle_20m_redo_100runs"] = {s: {f"diff_{p}m_minus_{q}m": diff(t[p], t[q]) for t in [{k: many(.3, k, 100, s, middle=20) for k in (1, 10, 20)}] for p, q in PAIRS} for s in REDO}
    out["middle_20m_redo_range"] = {k: [g(v[k][0] for v in out["middle_20m_redo_100runs"].values()) for g in (min, max)] for k in (f"diff_{p}m_minus_{q}m" for p, q in PAIRS)}; print("middle", flush=True)
    # マスの1辺を0.5mにする（100回）
    out["half_cell_100runs"] = {str(m): {"cell_1m": trio({s: tuple(v[:100] for v in mids[m][s]) for s in (1, 10, 20)}), "cell_05m": trio({s: many(.3, s, 100, middle=m, half=True) for s in (1, 10, 20)})} for m in (11, 20)}; print("half", flush=True)
    # 割合を変える
    ds = {}
    for sh in (.1, .5):
        t = {s: many(sh, s) for s in (1, 10, 20)}; o5 = {s: many(sh, s, middle=20) for s in (1, 10, 20)}; ds[f"{100 * sh:.0f}"] = {f"{s}m": level(t[s]) for s in t} | {"diff_10m_minus_1m": diff(t[10], t[1]), "middle_20m": trio(o5), "runs_10m_not_farther_than_1m": int((t[10][0] <= t[1][0]).sum()), "formula_1m_edge_m": 20 * far_speed("near", 3 * (1 - sh))}
    out["by_share"] = ds; print("share", flush=True)
    out["redo_100runs"], out["kinds_100runs"] = {}, {}; pick = lambda x, y, z: {"1m": edge_mean(x[0]), "10m": edge_mean(y[0]), "20m": edge_mean(z[0]), "diff_10m_minus_1m": diff(y, x), "diff_20m_minus_1m": diff(z, x)}
    for s in REDO:
        out["redo_100runs"][s] = pick(*(many(.3, k, 100, s) for k in (1, 10, 20)))
    print("redo", flush=True)
    for k, kw in KINDS.items():
        out["kinds_100runs"][k] = pick(*((many(.3, s, 100, **kw) if kw else tuple(v[:100] for v in D[.3, s])) for s in (1, 10, 20)))
    f = lambda key: [g(v[key][0] for v in out["redo_100runs"].values()) for g in (min, max)]; out["redo_range"] = {k: f(k) for k in ("1m", "10m", "20m", "diff_10m_minus_1m", "diff_20m_minus_1m")}
    same = (a[0] > b[0]) & (b[0] > c[0]); pickrun = int(np.argmax(same)); out["figure2"] = {"run": pickrun + 1, "runs_in_the_order_of_the_means": int(same.sum()), "edge_1m_10m_20m": [float(v[0][pickrun]) for v in (b, a, c)]}
    finish(out, "a3640_main.json")

    row = lambda q: [*q["edge"], q["p10"], q["median"], q["p90"], q["runs_edge_under_30m"], q["plants"][0]]
    write_csv(RES / "by_size.csv", ["bad_share_pct", "block", "edge_m", "edge_lo", "edge_hi", "edge_p10", "edge_median", "edge_p90", "runs_edge_under_30m", "plants"],
              [[0, "なし", *row(out["main"]["no_bad_land"])]] + [[30, f"{s}m角", *row(out["main"][f"{s}m"])] for s in SIZES] + [[k, f"{s}m角", *row(d[f"{s}m"])] for k, d in ds.items() for s in (1, 10, 20)])
    write_csv(RES / "why_20m.csv", ["runs_group", "runs", "edge_m", "edge_lo", "edge_hi", "runs_edge_under_30m", "plants"],
              [[n, r[k]["runs"], *r[k]["edge"], r[k]["runs_edge_under_30m"], r[k]["plants"][0]] for n, k in (("20m角・真ん中の区切りが育たない回", "middle_block_bad"), ("20m角・真ん中の区切りが育つ回", "middle_block_good"), ("同じ回の10m角", "same_good_runs_10m"), ("同じ回の1mごと", "same_good_runs_1m"))])
    write_csv(RES / "middle.csv", ["always_open_middle", "block", "edge_m", "edge_lo", "edge_hi", "gone_runs", "runs_edge_under_30m", "plants"],
              [[{11: "11m角", 20: "20m角", 0: "始めの5株のマスだけ"}[m], f"{s}m角", *q["edge"], q["gone_runs"], q["runs_edge_under_30m"], q["plants"][0]] for m in (11, 20, 0) for s in (1, 10, 20) for q in [out["middle"][str(m)][f"{s}m"]]])
    write_csv(RES / "checks.csv", ["setting", "edge_1m", "edge_10m", "edge_20m", "diff_10m_minus_1m", "diff_20m_minus_1m"], [[f"作り直し{k}" if isinstance(k, int) else k, *(d[n][0] for n in d)] for g in ("redo_100runs", "kinds_100runs") for k, d in out[g].items()])
    write_csv(DATA / "runs.csv", ["run", "edge_1m", "edge_10m", "edge_20m", "middle_20m_block_bad", "bad_neighbours_of_8"], [[i + 1, float(b[0][i]), float(a[0][i]), float(c[0][i]), int(mid[i]), int(ring[i])] for i in range(RUNS)])

    # ---- 図1：区切りの大きさと端 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); lab = ["育たない所\nなし", "1mごと", "3m角", "5m角", "10m角", "20m角"]; V = [out["main"]["no_bad_land"]] + [out["main"][f"{s}m"] for s in SIZES]; w10 = dict(facecolor="white", edgecolor=ORANGE, hatch="///", lw=1.4)
    sty = [dict(color=BLUE), dict(color=ORANGE), dict(facecolor="white", edgecolor=ORANGE, lw=1.4), dict(facecolor="white", edgecolor=ORANGE, lw=1.4), w10, dict(color=BROWN)]
    for i, (v, s) in enumerate(zip(V, sty)):
        m, lo, hi = v["edge"]; ax.bar(i, m, width=0.62, **s); ax.plot([i, i], [lo, hi], color=INK, lw=1.3); ax.text(i, hi + 0.9, f"{ru(m)}m", ha="center", fontsize=10)
    M = [out["middle"]["20"][f"{s}m"]["edge"][0] for s in (1, 10, 20)]; y = out["main"]["formula_1m_edge_m"]; ax.plot([0.6, 1.4], [y, y], color=INK, ls=":", lw=1.8, label=f"1mごとの計算の値 {ru(y)}m"); [ax.text(i + .43, v + 1.3, ru(v), ha="center", fontsize=8.5) for i, v in zip((1, 4, 5), M)]
    ax.plot([1.43, 4.43, 5.43], M, "D", ls="", mfc="white", mec=INK, ms=6, label="真ん中の20m角をいつも育つ所にそろえた場"); ax.set_xticks(range(6)); ax.set_xticklabels(lab); ax.set_ylim(0, 57); ax.set_ylabel("20年後の端の平均（m）")
    ax.set_title("育たない所が3割の草地：20m角で縮むかは、真ん中の決め方で変わる"); ax.legend(fontsize=9, frameon=False, loc="upper right"); save(fig, "a3640_by_block_size.png", SRC + "。400回の平均。細い線は幅。棒は真ん中の11m角だけがいつも育つ場")

    # ---- 図2：平均と同じ向き（10m角＞1mごと＞20m角）になる、いちばん小さい番号の回の場所 ----
    fig, ax = plt.subplots(1, 3, figsize=(11.4, 4.3), sharex=True, sharey=True); XY = {s: grow(pickrun, land=bad_land(.3, s, [3640, pickrun]))[2:] for s in (1, 10, 20)}; lim = max(np.abs(np.concatenate(XY[s])).max() for s in XY) + 4; g = np.arange(-lim, lim + 1); X, Yg = np.meshgrid(g, g)
    for q, s, t in zip(ax, (1, 10, 20), ("1mごとに散らばる", "10m角にかたまる", "20m角にかたまる")):
        z = ~bad_land(.3, s, [3640, pickrun])(X.ravel(), Yg.ravel()).reshape(X.shape); q.imshow(np.where(z, 1.0, np.nan), extent=(-lim - .5, lim + .5, -lim - .5, lim + .5), origin="lower", cmap=matplotlib_gray(), vmin=0, vmax=1, interpolation="nearest")
        x, y = XY[s]; dots(q, x, y, BROWN if s == 20 else ORANGE, 1.6); q.set_title(f"{t}：端{ru(D[.3, s][0][pickrun])}m", fontsize=11.5); q.set_xlabel("横の位置（m）"); q.set_xlim(-lim, lim); q.set_ylim(-lim, lim)
    h = [plt.Rectangle((0, 0), 1, 1, color=GRAY, alpha=0.6), plt.Line2D([], [], marker="s", ls="", color=ORANGE), plt.Line2D([], [], marker="s", ls="", color=BROWN)]; ax[0].set_ylabel("縦の位置（m）")
    fig.legend(h, ["育たない所", "株", "株（20m角）"], loc="lower center", ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, -0.1)); fig.suptitle(f"20年後の株の場所（くり返しの{pickrun + 1}回目）", y=0.99, fontsize=12.5); fig.tight_layout(); save(fig, "a3640_map_one_run.png", SRC, y=-0.11)

    # ---- 図3：20m角の内わけ ----
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.3), sharex=True, sharey=True); bins = np.arange(0, 66, 3)
    for q, v, t, c0 in ((ax[0], a, "10m角", ORANGE), (ax[1], c, "20m角", BROWN)):
        if v is a:
            q.hist(v[0], bins, color="white", edgecolor=c0, hatch="///", label="400回")
        else:
            q.hist([v[0][mid], v[0][~mid]], bins, stacked=True, color=[c0, LIGHT], edgecolor="white", label=[f"真ん中の20m角が育たない{int(mid.sum())}回", f"真ん中の20m角が育つ{int((~mid).sum())}回"])
        q.axvline(b[0].mean(), color=INK, ls="--", lw=1.2, label=f"1mごとの平均 {ru(b[0].mean())}m"); q.set_title(t); q.set_xlabel("20年後の端（m）"); q.legend(fontsize=9, frameon=False, loc="upper left")
    ax[0].set_ylabel("回の数"); ax[0].set_ylim(0, 175); fig.tight_layout(); save(fig, "a3640_runs_20m.png", SRC)
    print("all_equal", out["field_check"]["all_equal"])


def matplotlib_gray():
    from matplotlib.colors import ListedColormap
    return ListedColormap([(0.64, 0.635, 0.612, 0.6)])


if __name__ == "__main__":
    main()
