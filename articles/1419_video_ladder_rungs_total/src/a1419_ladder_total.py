"""1419 見る側の回線に合わせて大きさの違う版を何段か用意すると、段の数を増やしたとき、保存する合計の量はどれだけ増えるのか？（架空のデータ）

作成者が置いた架空の動画（128×128画素・1秒30コマで20コマ、明るさだけ）3種類：
  止まった説明の画面（粒なし）・ふつうの場面（粒の標準偏差1）・動きと細かさの多い場面（粒の標準偏差1）
から、縦横の画素を1段ごとに0.8倍に縮めた版（128・102・82・66・52・42・34・27画素四方）を作り、
どの版も作成者が書いた簡単な圧縮の模型（a1419_video_model.py、同じ刻み4、全体を持つコマは1本に1つ）で縮める。
段の増やし方は2つ：
  ①下に足す：いちばん上の版はそのままで、より小さい版を下に足していく
  ②間に足す：いちばん上（128画素）と、いちばん下（27画素）は変えず、その間の段を細かくする
保存する合計の量を、いちばん上の版の大きさを1として数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import a1419_video_model as vm

SEED = 1419
SRC = "架空の動画と作成者が置いた簡単な圧縮の模型（作成者が式と乱数で作成、seed 1419）"
FPS, T, TOP = 30, 20, 128
KINDS = {"still": "止まった説明の画面", "normal": "ふつうの場面", "busy": "動きと細かさの多い場面"}
GRAIN = {"still": 0.0, "normal": 1.0, "busy": 1.0}
SHORT = {"still": "説明", "normal": "ふつう", "busy": "動き多"}
# 128画素で描くので、動きの速さは64画素の場面の半分に置く（128画素で1コマに動く画素の数が、ほかの記事の64画素の場面と同じになる）
OVER = {"still": {"speed": 0.3, "pan": 0.0}, "normal": {"speed": 0.75, "pan": 0.2}, "busy": {"speed": 1.5, "pan": 0.8}}
COLORS = {"still": BLUE, "normal": ORANGE, "busy": INK}
F, N_RUNG, STEP, N_VID = 0.8, 8, 4.0, 2
DENSE_K = [2, 3, 4, 5, 6, 8]
GRID_STEP = [2.0, 4.0, 8.0]
GRID_F = [0.7, 0.8, 0.9]
GRID_RUNG = 6


def r(x, d=2):
    return round(float(x), d)


def dims_down(f, k, top=TOP):
    return [int(round(top * f ** i)) for i in range(k)]


def dims_between(k, top=TOP, bottom=None):
    bottom = bottom or dims_down(F, N_RUNG)[-1]
    return [int(round(top * (bottom / top) ** (i / (k - 1)))) for i in range(k)]


_AM = {}


def area_matrix(m, n):
    """長さ n を m に縮める重み（画素の重なった長さで平均する）"""
    if (m, n) not in _AM:
        A = np.zeros((m, n))
        for i in range(m):
            a, b = i * n / m, (i + 1) * n / m
            for j in range(int(np.floor(a)), int(np.ceil(b))):
                A[i, j] = max(0.0, min(b, j + 1) - max(a, j))
        _AM[(m, n)] = A / A.sum(axis=1, keepdims=True)
    return _AM[(m, n)]


def downscale(frames, m):
    if m == frames.shape[1]:
        return frames
    A = area_matrix(m, frames.shape[1])
    out = A @ frames.astype(float) @ A.T
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


_CACHE = {}


def size_of(vid_id, frames, m, step):
    key = (vid_id, m, step)
    if key not in _CACHE:
        fr = downscale(frames, m)
        s, k, rec = vm.encode(fr, step, T, vm.motion_vectors(fr))
        _CACHE[key] = (int(s.sum()), vm.rms(fr, rec))
    return _CACHE[key][0]


def geo_total(rbar, k):
    return (1 - rbar ** k) / (1 - rbar)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    vids, ex = {}, {}
    for kind in KINDS:
        for v in range(N_VID):
            fr, _ = vm.make_video(rng, kind, T, TOP, grain=GRAIN[kind], over=OVER[kind])
            vids[(kind, v)] = fr
            if v == 0:
                ex[kind] = fr

    # ①下に足す
    dd = dims_down(F, N_RUNG)
    rows = []
    for (kind, v), fr in vids.items():
        for i, m in enumerate(dd):
            rows.append({"kind": kind, "video": v, "rung": i + 1, "pixels": m, "bytes": size_of((kind, v), fr, m, STEP)})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "rung_sizes_add_below.csv", index=False)
    top = df[df.rung == 1].set_index(["kind", "video"])["bytes"]
    df["vs_top"] = df.bytes.values / top.loc[list(zip(df.kind, df.video))].values
    below = []
    for kind in KINDS:
        d = df[df.kind == kind].groupby("rung").vs_top.mean()
        ratios = [d.loc[i + 1] / d.loc[i] for i in range(1, N_RUNG)]
        rbar = float(np.exp(np.mean(np.log(ratios))))
        cum = np.cumsum(d.values)
        for i in range(N_RUNG):
            below.append({"kind": kind, "kind_ja": KINDS[kind], "rung": i + 1, "pixels": dd[i],
                          "pixel_count_vs_top": r((dd[i] / TOP) ** 2, 4),
                          "size_vs_top": r(d.iloc[i], 4), "ratio_to_rung_above": r(ratios[i - 1], 4) if i > 0 else None,
                          "total_vs_top": r(cum[i], 4), "total_vs_top_by_mean_ratio_formula": r(geo_total(rbar, i + 1), 4),
                          "total_vs_top_by_pixel_count": r(sum((x / TOP) ** 2 for x in dd[:i + 1]), 4),
                          "rungs_times_top": i + 1})
    below = pd.DataFrame(below)
    below.to_csv(RES / "add_below.csv", index=False)
    lim = {}
    for kind in KINDS:
        d = below[below.kind == kind]
        rs = d.ratio_to_rung_above.dropna()
        rbar = float(np.exp(np.mean(np.log(rs))))
        t4, t8 = d[d.rung == 4].total_vs_top.iloc[0], d[d.rung == 8].total_vs_top.iloc[0]
        lim[kind] = {"mean_ratio": r(rbar, 4), "ratio_range": [r(rs.min(), 4), r(rs.max(), 4)],
                     "limit_formula": r(1 / (1 - rbar), 3), "total_4": r(t4, 3), "total_8": r(t8, 3),
                     "increase_4_to_8_pct": r((t8 / t4 - 1) * 100, 1),
                     "rung8_vs_top": r(d[d.rung == 8].size_vs_top.iloc[0], 4),
                     "max_abs_formula_gap": r((d.total_vs_top - d.total_vs_top_by_mean_ratio_formula).abs().max(), 4),
                     "pixel_count_total_8": r(d[d.rung == 8].total_vs_top_by_pixel_count.iloc[0], 3)}

    # ②間に足す（上と下を変えずに段を細かくする）
    dense = []
    for kind in KINDS:
        for k in DENSE_K:
            ds = dims_between(k)
            tots = []
            for v in range(N_VID):
                fr = vids[(kind, v)]
                tots.append(sum(size_of((kind, v), fr, m, STEP) for m in ds) / size_of((kind, v), fr, TOP, STEP))
            dense.append({"kind": kind, "kind_ja": KINDS[kind], "rungs": k, "pixels": " ".join(map(str, ds)),
                          "total_vs_top": r(np.mean(tots), 4)})
    dense = pd.DataFrame(dense)
    dense.to_csv(RES / "add_between.csv", index=False)
    dsum = {}
    for kind in KINDS:
        d = dense[dense.kind == kind].set_index("rungs").total_vs_top
        b = below[(below.kind == kind)]
        dsum[kind] = {"between_4": r(d.loc[4], 3), "between_8": r(d.loc[8], 3),
                      "between_increase_4_to_8_pct": r((d.loc[8] / d.loc[4] - 1) * 100, 1),
                      "per_added_rung_4_to_8": r((d.loc[8] - d.loc[4]) / 4, 3)}

    # 確かめ：27通り（種類×刻み×1段ごとの縮め方、各1本、6段）
    grid = []
    for kind in KINDS:
        for st in GRID_STEP:
            for f in GRID_F:
                fr, _ = vm.make_video(rng, kind, T, TOP, grain=GRAIN[kind], over=OVER[kind])
                vid = ("grid", kind, st, f)
                ds = dims_down(f, GRID_RUNG)
                sz = [size_of(vid, fr, m, st) for m in ds]
                rs = [sz[i + 1] / sz[i] for i in range(GRID_RUNG - 1)]
                rbar = float(np.exp(np.mean(np.log(rs))))
                bt = dims_between(GRID_RUNG, bottom=ds[-1])
                bt3 = dims_between(3, bottom=ds[-1])
                tot_b6 = sum(size_of(vid, fr, m, st) for m in bt) / sz[0]
                tot_b3 = sum(size_of(vid, fr, m, st) for m in bt3) / sz[0]
                grid.append({"kind": kind, "kind_ja": KINDS[kind], "step": st, "shrink_per_rung": f,
                             "pixels": " ".join(map(str, ds)), "mean_ratio": r(rbar, 4),
                             "pixel_ratio": r(f * f, 4),
                             "total_3_below": r(sum(sz[:3]) / sz[0], 4), "total_6_below": r(sum(sz) / sz[0], 4),
                             "limit_formula": r(1 / (1 - rbar), 4),
                             "total_3_between": r(tot_b3, 4), "total_6_between": r(tot_b6, 4)})
    grid = pd.DataFrame(grid)
    grid["below_increase_3_to_6_pct"] = ((grid.total_6_below / grid.total_3_below - 1) * 100).round(1)
    grid["between_increase_3_to_6_pct"] = ((grid.total_6_between / grid.total_3_between - 1) * 100).round(1)
    grid.to_csv(RES / "grid.csv", index=False)

    def rg(s):
        return [r(s.min(), 3), r(s.max(), 3)]

    gsum = {"mean_ratio": rg(grid.mean_ratio), "total_6_below": rg(grid.total_6_below),
            "total_6_between": rg(grid.total_6_between),
            "below_increase_3_to_6_pct": rg(grid.below_increase_3_to_6_pct),
            "between_increase_3_to_6_pct": rg(grid.between_increase_3_to_6_pct),
            "mean_ratio_over_pixel_ratio": rg(grid.mean_ratio / grid.pixel_ratio),
            "mean_ratio_above_pixel_ratio_count": int((grid.mean_ratio > grid.pixel_ratio).sum()),
            "between_more_than_below_count": int((grid.between_increase_3_to_6_pct > grid.below_increase_3_to_6_pct).sum()),
            "total_6_below_by_f": {str(f): rg(grid[grid.shrink_per_rung == f].total_6_below) for f in GRID_F},
            "total_6_below_by_kind": {KINDS[k]: rg(grid[grid.kind == k].total_6_below) for k in KINDS},
            "total_6_below_by_step": {str(s): rg(grid[grid.step == s].total_6_below) for s in GRID_STEP},
            "n": len(grid)}
    summary = {"settings": {"fps": FPS, "frames": T, "top_pixels": TOP, "shrink_per_rung": F, "rungs": N_RUNG,
                            "pixels_add_below": dd, "step": STEP, "videos_per_kind": N_VID, "grain_sd": GRAIN,
                            "search_range_px": vm.R},
               "add_below_summary": lim, "add_between_summary": dsum, "grid_summary": gsum}
    (RES / "a1419_main.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    # ---------- 図1：例の段 ----------
    fig, axes = plt.subplots(3, 5, figsize=(11, 7))
    show = [0, 2, 4, 6, 7]
    for i, kind in enumerate(KINDS):
        for j, k in enumerate(show):
            img = downscale(ex[kind][:1], dd[k])[0]
            a = axes[i, j]
            a.imshow(img, cmap="gray", vmin=0, vmax=255, extent=(0, dd[k], dd[k], 0))
            a.set_xlim(0, TOP); a.set_ylim(TOP, 0); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if i == 0:
                a.set_title(f"{k + 1}段目（{dd[k]}画素四方）", fontsize=9.5)
            if j == 0:
                a.set_ylabel(KINDS[kind], fontsize=10)
    fig.suptitle("例の動画の最初のコマを、1段ごとに縦横0.8倍に縮めた版（同じ縮尺で表示）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1419_rungs.png", SRC)

    # ---------- 図2：段の数と合計 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for kind in KINDS:
        d = below[below.kind == kind]
        axes[0].plot(d.rung, d.total_vs_top, "o-", color=COLORS[kind], label=KINDS[kind])
        axes[0].axhline(lim[kind]["limit_formula"], color=COLORS[kind], ls=":", lw=1)
        e = dense[dense.kind == kind]
        axes[1].plot(e.rungs, e.total_vs_top, "o-", color=COLORS[kind], label=KINDS[kind])
    for a in axes:
        a.plot(range(1, N_RUNG + 1), range(1, N_RUNG + 1), color=GRAY, lw=1, ls="--", label="段の数×いちばん上の版")
        a.set_ylim(0, N_RUNG + 0.5); a.set_xlim(0.5, N_RUNG + 0.5)
        a.set_xlabel("段の数"); a.set_ylabel("保存する合計（いちばん上の版を1として）")
        a.legend(fontsize=8.5, frameon=False, loc="upper left")
    axes[0].set_title("①下に足す（点線＝平均の比からの行き着く先）", fontsize=11)
    axes[1].set_title("②上と下を変えず、間に足す", fontsize=11)
    fig.tight_layout()
    save(fig, "a1419_total.png", SRC)

    # ---------- 図3：27通り ----------
    fig, ax = plt.subplots(figsize=(11, 4.6))
    xx = np.arange(len(grid)); w = 0.38
    ax.bar(xx - w / 2, grid.below_increase_3_to_6_pct, w, color=BLUE, label="①下に足す")
    ax.bar(xx + w / 2, grid.between_increase_3_to_6_pct, w, color=ORANGE, label="②間に足す")
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{SHORT[k]}・刻み{s:g}・{f:g}倍" for k, s, f in zip(grid.kind, grid.step, grid.shrink_per_rung)],
                       rotation=90, fontsize=7.5)
    ax.set_ylim(0, max(grid.between_increase_3_to_6_pct.max(), grid.below_increase_3_to_6_pct.max()) * 1.12)
    ax.set_ylabel("段を3から6にしたときの合計の増え（%）")
    ax.legend(fontsize=9, frameon=False)
    ax.set_title("確かめ27通り：段を3から6に増やしたときの、保存する合計の増え\n（説明・ふつう・動き多＝動画の種類、倍＝1段ごとの縦横の縮め方）", fontsize=10)
    fig.tight_layout()
    save(fig, "a1419_grid.png", SRC, y=-0.06)
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
