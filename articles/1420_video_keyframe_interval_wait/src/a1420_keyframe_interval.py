"""1420 全体を持つコマを置く間隔を短くすると、大きさは何%増え、途中から見始めるときに待つ時間はどれだけ縮むのか？（架空のデータ）

作成者が置いた架空の動画（64×64画素・1秒30コマ・4秒＝120コマ、明るさだけ）3種類：
  止まった説明の画面（文字の行と小さな印だけが動く。粒なし）
  ふつうの場面（模様のある背景がゆっくり動き、2つのものが動く。粒の標準偏差1）
  動きと細かさの多い場面（細かい模様の背景が速く動き、4つのものが速く動く。粒の標準偏差1）
を、作成者が書いた簡単な圧縮の模型（a1420_video_model.py）で縮める。
全体を持つコマ：そのコマだけで元に戻せる。差だけを持つコマ：前のコマの似た所からのずれと、残った差だけを持つ。
全体を持つコマを置く間隔（コマ数）を変え、①大きさ、②途中のでたらめな所から見始めたとき次の全体を持つコマまで待つ時間、
③元との差（画素の差の二乗平均の平方根）を数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import a1420_video_model as vm

SEED = 1420
SRC = "架空の動画と作成者が置いた簡単な圧縮の模型（作成者が式と乱数で作成、seed 1420）"
FPS, T, N = 30, 120, 64
KINDS = {"still": "止まった説明の画面", "normal": "ふつうの場面", "busy": "動きと細かさの多い場面"}
GRAIN = {"still": 0.0, "normal": 1.0, "busy": 1.0}
COLORS = {"still": BLUE, "normal": ORANGE, "busy": INK}
GOPS = [4, 8, 15, 30, 60, 120]
BASE_GOP = 60
STEP = 4.0
N_VID = 3
GRID_STEP = [2.0, 4.0, 8.0]
GRID_CUT = [0, 2, 4]               # 4秒の中で場面が切りかわる回数（位置はでたらめ）：なし・2回・4回
GRID_GOP = [15, 30, 60]


def r(x, d=2):
    return round(float(x), d)


def wait_frames(gop, T=T, keys=None):
    """でたらめなコマから見始めたとき、次の全体を持つコマまでのコマ数（すべての始め方の平均と最大）"""
    if keys is None:
        keys = [t for t in range(T) if t % gop == 0]
    keys = sorted(keys) + [T]  # 最後のあとは次の動画の頭（120コマ目）に全体を持つコマがあると置く
    w = [min(k - t for k in keys if k >= t) for t in range(T)]
    return float(np.mean(w)), int(np.max(w))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows, frame_rows, ex = [], [], {}
    for kind in KINDS:
        for v in range(N_VID):
            fr, _ = vm.make_video(rng, kind, T, N, grain=GRAIN[kind])
            mv = vm.motion_vectors(fr)
            if v == 0:
                ex[kind] = fr
            for g in GOPS:
                s, k, rec = vm.encode(fr, STEP, g, mv)
                rows.append({"kind": kind, "video": v, "interval": g, "bytes": int(s.sum()),
                             "key_mean": float(s[k == 1].mean()), "diff_mean": float(s[k == 0].mean()) if (k == 0).any() else np.nan,
                             "n_key": int(k.sum()), "rms": vm.rms(fr, rec)})
                if v == 0:
                    for t in range(T):
                        frame_rows.append({"kind": kind, "interval": g, "frame": t, "is_key": int(k[t]), "bytes": int(s[t])})
    df = pd.DataFrame(rows)
    pd.DataFrame(frame_rows).to_csv(DATA / "frame_sizes_first_video.csv", index=False)
    df.round(4).to_csv(DATA / "videos_by_interval.csv", index=False)

    # 間隔ごと（3本の平均）。大きさは間隔60コマ（2秒）を1として
    base = df[df.interval == BASE_GOP].set_index(["kind", "video"])["bytes"]
    df["ratio"] = df.bytes.values / base.loc[list(zip(df.kind, df.video))].values
    by = []
    for kind in KINDS:
        d60 = df[(df.kind == kind) & (df.interval == BASE_GOP)]
        I, P = d60.key_mean.mean(), d60.diff_mean.mean()
        for g in GOPS:
            d = df[(df.kind == kind) & (df.interval == g)]
            wm, wx = wait_frames(g)
            # 間隔60で測った全体のコマ・差のコマの平均の大きさからの見込み（式）
            est = (T * P + (I - P) * len(range(0, T, g))) / (T * P + (I - P) * len(range(0, T, BASE_GOP)))
            by.append({"kind": kind, "kind_ja": KINDS[kind], "interval_frames": g, "interval_sec": r(g / FPS, 3),
                       "size_vs_interval60": r(d.ratio.mean(), 4), "size_increase_pct": r((d.ratio.mean() - 1) * 100, 1),
                       "size_increase_pct_formula": r((est - 1) * 100, 1),
                       "kbytes_per_sec": r(d.bytes.mean() / (T / FPS) / 1000, 2),
                       "wait_mean_sec": r(wm / FPS, 3), "wait_max_sec": r(wx / FPS, 3),
                       "rms": r(d.rms.mean(), 3)})
    by = pd.DataFrame(by)
    by.to_csv(RES / "by_kind_interval.csv", index=False)

    ratio_key = {}
    for kind in KINDS:
        d = df[(df.kind == kind) & (df.interval == BASE_GOP)]
        ratio_key[kind] = {"key_bytes_mean": r(d.key_mean.mean(), 1), "diff_bytes_mean": r(d.diff_mean.mean(), 1),
                           "key_over_diff": r(d.key_mean.mean() / d.diff_mean.mean(), 2)}

    # 確かめ：27通り（刻み×場面の切りかわり×種類、各1本）
    grid = []
    for kind in KINDS:
        for st in GRID_STEP:
            for cut in GRID_CUT:
                cuts = sorted(rng.choice(np.arange(5, T - 5), size=cut, replace=False).tolist()) if cut else None
                fr, _ = vm.make_video(rng, kind, T, N, grain=GRAIN[kind], cuts=cuts)
                mv = vm.motion_vectors(fr)
                res = {}
                for g in GRID_GOP:
                    s, k, rec = vm.encode(fr, st, g, mv)
                    res[g] = (int(s.sum()), vm.rms(fr, rec))
                grid.append({"kind": kind, "kind_ja": KINDS[kind], "step": st,
                             "cuts_in_4sec": cut, "cut_frames": " ".join(map(str, cuts)) if cuts else "",
                             "inc_60_to_30_pct": r((res[30][0] / res[60][0] - 1) * 100, 1),
                             "inc_60_to_15_pct": r((res[15][0] / res[60][0] - 1) * 100, 1),
                             "rms_interval60": r(res[60][1], 3), "rms_interval15": r(res[15][1], 3)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    def rng_of(col, sel=None):
        g = grid if sel is None else grid[sel]
        return [r(g[col].min(), 1), r(g[col].max(), 1)]

    summary = {
        "settings": {"fps": FPS, "frames": T, "seconds": T / FPS, "pixels": f"{N}x{N}", "videos_per_kind": N_VID,
                     "step": STEP, "search_range_px": vm.R, "base_interval_frames": BASE_GOP,
                     "grain_sd": GRAIN},
        "key_vs_diff_at_interval60": ratio_key,
        "by_kind_interval": by.to_dict(orient="records"),
        "wait_formula_note": "でたらめな所から見始めたときの待ちの平均＝（間隔−1）÷2コマ（式どおり）",
        "grid_summary": {
            "inc_60_to_30_pct_by_kind": {KINDS[k]: rng_of("inc_60_to_30_pct", grid.kind == k) for k in KINDS},
            "inc_60_to_15_pct_by_kind": {KINDS[k]: rng_of("inc_60_to_15_pct", grid.kind == k) for k in KINDS},
            "inc_60_to_30_pct_by_cuts": {str(c): rng_of("inc_60_to_30_pct", grid.cuts_in_4sec == c) for c in GRID_CUT},
            "inc_60_to_30_pct_by_step": {str(s): rng_of("inc_60_to_30_pct", grid.step == s) for s in GRID_STEP},
            "rms_change_60_to_15_max_abs": r((grid.rms_interval15 - grid.rms_interval60).abs().max(), 3),
            "still_over_busy_inc_60_to_30_min_ratio": r(
                (grid[grid.kind == "still"].set_index(["step", "cuts_in_4sec"]).inc_60_to_30_pct /
                 grid[grid.kind == "busy"].set_index(["step", "cuts_in_4sec"]).inc_60_to_30_pct).min(), 2),
        },
    }
    (RES / "a1420_main.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    # ---------- 図1：例のコマと、コマごとの大きさ ----------
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), gridspec_kw={"height_ratios": [1, 1.1]})
    fs = pd.read_csv(DATA / "frame_sizes_first_video.csv")
    for j, kind in enumerate(KINDS):
        axes[0, j].imshow(ex[kind][0], cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(KINDS[kind], fontsize=11); axes[0, j].axis("off")
        d = fs[(fs.kind == kind) & (fs.interval == 30)]
        cols = [ORANGE if k else LIGHT for k in d.is_key]
        axes[1, j].bar(d.frame, d.bytes, color=cols, width=1.0)
        axes[1, j].set_ylim(0, fs[fs.interval == 30].bytes.max() * 1.08)
        axes[1, j].set_xlabel("コマ（1秒30コマ）")
        if j == 0:
            axes[1, j].set_ylabel("1コマの大きさ（バイト）")
    fig.suptitle("例の動画（1本目の最初のコマ）と、間隔30コマで縮めたときのコマごとの大きさ\n"
                 "（橙＝全体を持つコマ、薄い青＝差だけを持つコマ）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1420_frames.png", SRC)

    # ---------- 図2：間隔と大きさ・待ち ----------
    GLAB = [f"{g / FPS:.2f}".rstrip("0").rstrip(".") for g in GOPS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for kind in KINDS:
        d = by[by.kind == kind]
        axes[0].plot(range(len(GOPS)), d.size_increase_pct, "o-", color=COLORS[kind], label=KINDS[kind])
    axes[0].axhline(0, color=GRAY, lw=0.8)
    axes[0].set_xticks(range(len(GOPS))); axes[0].set_xticklabels(GLAB)
    axes[0].set_xlabel("全体を持つコマの間隔（秒）"); axes[0].set_ylabel("大きさの増え（間隔2秒を0として、%）")
    axes[0].set_title("間隔を短くしたときの大きさの増え（3本の平均）", fontsize=11); axes[0].legend(fontsize=9, frameon=False)
    d = by[by.kind == "still"]
    axes[1].bar(range(len(GOPS)), d.wait_mean_sec, color=BLUE, label="平均")
    axes[1].plot(range(len(GOPS)), d.wait_max_sec, "s", color=INK, label="いちばん長い待ち")
    axes[1].set_xticks(range(len(GOPS))); axes[1].set_xticklabels(GLAB)
    axes[1].set_ylim(0, by.wait_max_sec.max() * 1.1)
    axes[1].set_xlabel("全体を持つコマの間隔（秒）"); axes[1].set_ylabel("待つ時間（秒）")
    axes[1].set_title("途中から見始めて、次の全体を持つコマまで待つ時間", fontsize=11); axes[1].legend(fontsize=9, frameon=False)
    fig.tight_layout()
    save(fig, "a1420_size_wait.png", SRC)

    # ---------- 図3：27通り ----------
    fig, ax = plt.subplots(figsize=(11, 4.4))
    lab, val, col = [], [], []
    cutname = {0: "0回", 2: "2回", 4: "4回"}
    for kind in KINDS:
        for c in GRID_CUT:
            for st in GRID_STEP:
                g = grid[(grid.kind == kind) & (grid.cuts_in_4sec == c) & (grid.step == st)].iloc[0]
                lab.append(f"{cutname[c]}・刻み{st:g}")
                val.append(g.inc_60_to_30_pct); col.append(COLORS[kind])
    ax.bar(range(len(val)), val, color=col)
    ax.set_xticks(range(len(val))); ax.set_xticklabels(lab, rotation=90, fontsize=7.5)
    ax.set_ylim(0, max(val) * 1.12)
    ax.set_ylabel("間隔2秒→1秒の大きさの増え（%）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLORS[k], label=KINDS[k]) for k in KINDS], fontsize=9, frameon=False)
    ax.set_title("確かめ27通り：間隔を2秒から1秒にしたときの大きさの増え（回＝4秒の中で場面が切りかわる回数）", fontsize=11)
    fig.tight_layout()
    save(fig, "a1420_grid.png", SRC, y=-0.08)
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
