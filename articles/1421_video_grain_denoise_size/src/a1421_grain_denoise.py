"""1421 暗い所で撮った粒の多い映像は、粒のない映像の何倍の大きさになり、粒を除く処理をかけると、大きさと元との差はどう動くのか？（架空のデータ）

作成者が置いた架空の暗い場面の動画（64×64画素・1秒30コマ・2秒＝60コマ、明るさだけ、明るさの平均は255のうち40前後）。
粒のない映像＝作成者が描いた本当の場面（画素の値を整数に丸めただけ）。
粒の多い映像＝本当の場面に、コマごとに変わる粒（標準偏差3の正規分布の乱数）を足したもの（これを「撮ったまま」とする）。
粒を除く処理（作成者が置いた簡単なもの）：
  1枚の中でならす：まわり3×3画素の平均と半分ずつ混ぜる（弱）、まわり3×3画素の平均に置きかえる（強）
  前後のコマと重ねる：前後のコマとの3コマの平均（そのまま重ねる。動くものはずれて重なる）、
                      前後のコマを、かたまりごとに似た所を探してずらしてから3コマで平均（動きに合わせて）
それぞれを、作成者が書いた簡単な圧縮の模型（a1421_video_model.py、刻み2、全体を持つコマは30コマごと）で縮め、
①大きさ、②撮ったまま（粒の多い映像）との差、③本当の場面（粒のない映像）との差（どちらも画素の差の二乗平均の平方根）を数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import a1421_video_model as vm

SEED = 1421
SRC = "架空の暗い場面の動画と作成者が置いた簡単な圧縮の模型（作成者が式と乱数で作成、seed 1421）"
FPS, T, N = 30, 60, 64
GOP, STEP, GRAIN = 30, 2.0, 3.0
T_GRID = 30
N_VID = 3
FILTERS = {"none_clean": "粒のない映像（本当の場面）",
           "grainy": "粒の多い映像（撮ったまま）",
           "smooth_weak": "1枚の中でならす（弱）",
           "smooth_strong": "1枚の中でならす（強）",
           "overlap_plain": "前後のコマと重ねる（そのまま）",
           "overlap_aligned": "前後のコマと重ねる（動きに合わせて）"}
GRID_GRAIN = [1.5, 3.0, 6.0]
GRID_STEP = [2.0, 4.0, 8.0]
GRID_SPEED = [0.5, 1.5, 3.0]   # 動くものの速さ（画素/コマ）。画面全体の動きはその4分の1


def r(x, d=2):
    return round(float(x), d)


def box(f, k):
    """コマごとに、まわり k×k 画素の平均（端は端の値をのばす）"""
    p = k // 2
    g = np.pad(f, [(0, 0), (p, p), (p, p)], mode="edge")
    out = np.zeros(f.shape)
    for dy in range(k):
        for dx in range(k):
            out += g[:, dy:dy + f.shape[1], dx:dx + f.shape[2]]
    return out / (k * k)


def temporal(f, k):
    """前後のコマとの平均（k コマ。はじめと終わりは、ある分だけで平均）"""
    p = k // 2
    out = np.zeros(f.shape)
    for t in range(f.shape[0]):
        a, b = max(0, t - p), min(f.shape[0], t + p + 1)
        out[t] = f[a:b].mean(axis=0)
    return out


def temporal_aligned(g8):
    """前後のコマを、かたまりごとに似た所を探してずらしてから、3コマで平均する"""
    f = g8.astype(float)
    T_ = f.shape[0]
    mvf, mvr = vm.motion_vectors(g8), vm.motion_vectors(g8[::-1])
    out = np.empty_like(f)
    for t in range(T_):
        acc = [f[t]]
        if t > 0:
            acc.append(vm.predict(f[t - 1], mvf[t]))
        if t < T_ - 1:
            acc.append(vm.predict(f[t + 1], mvr[T_ - 1 - t]))
        out[t] = np.mean(acc, axis=0)
    return out


def apply_filter(name, grainy, clean):
    g = grainy.astype(float)
    if name == "none_clean":
        out = clean.astype(float)
    elif name == "grainy":
        out = g
    elif name == "smooth_weak":
        out = 0.5 * g + 0.5 * box(g, 3)
    elif name == "smooth_strong":
        out = box(g, 3)
    elif name == "overlap_plain":
        out = temporal(g, 3)
    elif name == "overlap_aligned":
        out = temporal_aligned(grainy)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def one_video(rng, grain, step, over=None, names=FILTERS, T=T):
    clean, _ = vm.make_video(rng, "dark", T, N, grain=0.0, over=over)
    grainy = np.clip(np.round(clean.astype(float) + rng.normal(0, grain, clean.shape)), 0, 255).astype(np.uint8)
    out = {}
    for name in names:
        src = apply_filter(name, grainy, clean)
        mv = vm.motion_vectors(src)
        s, k, rec = vm.encode(src, step, GOP, mv)
        out[name] = {"bytes": int(s.sum()), "key_bytes": float(s[k == 1].mean()), "diff_bytes": float(s[k == 0].mean()),
                     "rms_vs_captured": vm.rms(rec, grainy), "rms_vs_true": vm.rms(rec, clean),
                     "pre_rms_vs_true": vm.rms(src, clean), "pre_rms_vs_captured": vm.rms(src, grainy),
                     "_rec": rec, "_src": src}
    return out, clean, grainy


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows, ex = [], None
    for v in range(N_VID):
        out, clean, grainy = one_video(rng, GRAIN, STEP)
        if v == 0:
            ex = {k: (o["_src"], o["_rec"]) for k, o in out.items()}
        for name, o in out.items():
            rows.append({"video": v, "filter": name, **{k: x for k, x in o.items() if not k.startswith("_")}})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(DATA / "videos_by_filter.csv", index=False)
    clean_b = df[df["filter"] == "none_clean"].set_index("video")["bytes"]
    df["size_vs_clean"] = df.bytes.values / clean_b.loc[df.video].values
    by = df.groupby("filter", sort=False).mean(numeric_only=True).reset_index()
    by.insert(1, "filter_ja", by["filter"].map(FILTERS))
    by = by.drop(columns="video")
    by_out = by.copy()
    for c in by_out.columns[2:]:
        by_out[c] = by_out[c].map(lambda x: r(x, 3))
    by_out.to_csv(RES / "by_filter.csv", index=False)

    # 確かめ：27通り（粒の強さ×刻み×動きの速さ、各1本）
    grid = []
    names = ["none_clean", "grainy", "smooth_weak", "overlap_aligned"]
    for gr in GRID_GRAIN:
        for st in GRID_STEP:
            for sp in GRID_SPEED:
                out, _, _ = one_video(rng, gr, st, over={"speed": sp, "pan": sp / 4}, names=names, T=T_GRID)
                c, g = out["none_clean"], out["grainy"]
                row = {"grain_sd": gr, "step": st, "speed": sp,
                       "grainy_over_clean": r(g["bytes"] / c["bytes"], 3),
                       "grainy_rms_vs_true": r(g["rms_vs_true"], 3), "grainy_rms_vs_captured": r(g["rms_vs_captured"], 3),
                       "clean_rms_vs_true": r(c["rms_vs_true"], 3)}
                for f in ["smooth_weak", "overlap_aligned"]:
                    o = out[f]
                    row[f + "_over_clean"] = r(o["bytes"] / c["bytes"], 3)
                    row[f + "_rms_vs_true"] = r(o["rms_vs_true"], 3)
                    row[f + "_rms_vs_captured"] = r(o["rms_vs_captured"], 3)
                grid.append(row)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    def rg(s):
        return [r(s.min(), 3), r(s.max(), 3)]

    gsum = {
        "grainy_over_clean": rg(grid.grainy_over_clean),
        "grainy_over_clean_by_grain": {str(g): rg(grid[grid.grain_sd == g].grainy_over_clean) for g in GRID_GRAIN},
        "grainy_over_clean_by_step": {str(s): rg(grid[grid.step == s].grainy_over_clean) for s in GRID_STEP},
    }
    for f in ["smooth_weak", "overlap_aligned"]:
        gsum[f + "_over_clean"] = rg(grid[f + "_over_clean"])
        gsum[f + "_size_cut_share_of_grain_extra_pct"] = rg(
            (grid.grainy_over_clean - grid[f + "_over_clean"]) / (grid.grainy_over_clean - 1) * 100)
        gsum[f + "_captured_diff_up_count"] = int((grid[f + "_rms_vs_captured"] > grid.grainy_rms_vs_captured).sum())
        gsum[f + "_true_diff_down_count"] = int((grid[f + "_rms_vs_true"] < grid.grainy_rms_vs_true).sum())
        gsum[f + "_true_diff_down_count_by_grain"] = {str(g): int((grid[grid.grain_sd == g][f + "_rms_vs_true"] <
                                                                   grid[grid.grain_sd == g].grainy_rms_vs_true).sum()) for g in GRID_GRAIN}
        down = grid[grid[f + "_rms_vs_true"] >= grid.grainy_rms_vs_true]
        gsum[f + "_true_diff_not_down"] = down[["grain_sd", "step", "speed"]].to_dict(orient="records")
    gsum["n"] = len(grid)
    gsum["clean_rms_over_grainy_count"] = int((grid.clean_rms_vs_true > grid.grainy_rms_vs_true).sum())
    gsum["clean_rms_over_grainy_count_by_grain"] = {str(g): int((grid[grid.grain_sd == g].clean_rms_vs_true >
                                                                 grid[grid.grain_sd == g].grainy_rms_vs_true).sum()) for g in GRID_GRAIN}

    base = {}
    for _, row in by.iterrows():
        base[row["filter"]] = {"label": row["filter_ja"], "kbytes": r(row.bytes / 1000, 2), "size_vs_clean": r(row.size_vs_clean, 3),
                               "key_bytes": r(row.key_bytes, 1), "diff_bytes": r(row.diff_bytes, 1),
                               "rms_vs_captured": r(row.rms_vs_captured, 3), "rms_vs_true": r(row.rms_vs_true, 3),
                               "pre_rms_vs_true": r(row.pre_rms_vs_true, 3), "pre_rms_vs_captured": r(row.pre_rms_vs_captured, 3)}
    g = by.set_index("filter")
    derived = {"grain_extra_cut_pct": {f: r((g.loc["grainy", "size_vs_clean"] - g.loc[f, "size_vs_clean"]) /
                                           (g.loc["grainy", "size_vs_clean"] - 1) * 100, 1) for f in FILTERS if f not in ("none_clean", "grainy")},
               "grainy_diff_over_clean_diff_frames": r(g.loc["grainy", "diff_bytes"] / g.loc["none_clean", "diff_bytes"], 2),
               "grainy_key_over_clean_key_frames": r(g.loc["grainy", "key_bytes"] / g.loc["none_clean", "key_bytes"], 2)}
    summary = {"settings": {"fps": FPS, "frames": T, "pixels": f"{N}x{N}", "videos": N_VID, "grain_sd": GRAIN, "step": STEP,
                            "full_frame_interval": GOP, "search_range_px": vm.R},
               "base": base, "derived": derived, "grid_summary": gsum}
    (RES / "a1421_main.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    # ---------- 図1：例のコマ ----------
    show = ["none_clean", "grainy", "overlap_plain", "overlap_aligned"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.6))
    t_show = 40
    for j, f in enumerate(show):
        src, rec = ex[f]
        for i, (img, lab) in enumerate([(src, "縮める前"), (rec, "縮めて戻したあと")]):
            axes[i, j].imshow(img[t_show], cmap="gray", vmin=10, vmax=75)
            axes[i, j].axis("off")
            axes[i, j].set_title(f"{FILTERS[f]}\n{lab}" if i == 0 else lab, fontsize=9)
    fig.suptitle("例の暗い場面（1本目の40コマ目。見やすいように明るさ10〜75を白黒いっぱいに広げて表示）", fontsize=11)
    fig.tight_layout()
    save(fig, "a1421_frames.png", SRC)

    # ---------- 図2：大きさと2つの差 ----------
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    labs = [FILTERS[f].replace("（", "\n（") for f in FILTERS]
    cols = [GREEN, INK, LIGHT, LIGHT, GRAY, ORANGE]
    x = np.arange(len(FILTERS))
    axes[0].barh(x, by.size_vs_clean, color=cols)
    axes[0].set_xlabel("大きさ（粒のない映像を1として）"); axes[0].set_title("縮めたあとの大きさ", fontsize=11)
    axes[1].barh(x, by.rms_vs_captured, color=cols)
    axes[1].set_xlabel("撮ったままとの差（画素の差）"); axes[1].set_title("撮ったまま（粒あり）との差", fontsize=11)
    axes[2].barh(x, by.rms_vs_true, color=cols)
    axes[2].set_xlabel("本当の場面との差（画素の差）"); axes[2].set_title("本当の場面（粒なし）との差", fontsize=11)
    for a in axes:
        a.set_yticks(x); a.set_yticklabels(labs if a is axes[0] else [""] * len(x), fontsize=8.5); a.invert_yaxis()
        a.set_xlim(0, None)
    fig.suptitle("粒を除く処理と、大きさ・2つの物差しの差（3本の平均、刻み2）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1421_size_diff.png", SRC)

    # ---------- 図3：27通り ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    lab = [f"粒{a:g}・刻み{b:g}・速さ{c:g}" for a, b, c in zip(grid.grain_sd, grid.step, grid.speed)]
    xx = np.arange(len(grid))
    w = 0.28
    axes[0].bar(xx - w, grid.grainy_over_clean, w, color=INK, label="粒の多い映像")
    axes[0].bar(xx, grid.smooth_weak_over_clean, w, color=LIGHT, label=FILTERS["smooth_weak"])
    axes[0].bar(xx + w, grid.overlap_aligned_over_clean, w, color=ORANGE, label=FILTERS["overlap_aligned"])
    axes[0].axhline(1, color=GREEN, lw=1)
    axes[0].set_ylim(0, grid.grainy_over_clean.max() * 1.1)
    axes[0].set_ylabel("大きさ（粒のない映像を1として）"); axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_title("大きさ（緑の線＝粒のない映像）", fontsize=11)
    axes[1].bar(xx - w, grid.grainy_rms_vs_true, w, color=INK)
    axes[1].bar(xx, grid.smooth_weak_rms_vs_true, w, color=LIGHT)
    axes[1].bar(xx + w, grid.overlap_aligned_rms_vs_true, w, color=ORANGE)
    axes[1].plot(xx, grid.clean_rms_vs_true, "_", color=GREEN, ms=9, mew=2, label="粒のない映像を縮めたとき")
    axes[1].set_ylim(0, None)
    axes[1].set_ylabel("本当の場面との差（画素の差）"); axes[1].legend(fontsize=8, frameon=False)
    axes[1].set_title("本当の場面との差", fontsize=11)
    for a in axes:
        a.set_xticks(xx); a.set_xticklabels(lab, rotation=90, fontsize=7)
    fig.suptitle("確かめ27通り（粒の標準偏差×刻み×動くものの速さ、各1本・1秒）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1421_grid.png", SRC, y=-0.06)
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
