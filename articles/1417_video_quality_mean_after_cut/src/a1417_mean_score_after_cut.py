"""1417 動画全体の画質の点数を全部のコマの平均で出すと、場面が切りかわった直後の短い悪い場面は、平均にどれだけ表れるのか？（架空のデータ）

作成者が置いた架空の動画（動きの多い場面が4〜6秒ごとに切りかわる）を、作成者が書いた簡単な圧縮の模型
（video_model.py）で、1秒あたりの量の上限に合わせて縮める。コマごとの画質の点数（作成者が置いた式）から、
全部のコマの平均と、切りかわり直後のコマの点数・ほかのまとめ方を比べる。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import video_model as vm

SEED = 1417
SRC = "架空の動画と作成者が書いた簡単な圧縮の模型（作成者が乱数で作成、seed 1417）"
KIND = "動きの多い"
BASE_RATE, BASE_CUT, BASE_BOOST = 12000, (4, 6), 3.0
N_VID, SEC_VID = 6, 60
GRID_RATE = [7000, 12000, 20000]
GRID_CUT = [(2, 3), (4, 6), (10, 15)]
GRID_N, GRID_SEC = 2, 30
BOOST_CHECK = [1.0, 3.0, 6.0]  # 全体を持つコマの持ち分（ふつうのコマの何倍か）
WIN_SHORT, WIN_LONG = 6, 12  # 切りかわりから0.5秒・1秒


def r(x, d=2):
    return round(float(x), d)


def summarize(sc, cuts):
    """1本の動画のコマごとの点数から、まとめ方ごとの値を出す"""
    n = len(sc)
    w6 = np.zeros(n, bool); w12 = np.zeros(n, bool)
    first, worst = [], []
    for c in cuts[1:]:
        w6[c:c + WIN_SHORT] = True; w12[c:c + WIN_LONG] = True
        first.append(sc[c]); worst.append(sc[c:c + WIN_LONG].min())
    rest = sc[~w12]
    sec = sc[: n // vm.FPS * vm.FPS].reshape(-1, vm.FPS).mean(axis=1)
    return {
        "mean_all": sc.mean(),
        "mean_rest": rest.mean(),
        "mean_first_frame_after_cut": float(np.mean(first)),
        "mean_worst_frame_within_one_sec": float(np.mean(worst)),
        "mean_within_half_sec": sc[w6].mean(),
        "mean_within_one_sec": sc[w12].mean(),
        "share_within_half_sec_pct": 100 * w6.mean(),
        "share_within_one_sec_pct": 100 * w12.mean(),
        "drop_of_mean_by_cuts": rest.mean() - sc.mean(),
        "depth_worst_frame": rest.mean() - float(np.mean(worst)),
        "depth_half_sec": rest.mean() - sc[w6].mean(),
        "low5pct_frame": float(np.percentile(sc, 5)),
        "lowest_frame": sc.min(),
        "lowest_one_sec_mean": sec.min(),
        "frames_10pts_below_rest_pct": 100 * float((sc < rest.mean() - 10).mean()),
        "low_frames_after_cut_pct": 100 * float(w12[sc < rest.mean() - 10].mean()) if (sc < rest.mean() - 10).any() else float("nan"),
        "cuts": len(cuts) - 1,
    }


def run_set(vids, rate, boost):
    out = []
    for i, (fr, cuts) in enumerate(vids):
        s, sc, intra, qs = vm.encode_rate(fr, rate, buffer_sec=1.0, full_boost=boost)
        d = summarize(sc, cuts)
        d.update({"video": i, "bytes_per_sec": s.sum() / (len(fr) / vm.FPS)})
        out.append((d, sc, s, qs, cuts))
    return out


def mean_of(rows, key):
    v = [d[key] for d, *_ in rows if not np.isnan(d[key])]
    return float(np.mean(v)) if v else float("nan")


KEYS = ["mean_all", "mean_rest", "mean_first_frame_after_cut", "mean_worst_frame_within_one_sec", "mean_within_half_sec", "mean_within_one_sec",
        "share_within_half_sec_pct", "share_within_one_sec_pct", "drop_of_mean_by_cuts", "depth_worst_frame",
        "depth_half_sec", "low5pct_frame", "lowest_frame", "lowest_one_sec_mean", "frames_10pts_below_rest_pct",
        "low_frames_after_cut_pct", "bytes_per_sec"]


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    vids = [vm.make_video(KIND, rng, SEC_VID, cut_range=BASE_CUT) for _ in range(N_VID)]
    base = run_set(vids, BASE_RATE, BASE_BOOST)
    pd.DataFrame([{k: (int(d[k]) if k in ("video", "cuts") else r(d[k], 2)) for k in ["video", "cuts"] + KEYS} for d, *_ in base]).to_csv(DATA / "videos_base.csv", index=False)
    base_sum = {k: r(mean_of(base, k)) for k in KEYS}

    # 切りかわりからのコマの順ごとの点数（基本の6本、切りかわりの2コマ前〜24コマ後）
    prof = []
    for d, sc, s, qs, cuts in base:
        rest = d["mean_rest"]
        for c in cuts[1:]:
            for k in range(-2, 25):
                if 0 <= c + k < len(sc) and (k < 0 or c + k < (cuts[cuts.index(c) + 1] if cuts.index(c) + 1 < len(cuts) else len(sc))):
                    prof.append({"frame_from_cut": k, "score_minus_rest": sc[c + k] - rest, "bytes": s[c + k], "quality_setting": qs[c + k]})
    pf = pd.DataFrame(prof).groupby("frame_from_cut").agg(score_minus_rest=("score_minus_rest", "mean"),
                                                           bytes=("bytes", "mean"), quality_setting=("quality_setting", "mean"),
                                                           cuts=("bytes", "size")).reset_index()
    pf_out = pf.copy()
    for c in ["score_minus_rest", "bytes", "quality_setting"]:
        pf_out[c] = pf_out[c].map(lambda v: r(v, 2))
    pf_out.to_csv(RES / "after_cut_profile.csv", index=False)
    # 切りかわりの次のコマから数えて、そこから1秒（12コマ目）までがずっと−1点より上になる最初のコマ
    rec = pf[(pf.frame_from_cut >= 1) & (pf.frame_from_cut < WIN_LONG)].set_index("frame_from_cut").score_minus_rest
    recover_frame = next((k for k in rec.index if (rec.loc[k:] > -1.0).all()), None)

    # 例：1本目のコマごとの点数
    d0, sc0, s0, q0, c0 = base[0]
    pd.DataFrame({"frame": np.arange(len(sc0)), "second": np.round(np.arange(len(sc0)) / vm.FPS, 3), "score": np.round(sc0, 3),
                  "bytes": s0, "quality_setting": q0,
                  "scene_change": np.isin(np.arange(len(sc0)), c0[1:]).astype(int)}).to_csv(DATA / "first_video_frames.csv", index=False)

    # 確かめ1：全体を持つコマの持ち分（基本の動画を縮め直す）
    buf_rows = []
    for b in BOOST_CHECK:
        rows = base if b == BASE_BOOST else run_set(vids, BASE_RATE, b)
        buf_rows.append({"full_frame_allowance_times": b, **{k: r(mean_of(rows, k), 2) for k in KEYS}})
    pd.DataFrame(buf_rows).to_csv(RES / "full_frame_allowance_check.csv", index=False)

    # 確かめ2：切りかわりの間隔×量の上限（9通り）
    grid = []
    for cut in GRID_CUT:
        gv = [vm.make_video(KIND, rng, GRID_SEC, cut_range=cut) for _ in range(GRID_N)]
        for rate in GRID_RATE:
            rows = run_set(gv, rate, BASE_BOOST)
            grid.append({"cut_every_sec": f"{cut[0]}-{cut[1]}", "rate_bytes_per_sec": rate,
                         **{k: r(mean_of(rows, k), 2) for k in KEYS}})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)

    main_json = {
        "setting": {"kind": KIND, "frames_per_sec": vm.FPS, "rate_bytes_per_sec": BASE_RATE, "cut_every_sec": list(BASE_CUT),
                    "carry_over_sec": 1.0, "full_frame_allowance_times": BASE_BOOST, "videos": N_VID, "seconds_per_video": SEC_VID,
                    "score": "100 - 3 x root mean square pixel difference, clipped to 0-100"},
        "base": base_sum,
        "base_check": {"drop_equals_share_times_depth_one_sec": r(mean_of(base, "share_within_one_sec_pct") / 100 *
                                                                 (mean_of(base, "mean_rest") - mean_of(base, "mean_within_one_sec")), 2)},
        "recover_frame_within_1pt": None if recover_frame is None else int(recover_frame),
        "grid_range": {k: [r(g[k].min(), 2), r(g[k].max(), 2)] for k in ["drop_of_mean_by_cuts", "depth_worst_frame", "depth_half_sec",
                                                                         "share_within_one_sec_pct", "frames_10pts_below_rest_pct"]},
        "allowance_check": {f"{x['full_frame_allowance_times']:g}x": {k: x[k] for k in ["mean_all", "drop_of_mean_by_cuts", "depth_worst_frame", "depth_half_sec", "lowest_one_sec_mean"]} for x in buf_rows},
    }
    with open(RES / "a1417_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)
    figures(sc0, c0, pf, base_sum, g)
    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


def figures(sc0, c0, pf, bs, g):
    # 図1：1本目のコマごとの点数
    fig, ax = plt.subplots(figsize=(9, 3.9))
    tt = np.arange(len(sc0)) / vm.FPS
    ax.plot(tt, sc0, color=BLUE, lw=0.8, label="コマごとの点数")
    for c in c0[1:]:
        ax.axvline(c / vm.FPS, color=GRAY, lw=0.6, ls=":")
    ax.axhline(sc0.mean(), color=ORANGE, lw=1.5, label=f"全部のコマの平均（{sc0.mean():.2f}点）")
    ax.set_ylim(50, 100)
    ax.set_xlabel("秒（点線は場面の切りかわり）"); ax.set_ylabel("画質の点数")
    ax.set_title("1本目（60秒）のコマごとの画質の点数。縦軸は50点から")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "a1417_frames.png", SRC)

    # 図2：切りかわりからのコマの順ごと
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.bar(pf.frame_from_cut, pf.score_minus_rest, color=[ORANGE if k >= 0 and k < WIN_SHORT else (LIGHT if k >= 0 else GRAY) for k in pf.frame_from_cut])
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(-bs["drop_of_mean_by_cuts"], color=BLUE, lw=1.2, ls="--", label=f"全部のコマの平均の下がり（{bs['drop_of_mean_by_cuts']:.2f}点）")
    ax.set_xlabel("場面の切りかわりからのコマの順（1秒＝12コマ、0が切りかわったコマ）")
    ax.set_ylabel("ほかのコマの平均からの差（点）")
    ax.set_title("切りかわり直後のコマの点数（基本の6本・全部の切りかわりの平均）\nほかのコマ＝切りかわりから1秒より後のコマ。濃い色は切りかわりから0.5秒", fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "a1417_after_cut.png", SRC)

    # 図3：9通り
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    labels = [f"{c}秒ごと\n上限{r_:,}" for c in g.cut_every_sec.unique() for r_ in GRID_RATE]
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.depth_worst_frame, width=0.4, color=ORANGE, label="切りかわりから1秒の中でいちばん低いコマの下がり")
    ax.bar(x + 0.2, g.drop_of_mean_by_cuts, width=0.4, color=BLUE, label="全部のコマの平均の下がり")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, max(g.depth_worst_frame) * 1.35)
    ax.set_ylabel("ほかのコマの平均からの下がり（点）")
    ax.set_title("切りかわりの間隔×1秒あたりの量の上限（バイト）の9通り（各2本の平均）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1417_grid.png", SRC)


if __name__ == "__main__":
    main()
