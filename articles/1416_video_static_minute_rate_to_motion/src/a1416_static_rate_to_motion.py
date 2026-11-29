"""1416 止まった場面の多い動画で測った1分あたりの量から、動きの多い動画の大きさを見込むと、何倍外れるのか？（架空のデータ）

作成者が置いた架空の動画4種類（説明の画面・話す人・歩きながら・動きの多い）を、作成者が書いた簡単な圧縮の模型
（video_model.py）で、画質を一定にして縮める。説明の画面で測った1分あたりの量×長さで、ほかの種類の大きさを見込み、
実際の大きさ÷見込みを数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import video_model as vm

SEED = 1416
SRC = "架空の動画と作成者が書いた簡単な圧縮の模型（作成者が乱数で作成、seed 1416）"
KINDS = vm.KINDS
REF = "説明の画面"
BASE_Q, BASE_GOP, BASE_DETAIL = 70, 60, 1.0
N_VID, MIN_VID = 4, 1.0          # 基本：種類ごとに4本、1本1分
GRID_Q = [80, 70, 55]
GRID_DETAIL = [0.5, 1.0, 2.0]
GRID_N, GRID_MIN = 2, 0.5        # 確かめ：種類ごとに2本、1本30秒
INTERVAL_CHECK = [24, 60, 120]        # 全体を持つコマの間隔（2秒・5秒・10秒）。説明の画面と動きの多いだけで確かめる
COLORS = {"説明の画面": GRAY, "話す人": BLUE, "歩きながら": GREEN, "動きの多い": ORANGE}


def r(x, d=2):
    return round(float(x), d)


def make_set(rng, n, minutes, detail):
    vids = []
    for kind in KINDS:
        for i in range(n):
            fr, cuts = vm.make_video(kind, rng, minutes * 60, detail=detail)
            vids.append({"kind": kind, "video": i, "frames": fr, "cuts": len(cuts) - 1, "minutes": minutes})
    return vids


def encode_set(vids, q, gop):
    rows = []
    for v in vids:
        s, sc, intra = vm.encode_const(v["frames"], q, gop)
        rows.append({"kind": v["kind"], "video": v["video"], "minutes": v["minutes"], "bytes": int(s.sum()),
                     "bytes_per_min": s.sum() / v["minutes"], "mean_score": sc.mean(), "full_frames": int(intra.sum()), "full_bytes": int(s[intra].sum()),
                     "scene_changes": v["cuts"], "sizes": s})
    return rows


def ratio_table(rows):
    df = pd.DataFrame([{k: v for k, v in x.items() if k != "sizes"} for x in rows])
    ref_rate = df[df.kind == REF].bytes.sum() / df[df.kind == REF].minutes.sum()
    df["estimate"] = ref_rate * df.minutes
    df["actual_over_estimate"] = df.bytes / df.estimate
    return df, ref_rate


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # ---- 基本 ----
    base_v = make_set(rng, N_VID, MIN_VID, BASE_DETAIL)
    base_rows = encode_set(base_v, BASE_Q, BASE_GOP)
    df, ref_rate = ratio_table(base_rows)
    by_kind = df.groupby("kind", sort=False).agg(
        videos=("video", "size"), bytes_per_min=("bytes_per_min", "mean"),
        ratio_mean=("actual_over_estimate", "mean"), ratio_min=("actual_over_estimate", "min"),
        ratio_max=("actual_over_estimate", "max"), mean_score=("mean_score", "mean"),
        scene_changes_per_min=("scene_changes", "sum")).reset_index()
    by_kind["scene_changes_per_min"] = by_kind.scene_changes_per_min / (by_kind.videos * MIN_VID)
    full_share = {k: float(df[df.kind == k].full_bytes.sum() / df[df.kind == k].bytes.sum()) for k in KINDS}
    by_kind["full_frame_bytes_share_pct"] = by_kind.kind.map(lambda k: 100 * full_share[k])
    out_kind = by_kind.copy()
    for c in ["bytes_per_min", "ratio_mean", "ratio_min", "ratio_max", "mean_score", "scene_changes_per_min", "full_frame_bytes_share_pct"]:
        out_kind[c] = out_kind[c].map(lambda v: r(v, 2))
    out_kind.to_csv(RES / "by_kind.csv", index=False)
    df_out = df.copy()
    for c in ["bytes_per_min", "mean_score", "estimate", "actual_over_estimate"]:
        df_out[c] = df_out[c].map(lambda v: r(v, 2))
    df_out.to_csv(DATA / "videos_base.csv", index=False)

    # ---- 説明の画面を1本だけで測ると ----
    pc = df[df.kind == REF][["video", "bytes"]].copy()
    pc["over_pooled_rate"] = pc.bytes / (ref_rate * MIN_VID)
    pc_out = pc.copy(); pc_out["over_pooled_rate"] = pc_out.over_pooled_rate.map(lambda v: r(v, 2))
    pc_out.to_csv(RES / "ref_one_video.csv", index=False)
    move = df[df.kind == "動きの多い"]
    piece_ratio = [float(move.bytes_per_min.mean() / (b / MIN_VID)) for b in pc.bytes]

    # ---- 1秒ごとの量（例） ----
    ex = []
    for kind in [REF, "動きの多い"]:
        x = [x for x in base_rows if x["kind"] == kind and x["video"] == 0][0]
        sec = x["sizes"].reshape(-1, vm.FPS).sum(axis=1)
        for i, b in enumerate(sec):
            ex.append({"kind": kind, "second": i + 1, "bytes": int(b)})
    pd.DataFrame(ex).to_csv(DATA / "per_second_example.csv", index=False)

    # ---- 全体を持つコマの間隔を変えると（基本の動画を縮め直す） ----
    iv_rows = []
    iv_v = [v for v in base_v if v["kind"] in (REF, "動きの多い")]
    for gop in INTERVAL_CHECK:
        rows = [x for x in base_rows if x["kind"] in (REF, "動きの多い")] if gop == BASE_GOP else encode_set(iv_v, BASE_Q, gop)
        d2, rr = ratio_table(rows)
        for kind in (REF, "動きの多い"):
            g = d2[d2.kind == kind]
            iv_rows.append({"full_frame_every_sec": gop / vm.FPS, "kind": kind, "bytes_per_min": r(g.bytes_per_min.mean(), 2),
                             "ratio_mean": r(g.actual_over_estimate.mean()), "ratio_min": r(g.actual_over_estimate.min()),
                             "ratio_max": r(g.actual_over_estimate.max())})
    iv_df = pd.DataFrame(iv_rows)
    iv_df.to_csv(RES / "full_frame_interval_check.csv", index=False)

    # ---- 確かめ：画質の設定×場面の細かさ ----
    grid_rows = []
    for detail in GRID_DETAIL:
        vids = make_set(rng, GRID_N, GRID_MIN, detail)
        for q in GRID_Q:
            rows = encode_set(vids, q, BASE_GOP)
            d2, rr = ratio_table(rows)
            for kind in KINDS:
                g = d2[d2.kind == kind]
                grid_rows.append({"quality_setting": q, "detail": detail, "kind": kind, "videos": len(g),
                                  "ref_bytes_per_min": r(rr, 2), "bytes_per_min": r(g.bytes_per_min.mean(), 2),
                                  "ratio_mean": r(g.actual_over_estimate.mean()), "ratio_min": r(g.actual_over_estimate.min()),
                                  "ratio_max": r(g.actual_over_estimate.max()), "mean_score": r(g.mean_score.mean(), 2)})
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(RES / "grid.csv", index=False)

    # ---- まとめ ----
    main_json = {
        "setting": {"frame": "64x64", "frames_per_sec": vm.FPS, "quality_setting": BASE_Q, "full_frame_every_sec": BASE_GOP / vm.FPS,
                    "videos_per_kind": N_VID, "minutes_per_video": MIN_VID, "detail": BASE_DETAIL},
        "base": {
            "ref_bytes_per_min": r(ref_rate, 2),
            "by_kind": {row.kind: {"bytes_per_min": r(row.bytes_per_min, 2), "ratio_mean": r(row.ratio_mean),
                                   "ratio_min": r(row.ratio_min), "ratio_max": r(row.ratio_max), "mean_score": r(row.mean_score, 2),
                                   "full_frame_bytes_share_pct": r(row.full_frame_bytes_share_pct, 2)}
                        for row in by_kind.itertuples()},
            "ref_one_video_over_pooled_min": r(pc.over_pooled_rate.min()),
            "ref_one_video_over_pooled_max": r(pc.over_pooled_rate.max()),
            "motion_ratio_from_one_ref_video_min": r(min(piece_ratio)),
            "motion_ratio_from_one_ref_video_max": r(max(piece_ratio)),
        },
        "grid_summary": {kind: {"ratio_mean_min": r(grid[grid.kind == kind].ratio_mean.min()),
                                "ratio_mean_max": r(grid[grid.kind == kind].ratio_mean.max())} for kind in KINDS if kind != REF},
        "full_frame_interval_check": {f"{row.full_frame_every_sec:g}sec_{row.kind}": {"bytes_per_min": row.bytes_per_min, "ratio_mean": row.ratio_mean}
                      for row in iv_df.itertuples()},
    }
    with open(RES / "a1416_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    figures(by_kind, ref_rate, pd.DataFrame(ex), grid)
    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


def figures(by_kind, ref_rate, ex, grid):
    # 図1：種類ごとの1分あたりの量
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = np.arange(len(KINDS))
    vals = [by_kind.set_index("kind").loc[k, "bytes_per_min"] / 1000 for k in KINDS]
    ax.bar(xs, vals, color=[COLORS[k] for k in KINDS], width=0.6)
    ax.axhline(ref_rate / 1000, color=INK, lw=1, ls="--", label="説明の画面で測った量（見込み）")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    for x, v, k in zip(xs, vals, KINDS):
        ratio = by_kind.set_index("kind").loc[k, "ratio_mean"]
        ax.text(x, v, f"{v:,.1f}\n（{ratio:.2f}倍）", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(KINDS)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("1分あたりの量（千バイト）")
    ax.set_title("画質の設定70での1分あたりの量（各4本の平均）")
    save(fig, "a1416_rate_by_kind.png", SRC)

    # 図2：1秒ごとの量
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for kind in [REF, "動きの多い"]:
        g = ex[ex.kind == kind]
        ax.plot(g.second, g.bytes / 1000, color=COLORS[kind] if kind != REF else INK, lw=1.2, label=kind)
    ax.set_ylim(0, None)
    ax.set_xlabel("秒"); ax.set_ylabel("1秒あたりの量（千バイト）")
    ax.set_title("1秒ごとの量（各1本目、1分）")
    ax.legend(frameon=False)
    save(fig, "a1416_per_second.png", SRC)

    # 図3：確かめ
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, detail in zip(axes, GRID_DETAIL):
        g = grid[grid.detail == detail]
        w = 0.25
        for j, kind in enumerate(KINDS[1:]):
            gg = g[g.kind == kind].set_index("quality_setting").loc[GRID_Q]
            ax.bar(np.arange(3) + (j - 1) * w, gg.ratio_mean, width=w, color=COLORS[kind], label=kind)
        ax.axhline(1, color=INK, lw=0.8)
        ax.set_xticks(np.arange(3)); ax.set_xticklabels([f"画質の設定{q}" for q in GRID_Q], fontsize=9)
        ax.set_title(f"場面の細かさ {detail}倍", fontsize=11)
    axes[0].set_ylabel("実際の大きさ÷見込み（倍）")
    axes[0].set_ylim(0, None)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("説明の画面の1分あたりの量から見込んだときの外れ（9通り、各2本の平均）", y=1.13)
    save(fig, "a1416_grid.png", SRC)


if __name__ == "__main__":
    main()
