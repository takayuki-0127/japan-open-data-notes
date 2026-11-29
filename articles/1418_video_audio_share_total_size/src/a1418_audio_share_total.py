"""1418 画質の設定を下げて映像を小さくしていくと、音声の分の割合が増えて、全体の大きさは映像の減り方ほど縮まないのか？（架空のデータ）

作成者が置いた架空の動画4種類（説明の画面・話す人・歩きながら・動きの多い）を、作成者が書いた簡単な圧縮の模型
（video_model.py）で、画質の設定90〜20の8段で縮める。音声は画質の設定によらず1秒あたり決まった量（作成者が置いた値）
とし、全体＝映像＋音声の縮み方と、映像だけの縮み方を比べる。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import video_model as vm

SEED = 1418
SRC = "架空の動画と作成者が書いた簡単な圧縮の模型・作成者が置いた音声の量（作成者が乱数で作成、seed 1418）"
KINDS = vm.KINDS
QS = [90, 80, 70, 60, 50, 40, 30, 20]
Q_TOP, Q_LOW = 90, 30
N_VID, SEC_VID = 2, 30
AUDIO = [1000, 2000, 4000]   # 音声の1秒あたりの量（バイト）。作成者が置いた値
AUDIO_BASE = 2000
COLORS = {"説明の画面": GRAY, "話す人": BLUE, "歩きながら": GREEN, "動きの多い": ORANGE}


def r(x, d=4):
    return round(float(x), d)


def q_to_reach(qs, ratios, target):
    """全体の比が target を下回る画質の設定（隣の2段の間をまっすぐ結んで読む）。届かなければ None"""
    for k in range(1, len(qs)):
        if ratios[k] <= target < ratios[k - 1]:
            w = (ratios[k - 1] - target) / (ratios[k - 1] - ratios[k])
            return qs[k - 1] + w * (qs[k] - qs[k - 1]), w
    return None, None


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows = []
    for kind in KINDS:
        vids = [vm.make_video(kind, rng, SEC_VID)[0] for _ in range(N_VID)]
        for q in QS:
            b, sc = 0, []
            for fr in vids:
                s, scs, _ = vm.encode_const(fr, q)
                b += s.sum(); sc.append(scs)
            rows.append({"kind": kind, "quality_setting": q, "video_bytes_per_sec": b / (N_VID * SEC_VID),
                         "mean_score": float(np.concatenate(sc).mean())})
    base = pd.DataFrame(rows)
    out = base.copy()
    out["video_bytes_per_sec"] = out.video_bytes_per_sec.map(lambda v: r(v, 2))
    out["mean_score"] = out.mean_score.map(lambda v: r(v, 2))
    out.to_csv(DATA / "video_size_by_setting.csv", index=False)

    # 音声の量ごとに全体を数える（映像の大きさはそのまま、足し算だけ）
    tab = []
    for a in AUDIO:
        for kind in KINDS:
            g = base[base.kind == kind].set_index("quality_setting").loc[QS]
            v = g.video_bytes_per_sec.values
            tot = v + a
            for q, vv, tt, sc in zip(QS, v, tot, g.mean_score.values):
                tab.append({"audio_bytes_per_sec": a, "kind": kind, "quality_setting": q, "video_bytes_per_sec": vv,
                            "total_bytes_per_sec": tt, "video_ratio_to_q90": vv / v[0], "total_ratio_to_q90": tt / tot[0], "video_pct_of_q90": 100 * vv / v[0], "total_pct_of_q90": 100 * tt / tot[0],
                            "audio_share_pct": 100 * a / tt, "mean_score": sc,
                            "formula_total_ratio": (a / tot[0]) + (1 - a / tot[0]) * (vv / v[0])})
    T = pd.DataFrame(tab)
    formula_gap = r(float((T.total_ratio_to_q90 - T.formula_total_ratio).abs().max()), 12)
    T_out = T.drop(columns=["formula_total_ratio", "video_ratio_to_q90", "total_ratio_to_q90"]).copy()
    for c in ["video_bytes_per_sec", "total_bytes_per_sec", "mean_score"]:
        T_out[c] = T_out[c].map(lambda v: r(v, 2))
    for c in ["video_pct_of_q90", "total_pct_of_q90", "audio_share_pct"]:
        T_out[c] = T_out[c].map(lambda v: r(v, 2))
    T_out.to_csv(RES / "size_by_setting.csv", index=False)

    # 種類×音声の量ごとのまとめ
    summ = []
    for a in AUDIO:
        for kind in KINDS:
            g = T[(T.audio_bytes_per_sec == a) & (T.kind == kind)].set_index("quality_setting").loc[QS]
            qh, w = q_to_reach(QS, g.total_ratio_to_q90.values, 0.5)
            vq, _ = q_to_reach(QS, g.video_ratio_to_q90.values, 0.5)
            if qh is not None:
                # 点数も同じ位置でまっすぐ結んで読む
                for j in range(1, len(QS)):
                    if QS[j] <= qh <= QS[j - 1]:
                        ww = (QS[j - 1] - qh) / (QS[j - 1] - QS[j])
                        score_h = g.mean_score.values[j - 1] + ww * (g.mean_score.values[j] - g.mean_score.values[j - 1])
                        vid_h = g.video_ratio_to_q90.values[j - 1] + ww * (g.video_ratio_to_q90.values[j] - g.video_ratio_to_q90.values[j - 1])
                        break
            else:
                score_h, vid_h = None, None
            summ.append({"audio_bytes_per_sec": a, "kind": kind,
                         "audio_share_at_q90_pct": r(g.audio_share_pct.loc[Q_TOP], 2),
                         "audio_share_at_q30_pct": r(g.audio_share_pct.loc[Q_LOW], 2),
                         "video_pct_q30": r(g.video_pct_of_q90.loc[Q_LOW], 2),
                         "total_pct_q30": r(g.total_pct_of_q90.loc[Q_LOW], 2),
                         "video_pct_q20": r(g.video_pct_of_q90.loc[20], 2),
                         "total_pct_q20": r(g.total_pct_of_q90.loc[20], 2),
                         "lowest_possible_total_pct": r(g.audio_share_pct.loc[Q_TOP], 2),
                         "setting_for_half_total": None if qh is None else r(qh, 1),
                         "setting_for_half_video": None if vq is None else r(vq, 1),
                         "video_pct_needed_for_half_total": None if vid_h is None else r(100 * vid_h, 2),
                         "score_at_q90": r(g.mean_score.loc[Q_TOP], 2),
                         "score_at_half_total": None if score_h is None else r(score_h, 2)})
    S = pd.DataFrame(summ)
    S.to_csv(RES / "summary_by_kind_audio.csv", index=False)

    sb = S[S.audio_bytes_per_sec == AUDIO_BASE].set_index("kind")
    main_json = {
        "setting": {"frame": "64x64", "frames_per_sec": vm.FPS, "videos_per_kind": N_VID, "seconds_per_video": SEC_VID,
                    "quality_settings": QS, "audio_bytes_per_sec_base": AUDIO_BASE, "audio_bytes_per_sec_checked": AUDIO},
        "base": {k: {c: (None if pd.isna(v) else v) for c, v in sb.loc[k].drop("audio_bytes_per_sec").to_dict().items()} for k in KINDS},
        "video_bytes_per_sec_q90": {k: r(base[(base.kind == k) & (base.quality_setting == Q_TOP)].video_bytes_per_sec.iloc[0], 2) for k in KINDS},
        "video_bytes_per_sec_q30": {k: r(base[(base.kind == k) & (base.quality_setting == Q_LOW)].video_bytes_per_sec.iloc[0], 2) for k in KINDS},
        "formula_max_abs_gap": formula_gap,
        "grid_range": {"total_pct_q30": [r(S.total_pct_q30.min(), 2), r(S.total_pct_q30.max(), 2)],
                       "video_pct_q30": [r(S.video_pct_q30.min(), 2), r(S.video_pct_q30.max(), 2)],
                       "audio_share_at_q30_pct": [r(S.audio_share_at_q30_pct.min(), 2), r(S.audio_share_at_q30_pct.max(), 2)],
                       "combos_half_not_reached": int(S.setting_for_half_total.isna().sum()), "combos": len(S),
                       "half_not_reached": [f"{x.kind}_{x.audio_bytes_per_sec}" for x in S.itertuples() if pd.isna(x.setting_for_half_total)]},
    }
    with open(RES / "a1418_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)
    figures(T, S)
    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


def figures(T, S):
    tb = T[T.audio_bytes_per_sec == AUDIO_BASE]
    # 図1：映像だけと全体の縮み方
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.9), sharey=True)
    for ax, kind in zip(axes, KINDS):
        g = tb[tb.kind == kind]
        ax.plot(g.quality_setting, g.video_pct_of_q90, color=COLORS[kind] if kind != "説明の画面" else INK, ls="--", marker="o", ms=3, label="映像だけ")
        ax.plot(g.quality_setting, g.total_pct_of_q90, color=COLORS[kind] if kind != "説明の画面" else INK, lw=2, marker="o", ms=3, label="映像＋音声")
        ax.axhline(50, color=GRAY, lw=0.8, ls=":")
        ax.set_xlim(92, 18)
        ax.set_title(kind, fontsize=11)
        ax.set_xlabel("画質の設定")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("画質の設定90に対する大きさ（%）")
    fig.suptitle(f"画質の設定を下げたときの大きさ（音声は1秒あたり{AUDIO_BASE:,}バイトで一定、点線は半分）", y=1.03)
    save(fig, "a1418_video_vs_total.png", SRC)

    # 図2：音声の割合
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for kind in KINDS:
        g = tb[tb.kind == kind]
        ax.plot(g.quality_setting, g.audio_share_pct, color=COLORS[kind] if kind != "説明の画面" else INK, marker="o", ms=4, label=kind)
    ax.set_xlim(92, 18); ax.set_ylim(0, 100)
    ax.set_xlabel("画質の設定"); ax.set_ylabel("全体の中の音声の割合（%）")
    ax.set_title(f"全体の中の音声の割合（音声は1秒あたり{AUDIO_BASE:,}バイト）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1418_audio_share.png", SRC)

    # 図3：音声の量×種類（画質の設定30での全体の比）
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    w = 0.25
    x = np.arange(len(KINDS))
    for j, a in enumerate(AUDIO):
        g = S[S.audio_bytes_per_sec == a].set_index("kind").loc[KINDS]
        ax.bar(x + (j - 1) * w, g.total_pct_q30, width=w, color=[LIGHT, BLUE, INK][j], label=f"映像＋音声（音声 {a:,}バイト/秒）")
    gv = S[S.audio_bytes_per_sec == AUDIO_BASE].set_index("kind").loc[KINDS]
    ax.scatter(x, gv.video_pct_q30, color=ORANGE, zorder=3, marker="D", s=30, label="映像だけ")
    ax.axhline(50, color=GRAY, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(KINDS)
    ax.set_ylim(0, 125)
    ax.set_ylabel("画質の設定90に対する大きさ（%）")
    ax.set_title("画質の設定30まで下げたときの大きさ（12通り）")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    save(fig, "a1418_grid.png", SRC)


if __name__ == "__main__":
    main()
