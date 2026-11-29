"""1422 手持ちで撮って画面全体が少しずつ揺れる動画は、止めて撮った同じ場面の何倍の量になり、
揺れを直す処理でどこまで戻るのか？（架空のデータ）

作成者が式と乱数で作った架空の場面（なめらかな波を重ねた絵＋ゆっくり動く円、粒あり）を、
①止めて撮る、②手持ちで撮る（画面全体が少しずつ揺れる）、③揺れを直す（本当の揺れを知って直す）、
④揺れを直す（コマどうしのずれを見積もって直す）の4通りで作り、作成者が置いた簡単な圧縮の模型で縮めて大きさを比べる。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import shift as subshift
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1422_codec import Scene, encode

SEED = 1422
SRC = "架空の場面と作成者が置いた簡単な圧縮の模型（作成者が式と乱数で作成、seed 1422）"
T, H, W, M = 20, 64, 64, 8          # コマの数・縦横の画素・まわりの余白
BASE = {"detail": 1.0, "grain": 1.0, "s": 4.0, "R": 8}
RHO = 0.8                           # 揺れのつながり（前のコマの揺れの0.8倍が残る）
AMPS = [0.5, 1.0, 2.0, 4.0]         # 揺れの大きさ（標準偏差、画素）
N_SCENE = 6
GRID_DETAIL = [0.7, 1.0, 1.4]
GRID_GRAIN = [0.0, 1.0, 3.0]
GRID_S = [2.0, 4.0, 8.0]
GRID_SCENE = 1
GRID_AMP = 2.0
VERS = ["止めて撮った", "手持ち", "直した（ゆっくりした動きは残す）", "直した（位置を止める）", "直した（本当の揺れで）"]
STABS = VERS[2:]


def r(x, d=3):
    return round(float(x), d)


def shake_path(rng, A):
    p = np.zeros((T, 2))
    p[0] = rng.normal(0, A, 2)
    e = rng.normal(0, A * np.sqrt(1 - RHO ** 2), (T, 2))
    for t in range(1, T):
        p[t] = RHO * p[t - 1] + e[t]
    return p  # (横, 縦)


def make_scene(rng, detail):
    sc = Scene(rng, detail=detail)
    sc.add_disc(rng.uniform(20, 44), rng.uniform(20, 44), rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5),
                rng.uniform(6, 10), rng.uniform(200, 240))
    return sc


def shoot(sc, path, grain_arr):
    """余白つきで撮る（80×80）。path=None なら止めて撮る"""
    out = []
    for t in range(T):
        cx, cy = (0.0, 0.0) if path is None else path[t]
        img = sc.render(t, -M + cx, -M + cy, H + 2 * M, W + 2 * M) + grain_arr[t]
        out.append(np.clip(np.round(img), 0, 255))
    return np.array(out)


def crop(big):
    return big[:, M:-M, M:-M]


def estimate_path(big):
    """コマどうしのずれを、真ん中の48×48で1画素ずつ探し、前後の差の形から半端な分も見積もって足し上げる"""
    est = np.zeros((T, 2))
    c = slice(M + 8, M + 8 + 48)
    for t in range(1, T):
        a, b = big[t - 1], big[t]
        best = {}
        for dy in range(-6, 7):
            for dx in range(-6, 7):
                pa = a[M + 8 + dy:M + 8 + dy + 48, M + 8 + dx:M + 8 + dx + 48]
                best[(dy, dx)] = np.mean((b[c, c] - pa) ** 2)
        (dy, dx) = min(best, key=best.get)
        sub = []
        for k, (o1, o2) in enumerate([((dy, dx - 1), (dy, dx + 1)), ((dy - 1, dx), (dy + 1, dx))]):
            e0, e1, e2 = best[(dy, dx)], best.get(o1, np.inf), best.get(o2, np.inf)
            den = e1 - 2 * e0 + e2
            sub.append(0.5 * (e1 - e2) / den if np.isfinite(den) and den > 0 else 0.0)
        est[t] = est[t - 1] + np.array([dx + sub[0], dy + sub[1]])
    return est


def smooth(p, w=7):
    k = w // 2
    q = np.pad(p, ((k, k), (0, 0)), mode="edge")
    return np.array([q[t:t + w].mean(0) for t in range(T)])


def stabilize(big, corr):
    """corr（横, 縦）だけ絵をずらして（なめらかにつなぐ3次の補い）、真ん中の64×64を切り出す"""
    out = [np.clip(np.round(subshift(big[t], (corr[t, 1], corr[t, 0]), order=3, mode="nearest")), 0, 255)
           for t in range(T)]
    return crop(np.array(out))


def run_one(sc_seed, A, detail, grain, s, R, with_half=False):
    rng = np.random.default_rng(sc_seed)
    sc = make_scene(rng, detail)
    g = rng.normal(0, grain, (T, H + 2 * M, W + 2 * M)) if grain > 0 else np.zeros((T, H + 2 * M, W + 2 * M))
    p = shake_path(rng, A)
    big_tri, big_sh = shoot(sc, None, g), shoot(sc, p, g)
    tri, sh = crop(big_tri), crop(big_sh)
    est = estimate_path(big_sh)
    corr_sm = est - smooth(est)       # 7コマの平均の動きは残し、そこからの揺れだけを直す
    corr_fix = est - est.mean(0)      # 見積もった揺れをすべて打ち消して、位置を止める
    lefts = {}
    for k, c in [("sm", corr_sm), ("fix", corr_fix)]:
        lf = p - c
        lf = lf - lf.mean(0)
        lefts[k] = float(np.sqrt((lf ** 2).sum(1).mean()))
    vids = {"止めて撮った": tri, "手持ち": sh, "直した（ゆっくりした動きは残す）": stabilize(big_sh, corr_sm),
            "直した（位置を止める）": stabilize(big_sh, corr_fix), "直した（本当の揺れで）": stabilize(big_sh, p)}
    rows = []
    enc_store = {}
    for v, fr in vids.items():
        o = encode(fr, s, R=R, return_detail=True)
        enc_store[v] = o
        rows.append({"version": v, "codec": "1画素", "bytes": o["bytes"], "p_bytes": o["frame_bits"][1:].sum() / 8,
                     "rms": o["rms"], "rms_vs_tripod": float(np.sqrt(np.mean((fr - tri) ** 2))),
                     "vec_share": o["vec_bits"] / o["frame_bits"][1:].sum()})
    if with_half:
        for v in ["止めて撮った", "手持ち"]:
            o = encode(vids[v], s, R=R // 2, halfpel=True, return_detail=True)
            rows.append({"version": v, "codec": "半画素", "bytes": o["bytes"], "p_bytes": o["frame_bits"][1:].sum() / 8,
                         "rms": o["rms"], "rms_vs_tripod": float(np.sqrt(np.mean((vids[v] - tri) ** 2))),
                         "vec_share": o["vec_bits"] / o["frame_bits"][1:].sum()})
    shake_rms = float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()))
    step = np.diff(p, axis=0)
    for row in rows:
        row.update(shake_rms=shake_rms, left_rms_sm=lefts["sm"], left_rms_fix=lefts["fix"], step_rms=float(np.sqrt((step ** 2).sum(1).mean())))
    return rows, enc_store, vids


def main():
    t0 = time.time()
    seeds = [SEED * 100 + i for i in range(N_SCENE)]
    # ---------- 揺れの大きさごと ----------
    rows = []
    example = None
    for A in AMPS:
        for i, sd in enumerate(seeds):
            rr, enc, vids = run_one(sd, A, BASE["detail"], BASE["grain"], BASE["s"], BASE["R"], with_half=True)
            for x in rr:
                x.update(amp=A, scene=i + 1)
            rows += rr
            if A == 2.0 and i == 0:
                example = (enc, vids)
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "scenes_versions.csv", index=False, float_format="%.4f")
    tri = df[df.version == "止めて撮った"].set_index(["amp", "scene", "codec"])
    df["ratio"] = df.apply(lambda x: x.bytes / tri.loc[(x.amp, x.scene, x.codec), "bytes"], axis=1)
    df["p_ratio"] = df.apply(lambda x: x.p_bytes / tri.loc[(x.amp, x.scene, x.codec), "p_bytes"], axis=1)
    summ = df.groupby(["amp", "codec", "version"], sort=False).agg(
        ratio=("ratio", "mean"), ratio_min=("ratio", "min"), ratio_max=("ratio", "max"), p_ratio=("p_ratio", "mean"),
        rms=("rms", "mean"), rms_vs_tripod=("rms_vs_tripod", "mean"), vec_share=("vec_share", "mean"),
        bytes=("bytes", "mean"), shake_rms=("shake_rms", "mean"), left_rms_sm=("left_rms_sm", "mean"),
        left_rms_fix=("left_rms_fix", "mean"),
        step_rms=("step_rms", "mean")).reset_index()
    summ.round(4).to_csv(RES / "by_shake.csv", index=False)

    # 戻った割合：手持ちで増えた分のうち、直して減った分
    back = []
    for A in AMPS:
        s1 = summ[(summ.amp == A) & (summ.codec == "1画素")].set_index("version")
        inc = s1.loc["手持ち", "ratio"] - 1
        for v in STABS:
            back.append({"amp": A, "version": v, "back_share": (s1.loc["手持ち", "ratio"] - s1.loc[v, "ratio"]) / inc})
    back = pd.DataFrame(back)
    back.round(4).to_csv(RES / "back_share.csv", index=False)

    # ---------- 確かめ：27通り ----------
    grid = []
    for d in GRID_DETAIL:
        for g in GRID_GRAIN:
            for s in GRID_S:
                rs = []
                for j in range(GRID_SCENE):
                    rr, _, _ = run_one(SEED * 1000 + j, GRID_AMP, d, g, s, BASE["R"])
                    b = {x["version"]: x for x in rr}
                    rs.append([b[v]["bytes"] / b["止めて撮った"]["bytes"] for v in VERS[1:]] +
                              [b["止めて撮った"]["rms"], b["手持ち"]["rms"]])
                m = np.mean(rs, 0)
                grid.append({"detail": d, "grain": g, "s": s, "ratio_shaky": m[0], "ratio_stab_smooth": m[1],
                             "ratio_stab_fix": m[2], "ratio_stab_true": m[3], "rms_tripod": m[4], "rms_shaky": m[5],
                             "back_smooth": (m[0] - m[1]) / (m[0] - 1), "back_fix": (m[0] - m[2]) / (m[0] - 1),
                             "back_true": (m[0] - m[3]) / (m[0] - 1)})
    grid = pd.DataFrame(grid)
    grid.round(4).to_csv(RES / "grid.csv", index=False)

    # ---------- まとめ ----------
    def pick(A, codec, v, col):
        return r(summ[(summ.amp == A) & (summ.codec == codec) & (summ.version == v)][col].iloc[0], 4)

    base = {v: {c: pick(2.0, "1画素", v, c) for c in ["ratio", "ratio_min", "ratio_max", "p_ratio", "rms",
                                                     "rms_vs_tripod", "vec_share", "bytes"]} for v in VERS}
    main_json = {
        "settings": {"frames": T, "size": [H, W], "margin": M, "rho": RHO, "amps": AMPS, "scenes": N_SCENE,
                     "base": BASE, "grid_amp": GRID_AMP, "grid_scenes": GRID_SCENE},
        "base_amp2": base,
        "base_amp2_shake": {"shake_rms": pick(2.0, "1画素", "手持ち", "shake_rms"),
                            "step_rms": pick(2.0, "1画素", "手持ち", "step_rms"),
                            "left_rms_smooth": pick(2.0, "1画素", "手持ち", "left_rms_sm"),
                            "left_rms_fix": pick(2.0, "1画素", "手持ち", "left_rms_fix")},
        "left_rms_by_amp": {str(A): {"smooth": pick(A, "1画素", "手持ち", "left_rms_sm"),
                                     "fix": pick(A, "1画素", "手持ち", "left_rms_fix"),
                                     "shake": pick(A, "1画素", "手持ち", "shake_rms")} for A in AMPS},
        "halfpel_amp2": {v: {c: pick(2.0, "半画素", v, c) for c in ["ratio", "rms", "bytes"]}
                         for v in ["止めて撮った", "手持ち"]},
        "halfpel_tripod_vs_int_tripod": r(pick(2.0, "半画素", "止めて撮った", "bytes") /
                                          pick(2.0, "1画素", "止めて撮った", "bytes"), 4),
        "by_amp": {str(A): {v: pick(A, "1画素", v, "ratio") for v in VERS} |
                   {"半画素の手持ち": pick(A, "半画素", "手持ち", "ratio")} for A in AMPS},
        "back_share": {str(A): {v: r(back[(back.amp == A) & (back.version == v)].back_share.iloc[0], 4)
                                for v in STABS} for A in AMPS},
        "grid": {"n": len(grid),
                 "ratio_shaky": [r(grid.ratio_shaky.min(), 3), r(grid.ratio_shaky.max(), 3)],
                 "ratio_stab_smooth": [r(grid.ratio_stab_smooth.min(), 3), r(grid.ratio_stab_smooth.max(), 3)],
                 "ratio_stab_fix": [r(grid.ratio_stab_fix.min(), 3), r(grid.ratio_stab_fix.max(), 3)],
                 "ratio_stab_true": [r(grid.ratio_stab_true.min(), 3), r(grid.ratio_stab_true.max(), 3)],
                 "back_true": [r(grid.back_true.min(), 3), r(grid.back_true.max(), 3)],
                 "back_smooth": [r(grid.back_smooth.min(), 3), r(grid.back_smooth.max(), 3)],
                 "back_fix": [r(grid.back_fix.min(), 3), r(grid.back_fix.max(), 3)],
                 "n_order_kept": int(((grid.ratio_shaky > grid.ratio_stab_smooth) & (grid.ratio_stab_smooth > grid.ratio_stab_fix)
                                      & (grid.ratio_stab_fix > grid.ratio_stab_true)).sum()),
                 "n_stab_true_below_1": int((grid.ratio_stab_true < 1).sum()),
                 "n_stab_fix_below_1": int((grid.ratio_stab_fix < 1).sum()),
                 "by_grain": {str(g): {c: [r(grid[grid.grain == g][c].min(), 3), r(grid[grid.grain == g][c].max(), 3)]
                                       for c in ["ratio_shaky", "ratio_stab_smooth", "ratio_stab_fix", "ratio_stab_true"]}
                              for g in GRID_GRAIN},
                 "max_shaky_row": grid.loc[grid.ratio_shaky.idxmax(), ["detail", "grain", "s"]].to_dict(),
                 "min_shaky_row": grid.loc[grid.ratio_shaky.idxmin(), ["detail", "grain", "s"]].to_dict()},
    }
    with open(RES / "a1422_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # ---------- 図1：揺れの大きさごとの大きさの比 ----------
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    labs = [("手持ち", "1画素", ORANGE, "手持ち"), ("手持ち", "半画素", LIGHT, "手持ち（半画素まで探す圧縮）"),
            ("直した（ゆっくりした動きは残す）", "1画素", GREEN, "直した（ゆっくりした動きは残す）"),
            ("直した（位置を止める）", "1画素", GRAY, "直した（位置を止める）"),
            ("直した（本当の揺れで）", "1画素", BLUE, "直した（本当の揺れで）")]
    wdt = 0.16
    for k, (v, c, col, lab) in enumerate(labs):
        ys = [pick(A, c, v, "ratio") for A in AMPS]
        xs = np.arange(len(AMPS)) + (k - 2) * wdt
        ax.bar(xs, ys, wdt, color=col, label=lab)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.03, f"{round(y, 4):g}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.axhline(1, color=INK, lw=0.8, ls="--", label="止めて撮った＝1")
    ax.set_xticks(range(len(AMPS)))
    ax.set_xticklabels([f"揺れ {A}画素" for A in AMPS])
    ax.set_ylabel("止めて撮った動画を1とした大きさ")
    ax.set_ylim(0, summ.ratio.max() * 1.45)
    ax.set_title(f"揺れの大きさごとの動画の大きさ（場面{N_SCENE}本の平均、同じ丸めの刻み）")
    ax.legend(fontsize=8, loc="upper left", ncol=2, frameon=False)
    save(fig, "a1422_ratio_by_shake.png", SRC)

    # ---------- 図2：コマごとのビット ----------
    enc, vids = example
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    cols = dict(zip(VERS, [INK, ORANGE, GREEN, GRAY, BLUE]))
    for v in VERS:
        ax.plot(np.arange(2, T + 1), enc[v]["frame_bits"][1:] / 8, marker="o", ms=3, color=cols[v], label=v)
    ax.set_xlabel("コマ（1コマ目は全体を持つコマなので除く）")
    ax.set_ylabel("1コマの大きさ（バイト）")
    ax.set_ylim(0, None)
    ax.set_title("場面1・揺れ2画素：コマごとの大きさ")
    ax.set_xticks(range(2, T + 1, 2))
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax = axes[1]
    im = np.hstack([vids["止めて撮った"][10], np.full((H, 3), 255), vids["手持ち"][10] - vids["手持ち"][9] + 128])
    ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("左：11コマ目　右：手持ちの前のコマとの差", fontsize=10)
    save(fig, "a1422_frame_bits.png", SRC, y=-0.2)

    # ---------- 図3：27通り ----------
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    order = grid.sort_values("ratio_shaky").reset_index(drop=True)
    x = np.arange(len(order))
    ax.scatter(x, order.ratio_shaky, color=ORANGE, s=22, label="手持ち")
    ax.scatter(x, order.ratio_stab_smooth, color=GREEN, s=22, marker="s", label="直した（ゆっくりした動きは残す）")
    ax.scatter(x, order.ratio_stab_fix, color=GRAY, s=22, marker="D", label="直した（位置を止める）")
    ax.scatter(x, order.ratio_stab_true, color=BLUE, s=22, marker="^", label="直した（本当の揺れで）")
    ax.axhline(1, color=INK, lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}/{b:g}/{c:g}" for a, b, c in zip(order.detail, order.grain, order.s)], rotation=90, fontsize=6.5)
    ax.set_xlabel("置き方（細かさ/粒の強さ/丸めの刻み）。手持ちの比の小さい順")
    ax.set_ylabel("止めて撮った動画を1とした大きさ")
    ax.set_ylim(0, order.ratio_shaky.max() * 1.1)
    ax.set_title("置き方27通り（揺れ2画素、各1場面）")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1422_grid.png", SRC, y=-0.12)

    sec = round(time.time() - t0, 1)
    print("run_sec", sec)


if __name__ == "__main__":
    main()
