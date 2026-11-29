"""1423 前のコマの中で似た所を探す広さを2倍、4倍と広げると、大きさはどれだけ減り、
減り方は何回目の広げから小さくなるのか？（架空のデータ）

作成者が式と乱数で作った架空の動画（なめらかな波を重ねた絵を、決まった速さで横切るように写す＋動く円、粒あり）を、
作成者が置いた簡単な圧縮の模型で縮める。前のコマの中で似た所を探す広さ R（上下左右に何画素まで探すか）を
1・2・4・8・16・32画素と2倍ずつ広げ、大きさ・元との画素の差・比べる候補の数を数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1423_codec import Scene, encode

SEED = 1423
SRC = "架空の動画と作成者が置いた簡単な圧縮の模型（作成者が式と乱数で作成、seed 1423）"
T, H, W = 16, 64, 64
RS = [1, 2, 4, 8, 16, 32]
BASE = {"detail": 1.0, "grain": 1.0, "s": 4.0}
# 動画の種類：画面全体が流れる速さ（1コマあたりの画素）と、円の速さ
KINDS = {"ゆっくり流れる（1.5画素）": (1.5, 0.5), "ふつうに流れる（5画素）": (5.0, 2.0),
         "速く流れる（12画素）": (12.0, 4.0), "背景はゆっくり・円が速い": (1.0, 9.0)}
N_SCENE = 3
SPEEDS = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]   # 速さを細かく変えた確かめ（真横に流れる）
RS_SWEEP = [1, 2, 4, 8, 16, 32]
GRID_GRAIN = [0.0, 1.0, 3.0]
GRID_S = [2.0, 4.0, 8.0]
GRID_KIND = "ふつうに流れる（5画素）"
SMALL = 0.02  # 「減り方が小さい」とみなす線：1回広げて減った量が、広げる前の大きさの2%未満
GRID_RS = [1, 2, 4, 8, 16]


def r(x, d=4):
    return round(float(x), d)


def make_video(seed, pan, disc_speed, detail, grain, angle=None):
    rng = np.random.default_rng(seed)
    sc = Scene(rng, detail=detail)
    th = rng.uniform(0, 2 * np.pi)
    if angle is not None:
        th = angle
    vx, vy = pan * np.cos(th), pan * np.sin(th)
    for _ in range(2):
        a = rng.uniform(0, 2 * np.pi)
        # 円は画面の座標で動く（背景の流れに足す）
        sc.add_disc(rng.uniform(16, 48), rng.uniform(16, 48), disc_speed * np.cos(a) + vx, disc_speed * np.sin(a) + vy,
                    rng.uniform(6, 9), rng.uniform(200, 240))
    fr = []
    for t in range(T):
        img = sc.render(t, vx * t, vy * t, H, W)
        if grain > 0:
            img = img + rng.normal(0, grain, img.shape)
        fr.append(np.clip(np.round(img), 0, 255))
    return np.array(fr)


def sweep(frames, s, rs):
    out = []
    for R in rs:
        o = encode(frames, s, R=R, return_detail=True)
        pb = o["frame_bits"][1:].sum() / 8
        out.append({"R": R, "bytes": o["bytes"], "p_bytes": pb, "rms": o["rms"],
                    "vec_share": o["vec_bits"] / (pb * 8), "cands": (2 * R + 1) ** 2})
    return out


def knee(sizes, rs):
    """それより先の広げがどれも SMALL 未満の減りになる、最初の広げ（何回目か＝1が R1→R2）と、そのときの広げる前の R
    （探す広さがこの R に届けば、その先は広げても SMALL 未満しか減らない）。
    合わせて、いちばん大きく減った広げ（何回目か、広げたあとの R、減った割合）を返す"""
    dec = [(sizes[k - 1] - sizes[k]) / sizes[k - 1] for k in range(1, len(rs))]
    big = [k + 1 for k, d in enumerate(dec) if d >= SMALL]
    settle = (big[-1] + 1) if big else 1
    kb = int(np.argmax(dec))
    # 「1回広げて2%未満しか減らなかったら、そこで止める」決め方で止まる広さと、そのときの大きさ（いちばん小さい大きさとの比）
    first_small = next((k for k, d in enumerate(dec) if d < SMALL), None)
    stop_i = first_small if first_small is not None else len(rs) - 1
    return {"stop_R": rs[stop_i], "stop_vs_best": sizes[stop_i] / min(sizes),"settle_step": settle if settle <= len(dec) else None,
            "settle_R": rs[settle - 1],
            "big_step": kb + 1, "big_R": rs[kb + 1], "big_drop": dec[kb], "n_big": len(big)}


def main():
    t0 = time.time()
    rows = []
    for kname, (pan, ds) in KINDS.items():
        for i in range(N_SCENE):
            fr = make_video(SEED * 100 + i, pan, ds, BASE["detail"], BASE["grain"])
            for x in sweep(fr, BASE["s"], RS):
                x.update(kind=kname, scene=i + 1)
                rows.append(x)
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "videos_by_range.csv", index=False, float_format="%.4f")
    summ = df.groupby(["kind", "R"], sort=False).agg(bytes=("bytes", "mean"), p_bytes=("p_bytes", "mean"),
                                                     rms=("rms", "mean"), vec_share=("vec_share", "mean"),
                                                     cands=("cands", "first")).reset_index()
    out_kinds = {}
    for kname in KINDS:
        sub = summ[summ.kind == kname].reset_index(drop=True)
        b = sub.bytes.values
        dec = [np.nan] + [(b[k - 1] - b[k]) / b[k - 1] for k in range(1, len(b))]
        summ.loc[summ.kind == kname, "drop_from_prev"] = dec
        summ.loc[summ.kind == kname, "ratio_to_R1"] = b / b[0]
        kk = knee(b, RS)
        best = int(sub.R[np.argmin(b)])
        out_kinds[kname] = {"bytes_by_R": {str(R): r(v, 1) for R, v in zip(RS, b)},
                            "ratio_to_R1": {str(R): r(v / b[0]) for R, v in zip(RS, b)},
                            "drop_from_prev": {str(R): r(v) for R, v in zip(RS[1:], dec[1:])},
                            "rms_by_R": {str(R): r(v) for R, v in zip(RS, sub.rms)},
                            "settle_step": kk["settle_step"], "settle_R": kk["settle_R"], "big_step": kk["big_step"],
                            "big_R": kk["big_R"], "big_drop": r(kk["big_drop"]), "n_steps_over_2pct": kk["n_big"],
                            "best_R": best, "stop_R": kk["stop_R"], "stop_vs_best": r(kk["stop_vs_best"]),
                            "R32_vs_best": r(b[-1] / b.min()),
                            "share_of_total_drop_by_R8": r((b[0] - b[RS.index(8)]) / (b[0] - b.min()))}
    summ.round(4).to_csv(RES / "by_kind_range.csv", index=False)

    # ---------- 速さを細かく変えた確かめ ----------
    sw = []
    for sp in SPEEDS:
        for i in range(1):
            fr = make_video(SEED * 1000 + i, sp, 0.0, BASE["detail"], BASE["grain"], angle=0.0)
            for x in sweep(fr, BASE["s"], RS_SWEEP):
                x.update(speed=sp, scene=i + 1)
                sw.append(x)
    sw = pd.DataFrame(sw).groupby(["speed", "R"]).agg(bytes=("bytes", "mean"), rms=("rms", "mean")).reset_index()
    kn = []
    for sp in SPEEDS:
        b = sw[sw.speed == sp].bytes.values
        kk = knee(b, RS_SWEEP)
        kn.append({"speed": sp, "stop_R": kk["stop_R"], "stop_vs_best": kk["stop_vs_best"], "settle_step": kk["settle_step"], "settle_R": kk["settle_R"], "big_R": kk["big_R"],
                   "big_drop": kk["big_drop"], "best_R": int(RS_SWEEP[int(np.argmin(b))]),
                   "ratio_R1_to_best": b.min() / b[0], "ratio_R32_to_best": b[-1] / b.min()})
    kn = pd.DataFrame(kn)
    sw.round(4).to_csv(RES / "speed_sweep.csv", index=False)
    kn.round(4).to_csv(RES / "speed_knee.csv", index=False)

    # ---------- 置き方を変えた確かめ（ふつうに流れる動画） ----------
    grid = []
    pan, ds = KINDS[GRID_KIND]
    for d in [0.7, 1.0, 1.4]:
        for g in GRID_GRAIN:
            for s in GRID_S:
                fr = make_video(SEED * 10000, pan, ds, d, g)
                res = sweep(fr, s, GRID_RS)
                b = np.array([x["bytes"] for x in res])
                kk = knee(b, GRID_RS)
                grid.append({"detail": d, "grain": g, "s": s, "stop_R": kk["stop_R"], "stop_vs_best": kk["stop_vs_best"],
                             "settle_R": kk["settle_R"], "big_R": kk["big_R"],
                             "big_drop": kk["big_drop"],
                             "best_R": GRID_RS[int(np.argmin(b))], "ratio_R1_to_best": b.min() / b[0],
                             "ratio_R16_to_best": b[-1] / b.min(),
                             "drop_R4_to_R8": (b[2] - b[3]) / b[2], "drop_R8_to_R16": (b[3] - b[4]) / b[3]})
    grid = pd.DataFrame(grid)
    grid.round(4).to_csv(RES / "grid.csv", index=False)

    main_json = {
        "settings": {"frames": T, "size": [H, W], "Rs": RS, "kinds": {k: {"pan": v[0], "disc": v[1]} for k, v in KINDS.items()},
                     "scenes": N_SCENE, "base": BASE, "small_drop_line": SMALL, "speeds": SPEEDS,
                     "grid_kind": GRID_KIND},
        "candidates_by_R": {str(R): (2 * R + 1) ** 2 for R in RS},
        "kinds": out_kinds,
        "speed_knee": {str(x.speed): {"settle_step": None if pd.isna(x.settle_step) else int(x.settle_step),
                                      "settle_R": None if pd.isna(x.settle_R) else int(x.settle_R),
                                      "big_R": int(x.big_R), "big_drop": r(x.big_drop),
                                      "stop_R": int(x.stop_R), "stop_vs_best": r(x.stop_vs_best),
                                      "best_R": int(x.best_R), "ratio_R1_to_best": r(x.ratio_R1_to_best),
                                      "ratio_R32_to_best": r(x.ratio_R32_to_best)} for x in kn.itertuples()},
        "grid": {"n": len(grid), "Rs": GRID_RS,
                 "settle_R_counts": {str(int(k)): int(v) for k, v in grid.settle_R.value_counts().sort_index().items()},
                 "big_R_counts": {str(int(k)): int(v) for k, v in grid.big_R.value_counts().sort_index().items()},
                 "big_drop": [r(grid.big_drop.min()), r(grid.big_drop.max())],
                 "stop_R_counts": {str(int(k)): int(v) for k, v in grid.stop_R.value_counts().sort_index().items()},
                 "stop_vs_best": [r(grid.stop_vs_best.min()), r(grid.stop_vs_best.max())],
                 "best_R_counts": {str(int(k)): int(v) for k, v in grid.best_R.value_counts().sort_index().items()},
                 "ratio_R1_to_best": [r(grid.ratio_R1_to_best.min()), r(grid.ratio_R1_to_best.max())],
                 "ratio_R16_to_best": [r(grid.ratio_R16_to_best.min()), r(grid.ratio_R16_to_best.max())],
                 "drop_R4_to_R8": [r(grid.drop_R4_to_R8.min()), r(grid.drop_R4_to_R8.max())],
                 "drop_R8_to_R16": [r(grid.drop_R8_to_R16.min()), r(grid.drop_R8_to_R16.max())]},
    }
    with open(RES / "a1423_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # ---------- 図1：広さごとの大きさ ----------
    cols = dict(zip(KINDS, [BLUE, GREEN, ORANGE, INK]))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for kname in KINDS:
        sub = summ[summ.kind == kname]
        ax.plot(range(len(RS)), sub.ratio_to_R1, marker="o", color=cols[kname], label=kname)
        kr = out_kinds[kname]["settle_R"]
        if kr is not None:
            j = RS.index(kr)
            ax.scatter([j], [sub.ratio_to_R1.values[j]], s=120, facecolors="none", edgecolors=cols[kname], lw=1.5)
    ax.set_xticks(range(len(RS)))
    ax.set_xticklabels([f"{R}画素\n（候補{(2 * R + 1) ** 2:,}）" for R in RS], fontsize=9)
    ax.set_xlabel("前のコマの中で探す広さ（上下左右に何画素まで）")
    ax.set_ylabel("探す広さ1画素のときを1とした大きさ")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"探す広さを2倍ずつ広げたときの大きさ（各{N_SCENE}本の平均）")
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    ax.text(len(RS) - 1, 1.03, "○：ここから先は、1回広げても2%未満しか減らない", fontsize=8, ha="right")
    save(fig, "a1423_size_by_range.png", SRC)

    # ---------- 図2：1回広げるごとに減った割合 ----------
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    wdt = 0.2
    for k, kname in enumerate(KINDS):
        sub = summ[summ.kind == kname]
        vals = sub.drop_from_prev.values[1:] * 100
        xs = np.arange(len(RS) - 1) + (k - 1.5) * wdt
        ax.bar(xs, vals, wdt, color=cols[kname], label=kname)
    ax.axhline(SMALL * 100, color=GRAY, lw=0.8, ls="--")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(len(RS) - 1))
    ax.set_xticklabels([f"{a}→{b}画素" for a, b in zip(RS[:-1], RS[1:])])
    ax.set_ylabel("広げる前の大きさから減った割合（%）")
    ax.set_title("1回広げるごとに減った割合（破線は2%）")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "a1423_drop_per_step.png", SRC)

    # ---------- 図3：速さと、減り方が小さくなる広さ ----------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    ax = axes[0]
    for sp, col in zip([1.0, 3.0, 8.0, 20.0], [BLUE, GREEN, ORANGE, INK]):
        b = sw[sw.speed == sp].bytes.values
        ax.plot(range(len(RS_SWEEP)), b / b[0], marker="o", color=col, label=f"流れる速さ {sp:g}画素")
    ax.set_xticks(range(len(RS_SWEEP)))
    ax.set_xticklabels([str(R) for R in RS_SWEEP])
    ax.set_xlabel("探す広さ（画素）")
    ax.set_ylabel("広さ1画素を1とした大きさ")
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title("真横に流れる速さごと（各1本）", fontsize=11)
    ax = axes[1]
    ys = [np.nan if pd.isna(v) else v for v in kn.settle_R]
    ax.plot(kn.speed, ys, marker="o", color=ORANGE, label="ここから先は2%未満しか減らない広さ")
    ax.plot(kn.speed, kn.best_R, marker="s", color=BLUE, ls="--", label="いちばん小さくなった広さ")
    ax.set_yscale("log", base=2)
    ax.set_yticks(RS_SWEEP)
    ax.set_yticklabels([str(R) for R in RS_SWEEP])
    ax.set_xlabel("画面全体が流れる速さ（1コマあたりの画素）")
    ax.set_ylabel("探す広さ（画素）")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("速さと、減り方が小さくなる広さ", fontsize=11)
    save(fig, "a1423_speed_knee.png", SRC)
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
