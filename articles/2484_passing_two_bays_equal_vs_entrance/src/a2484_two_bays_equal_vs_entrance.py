"""2484 すれ違える場所を2か所置くとき、等間隔に置くのと入口に寄せるのとで、待ち時間は何秒違うのか？（狭い通路）

企画141の共通の場（場の種2481）の乱数をそのまま使う。120m・1時間20往復・先に待ち始めた方が先のまま、
すれ違える場所2か所を 等間隔（40・80m）と 入口に寄せる（20・40m）に置き、1回あたりの待ち時間の平均の差（秒）を数える。
確かめ：ほかの置き方（30・60m、60・90m、奥に寄せる80・100m）、2か所の組を10mおきに全部（10〜110m の55組）、
40往復、場の種を変える（make_field(seed=248401〜248405)）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2484×100+k）。
"""
import json
import time
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, field_check, FIELD_EXPECTED, q_inv, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS)

NO = 2484
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の倉庫の狭い通路、共通の場（120m・30日、乱数 seed 2481）"
EQUAL, ENTRANCE = (40, 80), (20, 40)
OTHERS = [((30, 60), "30・60m"), ((60, 90), "60・90m"), ((80, 100), "奥に寄せる80・100m")]


def stats(r, bays, label, trips=20):
    w = r["wait"].astype(float); g = r["dir"] == 1
    return {"variant": label, "trips_per_h": trips, "bay1_m": bays[0], "bay2_m": bays[1],
            "mean_wait": float(w.mean()), "mean_wait_go": float(w[g].mean()), "mean_wait_back": float(w[~g].mean()),
            "share_waited": float((w > 0).mean()), "q90": float(q_inv(w, 0.9)), "max_wait": int(w.max()),
            "wait_day_min": float(w.sum() / DAYS / 60)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 主な比べ・ほかの置き方（20・40往復） ----
    layouts = [(EQUAL, "等間隔40・80m"), (ENTRANCE, "入口に寄せる20・40m")] + OTHERS
    rows = []
    for tr in (20, 40):
        for b, lab in layouts:
            rows.append(stats(run(F, tr, bays=b), b, lab, tr))
    none20 = float(run(F, 20)["wait"].mean()); none40 = float(run(F, 40)["wait"].mean())
    get = {(x["trips_per_h"], x["variant"]): x for x in rows}

    def diff(tr):
        e = get[(tr, "等間隔40・80m")]; n = get[(tr, "入口に寄せる20・40m")]
        return {"trips_per_h": tr, "equal_mean": e["mean_wait"], "entrance_mean": n["mean_wait"],
                "diff_entrance_minus_equal_sec": n["mean_wait"] - e["mean_wait"],
                "ratio_entrance_over_equal": n["mean_wait"] / e["mean_wait"],
                "diff_go": n["mean_wait_go"] - e["mean_wait_go"], "diff_back": n["mean_wait_back"] - e["mean_wait_back"],
                "diff_day_min": n["wait_day_min"] - e["wait_day_min"]}
    out["main"] = diff(20)
    out["trips40"] = diff(40)
    out["none_mean"] = {"trips20": none20, "trips40": none40}
    out["layouts"] = rows
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：2か所の組を10mおきに全部（20往復） ----
    grid = []
    for b in combinations(range(10, 120, 10), 2):
        r = run(F, 20, bays=b)
        grid.append({"bay1_m": b[0], "bay2_m": b[1], "mean_wait": float(r["wait"].mean())})
    gs = sorted(grid, key=lambda x: (x["mean_wait"], x["bay1_m"], x["bay2_m"]))
    eq_rank = 1 + [i for i, x in enumerate(gs) if (x["bay1_m"], x["bay2_m"]) == EQUAL][0]
    en_rank = 1 + [i for i, x in enumerate(gs) if (x["bay1_m"], x["bay2_m"]) == ENTRANCE][0]
    out["grid"] = {"n_pairs": len(grid), "best": gs[0], "worst": gs[-1], "equal_rank": eq_rank, "entrance_rank": en_rank,
                   "best5": gs[:5]}
    print("grid", round(time.time() - t0, 1))

    # ---- 確かめ：場の種 ----
    by_seed = []
    for k in range(1, 6):
        seed = NO * 100 + k
        Fk = make_field(seed=seed)
        e = float(run(Fk, 20, bays=EQUAL)["wait"].mean()); n = float(run(Fk, 20, bays=ENTRANCE)["wait"].mean())
        by_seed.append({"seed": seed, "equal_mean": e, "entrance_mean": n, "diff_entrance_minus_equal_sec": n - e})
    out["by_seed"] = by_seed
    print("seed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "layouts.csv", rows)
    wcsv(RES / "by_seed.csv", by_seed)
    wcsv(DATA / "two_bays_grid_10m.csv", grid)

    # ---- 図1：等間隔 と 入口に寄せる（通路の絵と平均） ----
    fig, axs = plt.subplots(2, 1, figsize=(8.5, 5.2), gridspec_kw={"height_ratios": [1, 1.6]})
    ax = axs[0]
    for yy, b, c, lab in ((1, EQUAL, BLUE, "等間隔（40・80m）"), (0, ENTRANCE, ORANGE, "入口に寄せる（20・40m）")):
        ax.plot([0, 120], [yy, yy], color=GRAY, lw=6, solid_capstyle="butt")
        for x in b:
            ax.plot([x], [yy], "s", color=c, ms=12)
            ax.text(x, yy + 0.28, f"{x}m", ha="center", fontsize=8.5, color=c)
        ax.text(-3, yy, lab, ha="right", va="center", fontsize=9.5)
    ax.text(0, -0.55, "入口（0m）", ha="center", fontsize=8.5); ax.text(120, -0.55, "奥（120m）", ha="center", fontsize=8.5)
    ax.set_xlim(-45, 125); ax.set_ylim(-0.9, 1.6); ax.axis("off")
    ax = axs[1]
    x = np.arange(3); wd = 0.36
    e = get[(20, "等間隔40・80m")]; n = get[(20, "入口に寄せる20・40m")]
    ve = [e["mean_wait"], e["mean_wait_go"], e["mean_wait_back"]]; vn = [n["mean_wait"], n["mean_wait_go"], n["mean_wait_back"]]
    ax.bar(x - wd / 2, ve, wd, color=BLUE, label="等間隔（40・80m）")
    ax.bar(x + wd / 2, vn, wd, color=ORANGE, label="入口に寄せる（20・40m）")
    for xi, v in list(zip(x - wd / 2, ve)) + list(zip(x + wd / 2, vn)):
        ax.text(xi, v + 0.2, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["全部", "行き", "帰り"])
    ax.set_ylim(0, max(vn + ve) * 1.25); ax.set_ylabel("待ち時間の平均（秒）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(f"入口に寄せると、等間隔より{out['main']['diff_entrance_minus_equal_sec']:.3f}秒長い（1時間20往復）", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_equal_vs_entrance.png", SRC)

    # ---- 図2：10mおきの全部の組 ----
    px = list(range(10, 110, 10)); py = list(range(20, 120, 10))   # 入口に近いほう 10〜100m、奥に近いほう 20〜110m
    M = np.full((len(py), len(px)), np.nan)
    for x in grid:
        M[py.index(x["bay2_m"]), px.index(x["bay1_m"])] = x["mean_wait"]
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(M, origin="lower", cmap="Blues", vmin=np.nanmin(M), vmax=np.nanmax(M))
    for i in range(len(py)):
        for j in range(len(px)):
            if not np.isnan(M[i, j]):
                v = M[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if v > np.nanmin(M) + 0.6 * (np.nanmax(M) - np.nanmin(M)) else INK)
    for b, c in ((EQUAL, BLUE), (ENTRANCE, ORANGE)):
        ax.add_patch(plt.Rectangle((px.index(b[0]) - 0.5, py.index(b[1]) - 0.5), 1, 1, fill=False, ec=ORANGE if c == ORANGE else INK, lw=2))
    ax.set_xticks(range(len(px))); ax.set_xticklabels(px, fontsize=8.5)
    ax.set_yticks(range(len(py))); ax.set_yticklabels(py, fontsize=8.5)
    ax.set_xlabel("入口に近いほうの位置（m）"); ax.set_ylabel("奥に近いほうの位置（m）")
    ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("待ち時間の平均（秒）")
    ax.set_title("2か所の組ごとの待ち時間の平均（黒枠＝等間隔、橙枠＝入口に寄せる）", fontsize=11)
    save(fig, f"a{NO}_grid_10m.png", SRC + "。1時間20往復、10mおきの55組")

    # ---- 図3：置き方の比べ（20・40往復） ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, tr in ((axs[0], 20), (axs[1], 40)):
        rr = [get[(tr, lab)] for _, lab in layouts]
        labs = [x["variant"] for x in rr]; vals = [x["mean_wait"] for x in rr]
        yy = np.arange(len(rr))[::-1]
        ax.barh(yy, vals, color=[BLUE, ORANGE] + [GRAY] * (len(rr) - 2))
        for y, v in zip(yy, vals):
            ax.text(v + max(vals) * 0.02, y, f"{v:.3f}", va="center", fontsize=8.5)
        ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=9)
        ax.set_xlim(0, max(vals) * 1.25); ax.set_xlabel("待ち時間の平均（秒）")
        ax.set_title(f"1時間{tr}往復", fontsize=11)
    fig.suptitle("端に寄せた置き方ほど長く、等間隔がいちばん短かった", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_layouts.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
