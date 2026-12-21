"""2602 先に250mに置いた売り場に対し、あとから置く側はどこに置けば取り分がいちばん大きく、何%取れるのか？
（置く場所の取り合い）

企画151の共通の場（場の種2601）の一様の客 x をそのまま使う。先に250m、あとから置く側を1,001か所全部で数える
（response_line）。確かめ：先の位置を100〜500m に動かす、置ける所を10mおきにする、場を作り直す
（make_field(seed=260201〜260205)）。この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2602×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shares_line, response_line, best_response_line, field_check, FIELD_EXPECTED, SPOTS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2602
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空のまっすぐな通り1,000m・客10,000人（共通の場、乱数 seed 2601）"
SP10 = np.arange(0, 1001, 10, dtype=float)


def reply(x, L, spots=SPOTS):
    p, s = best_response_line(x, [L], spots=spots)
    lead = shares_line(x, [L, p])["share"][0]
    # 式（客が一様に連続でいるとき）：広い側のすぐ隣（1m 横）に置き、隣との真ん中より向こうの客を取る
    if L < 500:
        fp, fs = L + 1, (1000 - (L + 0.5)) / 1000
    elif L > 500:
        fp, fs = L - 1, (L - 0.5) / 1000
    else:
        fp, fs = L, 0.5
    return {"leader": float(L), "best_pos": p, "best_share": s, "leader_share": float(lead),
            "formula_pos": float(fp), "formula_share": float(fs)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    x = F["x"]
    xs = np.sort(x)

    # ---- 主な比べ：先に250m ----
    val = response_line(xs, [250])
    main = reply(x, 250)
    main["share_at"] = {str(k): float(val[k]) for k in (0, 200, 240, 245, 249, 250, 251, 252, 255, 260, 300, 500, 503, 750, 1000)}
    main["leader_share_at"] = {k: float(shares_line(x, [250, float(k)])["share"][0]) for k in main["share_at"]}
    main["left_best"] = {"pos": float(np.argmax(val[:250])), "share": float(val[:250].max())}
    main["n_spots_above_70pct"] = int((val >= 0.70).sum())
    out["main"] = main
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：先の位置を100〜500m ----
    by_leader = [reply(x, L) for L in range(100, 501, 50)]
    out["by_leader"] = by_leader
    # ---- 確かめ2：置ける所を10mおき ----
    out["spots_10m"] = reply(x, 250, spots=SP10)
    # ---- 確かめ3：場を作り直す ----
    by_seed = []
    for k in range(1, 6):
        seed = NO * 100 + k
        r = reply(make_field(seed=seed)["x"], 250)
        r["seed"] = seed
        by_seed.append(r)
    out["by_seed"] = by_seed
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_leader.csv", "w", encoding="utf-8") as f:
        f.write("leader,best_pos,best_share_pct,leader_share_pct,formula_pos,formula_share_pct\n")
        for r in by_leader:
            f.write(f"{r['leader']:.0f},{r['best_pos']:.0f},{r['best_share']*100:.4f},{r['leader_share']*100:.4f},"
                    f"{r['formula_pos']:.0f},{r['formula_share']*100:.4f}\n")
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("variant,best_pos,best_share_pct,leader_share_pct\n")
        f.write(f"共通の場（1mおき）,{main['best_pos']:.0f},{main['best_share']*100:.4f},{main['leader_share']*100:.4f}\n")
        r = out["spots_10m"]
        f.write(f"置ける所10mおき,{r['best_pos']:.0f},{r['best_share']*100:.4f},{r['leader_share']*100:.4f}\n")
        for r in by_seed:
            f.write(f"場の種{r['seed']},{r['best_pos']:.0f},{r['best_share']*100:.4f},{r['leader_share']*100:.4f}\n")
    with open(DATA / "share_by_spot_leader250.csv", "w", encoding="utf-8") as f:
        f.write("spot,share_pct\n")
        for c, v in zip(SPOTS, val):
            f.write(f"{c:.0f},{v*100:.2f}\n")

    # ---- 図1：あとから置く位置ごとの取り分 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(SPOTS, val * 100, color=BLUE, lw=1.4, label="置いた客10,000人")
    cf = np.where(SPOTS < 250, (SPOTS + 250) / 2 / 10, np.where(SPOTS > 250, (1000 - (SPOTS + 250) / 2) / 10, 50))
    ax.plot(SPOTS, cf, color=GRAY, lw=0.9, ls="--", label="式（客が一様に連続でいるとき）")
    ax.axvline(250, color=ORANGE, lw=1)
    ax.text(245, 5, "先に置いた\n売り場 250m", ha="right", va="bottom", fontsize=9, color=ORANGE)
    ax.plot([main["best_pos"]], [main["best_share"] * 100], "o", color=INK, ms=5)
    ax.annotate(f"{main['best_pos']:.0f}m で{main['best_share']*100:.2f}%", (main["best_pos"], main["best_share"] * 100),
                xytext=(380, 82), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    ax.set_xlim(0, 1000); ax.set_ylim(0, 90)
    ax.set_xlabel("あとから置く売り場の位置（m）"); ax.set_ylabel("あとから置く側の取り分（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("広い側（右）のすぐ隣に置くと取り分がいちばん大きい")
    save(fig, f"a{NO}_share_by_spot.png", SRC)

    # ---- 図2：250m のまわりを拡大 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    sl = slice(230, 271)
    ax.plot(SPOTS[sl], val[sl] * 100, "o-", color=BLUE, ms=3.5, lw=1)
    ax.axvline(250, color=ORANGE, lw=1)
    for k in (249, 250, 251):
        ax.text(k + (-0.6 if k == 249 else 0.6), val[k] * 100 + (3 if k != 249 else -3), f"{k}m\n{val[k]*100:.2f}%",
                ha="right" if k == 249 else "left", va="bottom" if k != 249 else "top", fontsize=8.5)
    ax.set_xlim(229, 271); ax.set_ylim(0, 90)
    ax.set_xlabel("あとから置く売り場の位置（m）"); ax.set_ylabel("あとから置く側の取り分（%）")
    ax.set_title(f"1m 違うだけで、取り分は{val[249]*100:.2f}%・{val[250]*100:.2f}%・{val[251]*100:.2f}% と跳ぶ")
    save(fig, f"a{NO}_zoom_250.png", SRC + "。250m に重ねると半々の決まりで等分")

    # ---- 図3：先の位置を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    Ls = [r["leader"] for r in by_leader]
    ax.plot(Ls, [r["best_share"] * 100 for r in by_leader], "o-", color=BLUE, label="あとから置く側（置いた客）")
    ax.plot(Ls, [r["formula_share"] * 100 for r in by_leader], "--", color=GRAY, label="あとから置く側（式）")
    ax.plot(Ls, [r["leader_share"] * 100 for r in by_leader], "s-", color=ORANGE, label="先に置いた側（置いた客）")
    for r in by_leader:
        ax.text(r["leader"], r["best_share"] * 100 + 2, f"{r['best_pos']:.0f}m", ha="center", va="bottom", fontsize=8, color=BLUE)
    ax.set_xlabel("先に置いた売り場の位置（m）"); ax.set_ylabel("取り分（%）")
    ax.set_ylim(0, 115); ax.set_xlim(80, 530)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("先の位置が真ん中に近いほど、あとから置く側の取り分は50%に近づく")
    save(fig, f"a{NO}_by_leader.png", SRC + "。青の数字はあとから置く側のいちばん良い位置")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
