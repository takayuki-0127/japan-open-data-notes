"""2527 2段の組で1段めと2段めを入れかえても全体の比は同じなのに、途中の軸の回る速さは何倍違うのか？（歯車）

企画144の共通の場（場の種2517）。2段の組を、どれとどれを組むかまで区別して数える（58,140通り、段の順は区別しない）。
そのうち 1:3.7 の±1% に入る組（204通り）で、途中の軸の回る速さ＝入る軸の速さ÷1段めの比。
1段めと2段めを入れかえると、途中の軸の速さは 入る軸÷r1 と 入る軸÷r2 になる。
入れかえの倍率＝大きい方の段の比÷小さい方の段の比（式どおり。全体の比 r1×r2 は入れかえても同じ）。
例：2519 のいちばん近い組（14→32、21→34）。入る軸1分あたり1,000回転のときの途中の軸の回転。
確かめ：2段とも速さが落ちる組全部、手持ちを作り直す5通り（make_field(seed=252701〜252705)）。場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, make_field, trains, paired_trains, dev, field_check, q_inv, FIELD_EXPECTED, TARGET,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2527）。企画144の共通の場（乱数 seed 2517）の手持ち"
TOL = 0.01
IN_RPM = 1000.0


def stats(f):
    return {"n": int(len(f)), "mean": float(f.mean()), "q10": float(q_inv(f, 0.1)), "q50": float(q_inv(f, 0.5)),
            "q90": float(q_inv(f, 0.9)), "max": float(f.max()), "min": float(f.min())}


def factor_of(P):
    r1, r2 = P["rs"][:, 0], P["rs"][:, 1]
    return np.maximum(r1, r2) / np.minimum(r1, r2)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    h = F["hand"]
    P = paired_trains(h, 2)
    f_all = factor_of(P)
    d = dev(P["r"])
    near = d <= TOL + 1e-15
    t2 = trains(h, 2)
    n_near_sets = int((dev(t2["r"]) <= TOL + 1e-15).sum())
    fn = f_all[near]
    r1, r2 = P["rs"][:, 0], P["rs"][:, 1]
    both = (r1 > 1) & (r2 > 1)
    main_ = {"n_paired": int(len(P["r"])), "n_near": int(near.sum()), "n_near_sets_trains": n_near_sets,
             "near": stats(fn),
             "near_share_factor_ge_2_pct": 100 * float(np.mean(fn >= 2)),
             "near_share_factor_ge_3_pct": 100 * float(np.mean(fn >= 3)),
             "near_n_factor_eq_1": int(np.sum(np.isclose(fn, 1.0, rtol=0, atol=1e-12))),
             "near_both_reduce_n": int((near & both).sum()),
             "near_some_stage_speeds_up_n": int((near & ~both).sum())}
    # いちばん大きい倍率の組・倍率1の組
    kn = np.where(near)[0]
    kmax = kn[np.argmax(fn)]; kmin = kn[np.argmin(fn)]

    def desc(k):
        return {"a": [int(x) for x in P["a"][k]], "b": [int(x) for x in P["b"][k]], "rs": [float(x) for x in P["rs"][k]],
                "r": float(P["r"][k]), "dev_pct": 100 * float(d[k]), "factor": float(f_all[k]),
                "mid_rpm": [IN_RPM / float(P["rs"][k][0]), IN_RPM / float(P["rs"][k][1])],
                "out_rpm": IN_RPM / float(P["r"][k])}
    main_["near_max_example"] = desc(kmax)
    main_["near_min_example"] = desc(kmin)
    # 例：2519 のいちばん近い組（回す側14・21／回される側32・34）の2つの組み方
    ex = []
    for (a1, b1, a2, b2) in [(14, 32, 21, 34), (14, 34, 21, 32)]:
        m = ((P["a"][:, 0] == a1) & (P["b"][:, 0] == b1) & (P["a"][:, 1] == a2) & (P["b"][:, 1] == b2)) | \
            ((P["a"][:, 0] == a2) & (P["b"][:, 0] == b2) & (P["a"][:, 1] == a1) & (P["b"][:, 1] == b1))
        k = int(np.where(m)[0][0])
        rr = sorted([(a1, b1, b1 / a1), (a2, b2, b2 / a2)], key=lambda x: -x[2])
        e = desc(k)
        e["stage_big"] = {"a": rr[0][0], "b": rr[0][1], "r": rr[0][2]}
        e["stage_small"] = {"a": rr[1][0], "b": rr[1][1], "r": rr[1][2]}
        e["mid_rpm_big_first"] = IN_RPM / rr[0][2]
        e["mid_rpm_small_first"] = IN_RPM / rr[1][2]
        e["mid_rpm_diff"] = e["mid_rpm_small_first"] - e["mid_rpm_big_first"]
        ex.append(e)
    main_["example_2519"] = ex
    out["main"] = main_
    # 確かめ：2段とも速さが落ちる組全部
    out["both_reduce_all"] = stats(f_all[both])
    out["all_paired"] = stats(f_all)
    print("main", main_["n_near"], round(main_["near"]["mean"], 4), round(time.time() - t0, 2))

    # 確かめ：倍率の帯ごとの数（±1%）
    bins = [1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 7.0]
    hist = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        hist.append({"lo": lo, "hi": hi, "n": int(((fn >= lo) & (fn < hi)).sum())})
    out["near_factor_bins"] = hist

    # 確かめ：手持ちを作り直す5通り
    rob = []
    for k in range(1, 6):
        sd = 2527 * 100 + k
        Fx = make_field(seed=sd); Px = paired_trains(Fx["hand"], 2)
        fx = factor_of(Px); nx = dev(Px["r"]) <= TOL + 1e-15
        bx = (Px["rs"][:, 0] > 1) & (Px["rs"][:, 1] > 1)
        row = {"seed": sd, "hand": " ".join(map(str, Fx["hand"])), "n_near": int(nx.sum())}
        row.update({f"near_{kk}": v for kk, v in stats(fx[nx]).items() if kk != "n"})
        row["both_reduce_n"] = int(bx.sum()); row["both_reduce_mean"] = float(fx[bx].mean())
        rob.append(row)
    out["robust_fields"] = rob
    print("robust", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2527_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust_fields.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    order = kn[np.argsort(-f_all[kn], kind="stable")]
    with open(DATA / "near_1pct_pairs.csv", "w", encoding="utf-8") as f:
        f.write("a1,b1,a2,b2,r1,r2,r,dev_pct,factor,mid_rpm_stage1_first,mid_rpm_stage2_first\n")
        for k in order:
            f.write(f"{P['a'][k, 0]},{P['b'][k, 0]},{P['a'][k, 1]},{P['b'][k, 1]},{r1[k]:.6f},{r2[k]:.6f},{P['r'][k]:.6f},"
                    f"{100 * d[k]:.6f},{f_all[k]:.6f},{IN_RPM / r1[k]:.4f},{IN_RPM / r2[k]:.4f}\n")

    # ---- 図1：±1% の204通りの倍率 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    edges = np.arange(1.0, 6.5, 0.25)
    ax.hist(fn, bins=edges, color=LIGHT, edgecolor="white")
    st = main_["near"]
    for v, lab, c, y in [(st["mean"], "平均", BLUE, 0.95), (st["q50"], "中央値", ORANGE, 0.82)]:
        ax.axvline(v, color=c, lw=1.4, ls="--")
        ax.text(v + 0.06, ax.get_ylim()[1] * y, f"{lab} {round_half_up(v, 2):.2f}倍", color=c, fontsize=9, va="top",
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=4)
    ax.set_xlabel("入れかえたときの途中の軸の速さの倍率（大きい方の段の比÷小さい方の段の比）")
    ax.set_ylabel("組の数")
    ax.set_title(f"1:3.7 の±1% に入る2段の組 {st['n']}通りで、入れかえの倍率")
    save(fig, "a2527_factor_hist.png", SRC)

    # ---- 図2：例（2519 の組）の途中の軸の回転 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    e = ex[0]
    names = [f"{e['stage_small']['a']}→{e['stage_small']['b']}（{e['stage_small']['r']:.4f}）を先",
             f"{e['stage_big']['a']}→{e['stage_big']['b']}（{e['stage_big']['r']:.4f}）を先"]
    mids = [e["mid_rpm_small_first"], e["mid_rpm_big_first"]]
    y = np.arange(3)
    vals = [IN_RPM, mids[0], e["out_rpm"]]
    vals2 = [IN_RPM, mids[1], e["out_rpm"]]
    w = 0.36
    b1 = ax.barh(y - w / 2, vals, w, color=ORANGE, label=names[0])
    b2 = ax.barh(y + w / 2, vals2, w, color=BLUE, label=names[1])
    for bb in (b1, b2):
        for bar in bb:
            ax.text(bar.get_width() + 8, bar.get_y() + bar.get_height() / 2, f"{round_half_up(bar.get_width(), 1):,.1f}",
                    va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(["入る軸", "途中の軸", "出る軸"]); ax.invert_yaxis()
    ax.set_xlim(0, 1150)
    ax.set_xlabel("1分あたりの回転（入る軸1,000回転のとき）")
    ax.set_title(f"同じ4枚・同じ比 r＝{round_half_up(e['r'], 6):.6f} でも、途中の軸は{round_half_up(e['factor'], 2):.2f}倍違う")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    save(fig, "a2527_example_rpm.png", SRC)

    # ---- 図3：±1% の組の段の比（r1, r2） ----
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    lo_, hi_ = 0.5, 7.5
    xx = np.linspace(lo_, hi_, 300)
    ax.plot(xx, TARGET / xx, color=GREEN, lw=1, label="2段の比の積＝3.7")
    big, small = np.maximum(r1, r2), np.minimum(r1, r2)
    ax.scatter(big[near], small[near], s=14, color=BLUE, alpha=0.7, label="±1% に入る組（204通り）")
    ax.plot([lo_, hi_], [lo_, hi_], color=GRAY, lw=0.8, ls=":", label="2段の比が同じ（倍率1）")
    ax.scatter([big[kmax]], [small[kmax]], s=50, color=ORANGE, zorder=3, label=f"倍率いちばん大きい組（{round_half_up(f_all[kmax], 2):.2f}倍）")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(1, color=GRAY, lw=0.8)
    ax.text(1.78, 0.97, "これより下：その段で速さが上がる", ha="left", va="top", fontsize=8, color=GRAY)
    tx, ty = [1.8, 2, 2.5, 3, 4, 5], [0.7, 0.8, 1, 1.2, 1.5, 2]
    ax.set_xticks(tx); ax.set_xticklabels([str(t) for t in tx]); ax.set_yticks(ty); ax.set_yticklabels([str(t) for t in ty])
    ax.minorticks_off()
    ax.set_xlim(1.75, 5.5); ax.set_ylim(0.68, 2.1)
    ax.set_xlabel("大きい方の段の比（対数の目盛り）"); ax.set_ylabel("小さい方の段の比（対数の目盛り）")
    ax.set_title("±1% の組の、段ごとの比")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    save(fig, "a2527_stage_ratios.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
