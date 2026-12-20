"""2502 敵を2体にして2体とも相手の方を向いて追うと、追いつく時間は1体のときの半分になるのか？（追いかける敵）

企画142の共通の場（場の種2493）の1,000通り。1体目は原点、2体目は印の始めの位置をはさんで1体目の反対側、
同じ距離（starts=[(0,0), (2*x0, 2*y0)]）。どちらかが距離1以内に入れば追いついた。1体のときと比べる。
確かめ：2体目を印から見て90度ずらした位置（左回り・右回り）、形ごと、基本の置き方（2体目を (20, 0)）。
場面の乱数は使わない（共通の場に敵の置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, one_path, chase, field_check, q_inv, FIELD_EXPECTED, KINDS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2502）。企画142の共通の場（乱数 seed 2493）"


def compare(T1, T2, kind):
    r = T2 / T1
    return {
        "mean_one": float(T1.mean()), "mean_two": float(T2.mean()),
        "ratio_of_means": float(T2.mean() / T1.mean()),
        "mean_of_ratio": float(r.mean()), "ratio_q10": float(q_inv(r, 0.1)), "ratio_q50": float(q_inv(r, 0.5)),
        "ratio_q90": float(q_inv(r, 0.9)), "ratio_min": float(r.min()), "ratio_max": float(r.max()),
        "share_at_or_below_half_pct": 100 * float(np.mean(r <= 0.5)),
        "share_same_as_one_pct": 100 * float(np.mean(np.isclose(T2, T1))),
        "by_kind_ratio_of_means": [float(T2[kind == k].mean() / T1[kind == k].mean()) for k in range(3)],
        "by_kind_mean_one": [float(T1[kind == k].mean()) for k in range(3)],
        "by_kind_mean_two": [float(T2[kind == k].mean()) for k in range(3)],
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    one = chase(P)
    T1 = one["T"]
    x0, y0 = P["x0"], P["y0"]
    two = chase(P, starts=[(0.0, 0.0), (2 * x0, 2 * y0)])
    T2 = two["T"]
    m = compare(T1, T2, P["kind"])
    m["not_caught_one"] = int(np.isnan(T1).sum()); m["not_caught_two"] = int(np.isnan(T2).sum())
    m["who_counts"] = [int(c) for c in np.bincount(two["who"], minlength=2)]
    m["half_of_mean_one"] = float(T1.mean() / 2)
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：2体目の位置を変える・基本の置き方 ----
    rob = [dict(variant="反対側（主な比べ）", **{k: m[k] for k in ["mean_one", "mean_two", "ratio_of_means", "mean_of_ratio",
                                                              "share_at_or_below_half_pct"]},
                who1=m["who_counts"][0], who2=m["who_counts"][1], not_caught=m["not_caught_two"])]
    for name, sx, sy in [("印から見て90度ずらす（左回り）", x0 + y0, y0 - x0),
                         ("印から見て90度ずらす（右回り）", x0 - y0, y0 + x0)]:
        rr = chase(P, starts=[(0.0, 0.0), (sx, sy)])
        c = compare(T1, rr["T"], P["kind"])
        w = np.bincount(rr["who"], minlength=2)
        rob.append(dict(variant=name, **{k: c[k] for k in ["mean_one", "mean_two", "ratio_of_means", "mean_of_ratio",
                                                            "share_at_or_below_half_pct"]},
                        who1=int(w[0]), who2=int(w[1]), not_caught=int(np.isnan(rr["T"]).sum())))
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob
    B = one_path()
    b1 = float(chase(B)["T"][0])
    bt = chase(B, starts=[(0.0, 0.0), (20.0, 0.0)])
    out["basic"] = {"one": b1, "two": float(bt["T"][0]), "ratio": float(bt["T"][0] / b1), "who": int(bt["who"][0]),
                    "note": "1体目 (0,0)、2体目 (20,0)、印は (10,0) から +y へまっすぐ"}

    # ---- 書き出し ----
    with open(RES / "a2502_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "by_kind.csv", "w", encoding="utf-8") as f:
        f.write("kind,name,n,mean_one,mean_two,ratio_of_means\n")
        for k in range(3):
            f.write(f"{k},{KINDS[k]},{int((P['kind'] == k).sum())},{m['by_kind_mean_one'][k]:.6f},"
                    f"{m['by_kind_mean_two'][k]:.6f},{m['by_kind_ratio_of_means'][k]:.6f}\n")
    with open(DATA / "paths_one_two.csv", "w", encoding="utf-8") as f:
        f.write("path,kind,D,T_one,T_two,who_two\n")
        for i in range(len(T1)):
            f.write(f"{i + 1},{int(P['kind'][i])},{P['D'][i]:.6f},{T1[i]:.2f},{T2[i]:.2f},{int(two['who'][i]) + 1}\n")

    # ---- 図1：平均どうし（全体と形ごと） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["全体（1,000本）"] + [f"{KINDS[k]}" for k in range(3)]
    a1 = [m["mean_one"]] + m["by_kind_mean_one"]
    a2 = [m["mean_two"]] + m["by_kind_mean_two"]
    x = np.arange(4); w = 0.27
    ax.bar(x - w, a1, w, color=LIGHT, label="敵1体")
    ax.bar(x, a2, w, color=BLUE, label="敵2体")
    ax.bar(x + w, np.array(a1) / 2, w, color="white", edgecolor=GRAY, hatch="//", label="1体の半分")
    for xi, v1, v2 in zip(x, a1, a2):
        ax.text(xi, v2 + 0.6, f"{v2 / v1:.3f}倍", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylabel("追いついた時刻の平均（秒）"); ax.set_ylim(0, max(a1) * 1.18)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
    ax.set_title("敵を2体にしても、平均は1体の半分まで縮まない")
    save(fig, "a2502_mean_one_two.png", SRC + "。2体目は印の始めの位置をはさんで反対側、同じ距離")

    # ---- 図2：道ごとの1体と2体 ----
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for k, c in zip(range(3), [BLUE, ORANGE, GREEN]):
        mk = P["kind"] == k
        ax.scatter(T1[mk], T2[mk], s=7, color=c, alpha=0.75, label=KINDS[k])
    xx = np.array([0, 100])
    ax.plot(xx, xx, color=GRAY, lw=1, ls="-", label="1体と同じ")
    ax.plot(xx, xx / 2, color=INK, lw=1, ls="--", label="1体の半分")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("敵1体の追いついた時刻（秒）"); ax.set_ylabel("敵2体の追いついた時刻（秒）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("道ごとに見ても、多くは半分の線より上")
    save(fig, "a2502_per_path.png", SRC)

    # ---- 図3：道ごとの比の分かれ方 ----
    r = T2 / T1
    fig, ax = plt.subplots(figsize=(8, 4.0))
    ax.hist(r, bins=np.arange(0, 1.05, 0.025), color=BLUE)
    for v, c, lab in [(0.5, INK, "半分"), (m["ratio_q50"], ORANGE, f"中央値 {m['ratio_q50']:.3f}"),
                      (m["mean_of_ratio"], GREEN, f"平均 {m['mean_of_ratio']:.3f}")]:
        ax.axvline(v, color=c, lw=1.3, ls="--", label=lab)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("道ごとの比（敵2体の時刻 ÷ 敵1体の時刻）"); ax.set_ylabel("道の数（1,000本のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("半分ほどの道は1体目が先に追いつき、比は1のまま")
    save(fig, "a2502_ratio_hist.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
