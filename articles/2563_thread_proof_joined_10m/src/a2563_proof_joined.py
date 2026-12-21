"""2563 10mの糸1本と、1mごとに力60をかけて切れなかった糸10本をつないだ（つなぎ目は弱い所にならない）10mとで、いちばん弱い所の強さに違いは出るのか？（糸の強さ）

企画147の共通の場（場の種2553）。1mの片10万片（糸ごとに端から1mずつ。糸1の1〜10片目、糸2の1〜10片目…の順）。
力60をかけて切れなかった片（切れる力が60を超える片）だけを、この順に10本ずつつなぐ（余りは使わない）。
つないだ10mの切れる力＝10本のうちいちばん弱い片の切れる力（つなぎ目は弱い所にならない、力をかけても糸は弱くならない、と置く）。
比べる量：いちばん弱い所の強さ（切れる力）の平均と下から1%。
確かめ：選ばずにつなぐ（同じ糸の10本・別の糸の10本）、力50 で選ぶ、選ぶ力を30〜80 に並べる、力60 を10mの糸にそのままかける。
この場面は場面の乱数を使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2563）。企画147の共通の場（乱数 seed 2553）の決まり"


def summ(x):
    x = np.asarray(x)
    return {"n": int(x.size), "mean": float(x.mean()), "q01": float(q_inv(x, 0.01)), "q10": float(q_inv(x, 0.1)),
            "q50": float(q_inv(x, 0.5)), "min": float(x.min())}


def joined(q, proof):
    sel = q if proof is None else q[q > proof]
    k = sel.size // 10 * 10
    return sel[:k].reshape(-1, 10).min(axis=1), sel.size


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = F["S"]
    P1m = pieces(S, 100)              # (10000, 10)
    P10m = pieces(S, 1000)[:, 0]
    del F, S
    q = P1m.ravel()                   # 糸1の1〜10片目、糸2の…の順
    one = summ(P10m)

    def row(proof):
        J, n_pass = joined(q, proof)
        s = summ(J)
        return {"proof": proof, "pass_share": n_pass / q.size, "discard_share": 1 - n_pass / q.size,
                "n_joined": s["n"], "joined": s, "diff_mean_pct": (s["mean"] / one["mean"] - 1) * 100,
                "diff_q01_pct": (s["q01"] / one["q01"] - 1) * 100}, J

    r60, J60 = row(60.0)
    r50, J50 = row(50.0)
    out["single_10m"] = one
    out["main"] = r60
    out["proof50"] = r50
    # 選ばずにつなぐ
    Jsame, _ = joined(q, None)                       # 同じ糸の10本＝元の10m
    Jdiff = P1m.T.ravel().reshape(-1, 10).min(axis=1)  # 別の糸の10本（同じ位置の片を糸の番号の順に10本）
    out["no_proof"] = {"same_thread": summ(Jsame), "same_equals_original": bool(np.array_equal(Jsame, P10m)),
                       "diff_thread": summ(Jdiff),
                       "same_diff_mean_pct": (Jsame.mean() / one["mean"] - 1) * 100,
                       "diff_diff_mean_pct": (Jdiff.mean() / one["mean"] - 1) * 100}
    # 力60 を10mの糸にそのままかける
    keep10 = P10m[P10m > 60]
    out["proof60_on_10m"] = {"pass_share": float(keep10.size / P10m.size), "n_pass": int(keep10.size),
                             "mean_pass": float(keep10.mean()) if keep10.size else None}
    # 選ぶ力を並べる
    curve = []
    for pf in range(30, 81, 5):
        r, _ = row(float(pf))
        curve.append({"proof": pf, "pass_share": r["pass_share"], "n_joined": r["n_joined"],
                      "joined_mean": r["joined"]["mean"], "joined_q01": r["joined"]["q01"],
                      "mean_minus_proof": r["joined"]["mean"] - pf, "diff_mean_pct": r["diff_mean_pct"]})
    out["proof_curve"] = curve

    with open(RES / "proof_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); cols = list(curve[0].keys()); w.writerow(cols)
        for c in curve:
            w.writerow([c[k] for k in cols])
    with open(DATA / "hist_10m.csv", "w", newline="", encoding="utf-8") as f:
        edges = np.arange(0, 102, 2)
        h1, _ = np.histogram(P10m, edges); h2, _ = np.histogram(J60, edges)
        w = csv.writer(f); w.writerow(["bin_from", "bin_to", "single_10m", "joined_proof60"])
        for a, b, c, d in zip(edges[:-1], edges[1:], h1, h2):
            w.writerow([int(a), int(b), int(c), int(d)])
    with open(DATA / "hist_1m.csv", "w", newline="", encoding="utf-8") as f:
        edges = np.arange(0, 122, 2)
        h, _ = np.histogram(q, edges)
        w = csv.writer(f); w.writerow(["bin_from", "bin_to", "pieces_1m"])
        for a, b, c in zip(edges[:-1], edges[1:], h):
            w.writerow([int(a), int(b), int(c)])

    # 図1：1本の10m と、力60を通った1mを10本つないだ10m
    fig, ax = plt.subplots(figsize=(7, 4.2))
    edges = np.arange(0, 102, 2)
    ax.hist(P10m, bins=edges, color=GRAY, alpha=0.8, weights=np.full(P10m.size, 100 / P10m.size), label=f"1本の10m（{P10m.size:,}本）")
    ax.hist(J60, bins=edges, color=BLUE, alpha=0.75, weights=np.full(J60.size, 100 / J60.size), label=f"力60を通った1m×10本（{J60.size:,}本）")
    ax.axvline(60, color=ORANGE, ls="--", lw=1.2)
    ax.text(59.3, ax.get_ylim()[1] * 0.92, "力60", color=ORANGE, fontsize=9, ha="right")
    ax.set_xlabel("10mの切れる力（いちばん弱い所の強さ）"); ax.set_ylabel("割合（%、幅2ごと）")
    ax.set_title("つないだ10mは、いちばん弱い所が60より上にそろう")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2563_hist_10m.png", SRC + "。つなぎ目は弱い所にならない、力をかけても糸は弱くならない、と置いた")

    # 図2：1mの片と力60
    fig, ax = plt.subplots(figsize=(7, 4.2))
    edges = np.arange(0, 122, 2)
    lo, hi = q[q <= 60], q[q > 60]
    ax.hist([hi, lo], bins=edges, stacked=True, color=[BLUE, LIGHT], label=[f"切れなかった片 {r60['pass_share'] * 100:.3f}%", f"捨てた片 {r60['discard_share'] * 100:.3f}%"])
    ax.axvline(60, color=ORANGE, ls="--", lw=1.2)
    ax.set_xlabel("1mの片の切れる力"); ax.set_ylabel("片の数（幅2ごと）")
    ax.set_title("1mの片10万片に力60をかけると")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2563_hist_1m_proof60.png", SRC + "。1本の糸を端から1mずつ切り分けた10万片")

    # 図3：選ぶ力を並べる
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    pf = [c["proof"] for c in curve]
    ax.plot(pf, [c["joined_mean"] for c in curve], "o-", color=BLUE, label="つないだ10mの平均")
    ax.plot(pf, [c["joined_q01"] for c in curve], "s--", color=GREEN, label="つないだ10mの下から1%")
    ax.plot(pf, pf, color=GRAY, lw=1, ls=":", label="かける力と同じ値")
    ax.axhline(one["mean"], color=ORANGE, lw=1.2, label=f"1本の10mの平均 {one['mean']:.3f}")
    ax.set_xlabel("1mごとにかける力"); ax.set_ylabel("10mの切れる力")
    ax.set_ylim(0, 100)
    ax.set_title("つないだ10mの強さ")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    bars = ax2.bar(pf, [c["pass_share"] * 100 for c in curve], width=3.5, color=LIGHT)
    for x0, c in zip(pf, curve):
        if x0 % 10 == 0:
            ax2.text(x0, c["pass_share"] * 100, f"{c['pass_share'] * 100:.1f}", ha="center", va="bottom", fontsize=8)
    ax2.set_ylim(0, 110); ax2.set_xlabel("1mごとにかける力"); ax2.set_ylabel("切れなかった1mの片の割合（%）")
    ax2.set_title("通った1mの片")
    fig.suptitle("かける力を上げるほど、つないだ10mは強く、通る片は減る", fontsize=13)
    fig.tight_layout()
    save(fig, "a2563_proof_curve.png", SRC + "。力30〜80 を5刻みで並べた")

    with open(RES / "a2563_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("single_10m", "main", "proof50", "no_proof", "proof60_on_10m")}, ensure_ascii=False, indent=1))
    print("field all_equal", out["field_check"]["all_equal"], f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
