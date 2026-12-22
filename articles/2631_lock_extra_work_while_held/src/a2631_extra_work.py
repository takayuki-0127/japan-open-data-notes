"""2631 ロックをかけたあとに別の処理（平均1ms）を済ませてから外す書き方にすると、持つ時間は1.5倍なのに、
1秒400件での平均の待ちは何倍になるのか？（ロックの待ち）

企画153の共通の場（場の種2625）。1秒400件・1時間・触るデータ1件・1件ずつのロック（来た順に並んで待つ）。
別の処理の時間 X＝exp(−0.75²÷2＋0.75×z')（平均1ms、z' は np.random.default_rng(2631).standard_normal(件数)）。
持つ時間＝S＋X。比べる式：ロックごとに、来方がでたらめなときの待ちの式 λp×E[持つ時間²]÷(2×(1−λp×E[持つ時間]))
を、そのロックに来る割合 p で重みを付けて足す。
確かめに、データの塊100個ごとのロック、表全体に1つのロック（最初の60秒）、別の処理の平均0.5・2ms。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, fifo_single, popularity, rank_to_item, field_check, FIELD_EXPECTED, HOLD_MEAN, HOLD_SIG,
                    HOLD_MU, BLOCK, N_ITEMS, round_half_up, q_inv, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2631
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画153の共通の場（乱数 seed 2625）"
LAM = 0.4                                             # 1ms あたりの件数
ES = HOLD_MEAN
ES2 = float(np.exp(2 * HOLD_MU + 2 * HOLD_SIG ** 2))  # 持つ時間の2乗の平均（式）7.0202
EX2_1 = float(np.exp(HOLD_SIG ** 2))                  # 平均1ms の別の処理の2乗の平均（式）1.7550


def formula_wait(p, es, es2, lam=LAM):
    """ロックごとの待ちの式を、ロックに来る割合 p で重みを付けて足した平均の待ち（使われている割合が1未満の所だけ）"""
    rho = lam * p * es
    return float((p * (lam * p * es2) / (2 * (1 - rho))).sum())


def moments(m):
    """別の処理の平均 m ms のときの、持つ時間の平均と2乗の平均（式）"""
    return ES + m, ES2 + 2 * ES * m + m * m * EX2_1


def measure(F, hold, key):
    o = fifo_single(F["t"], hold, key)
    w = o["wait"]
    return {"wait_mean": float(w.mean()), "waited_pct": float((w > 0).mean() * 100),
            "wait_mean_waited": float(w[w > 0].mean()), "wait_p999": float(q_inv(w, 0.999)),
            "resp_mean": float((o["end"] - F["t"]).mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)

    F = make_field(400)
    n = len(F["t"])
    z2 = np.random.default_rng(NO).standard_normal(n)
    X1 = np.exp(-HOLD_SIG ** 2 / 2 + HOLD_SIG * z2)          # 平均1ms
    P = popularity()
    pb = np.bincount(rank_to_item() // BLOCK, weights=P, minlength=N_ITEMS // BLOCK)
    keys = {"row": (F["item"][:, 0], P), "block": (F["item"][:, 0] // BLOCK, pb)}

    res = {"n_tx": n, "X_mean": float(X1.mean()), "S_mean": float(F["S"].mean()),
           "hold_ratio": float((F["S"] + X1).mean() / F["S"].mean()),
           "ES2_before_formula": ES2, "ES2_after_formula": moments(1.0)[1]}
    for nm, (key, p) in keys.items():
        a = measure(F, F["S"], key)
        b = measure(F, F["S"] + X1, key)
        fa = formula_wait(p, *moments(0.0)); fb = formula_wait(p, *moments(1.0))
        res[nm] = {"before": a, "after": b, "ratio": b["wait_mean"] / a["wait_mean"],
                   "formula_before": fa, "formula_after": fb, "formula_ratio": fb / fa,
                   "waited_ratio": b["waited_pct"] / a["waited_pct"], "resp_ratio": b["resp_mean"] / a["resp_mean"]}
        print(nm, round(time.time() - t0, 1), flush=True)

    # 別の処理の平均を 0.5・1・2ms にする（1件ずつのロック）
    ext = []
    key, p = keys["row"]
    base = res["row"]["before"]["wait_mean"]
    for m in (0.5, 1.0, 2.0):
        b = res["row"]["after"] if m == 1.0 else measure(F, F["S"] + m * X1, key)
        es_m, es2_m = moments(m)
        ext.append({"extra_mean_ms": m, "hold_ratio": float((F["S"] + m * X1).mean() / F["S"].mean()),
                    "hold_ratio_formula": es_m / ES, "wait_mean": b["wait_mean"], "wait_ratio": b["wait_mean"] / base,
                    "formula_ratio": formula_wait(p, es_m, es2_m) / formula_wait(p, ES, ES2),
                    "waited_pct": b["waited_pct"]})
        print("extra", m, round(time.time() - t0, 1), flush=True)
    del F

    # 表全体に1つのロック：最初の60秒（使われている割合 0.4×3ms＝1.2）
    G = make_field(400, 60)
    m = len(G["t"])
    a = fifo_single(G["t"], G["S"])["wait"]
    b = fifo_single(G["t"], G["S"] + X1[:m])["wait"]
    table = {"n_tx": m, "busy_before_formula": LAM * ES, "busy_after_formula": LAM * (ES + 1.0),
             "wait_last_before": float(a[-1]), "wait_last_after": float(b[-1]),
             "wait_mean_before": float(a.mean()), "wait_mean_after": float(b.mean()),
             "wait_mean_after_10s": float(b[G["t"] <= 10_000].mean())}

    out["main"] = res
    out["extra_mean"] = ext
    out["table_60s"] = table

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "extra_mean.csv", ext)
    step = 50
    idx = np.arange(0, m, step)
    wcsv(DATA / "table_60s_wait.csv", [{"tx": int(i + 1), "t_ms": float(G["t"][i]), "wait_before_ms": float(a[i]),
                                         "wait_after_ms": float(b[i])} for i in idx])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    r4 = lambda v: round_half_up(v, 4)
    # ---- 図1：持つ時間の倍と、待ちの倍 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    labs = ["持つ時間の平均", "平均の待ち\n（1件ずつのロック）", "平均の待ち\n（塊100個ごと）"]
    v = [res["hold_ratio"], res["row"]["ratio"], res["block"]["ratio"]]
    fv = [None, res["row"]["formula_ratio"], res["block"]["formula_ratio"]]
    ax.bar(range(3), v, color=[GRAY, BLUE, LIGHT], width=0.55)
    ax.plot([], [], color=ORANGE, lw=2, label="式の倍（来方がでたらめなときの待ちの式をロックごとに足した値）")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.04, f"{r4(vv)}倍", ha="center", fontsize=9.5)
        if fv[i] is not None:
            ax.plot([i - 0.3, i + 0.3], [fv[i], fv[i]], color=ORANGE, lw=2)
            ax.text(i, fv[i] - 0.1, f"式 {r4(fv[i])}倍", color="white" if i == 1 else INK, fontsize=8.5, ha="center",
                    va="top")
    ax.axhline(1, color=INK, lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs)
    ax.set_ylim(0, 2.3); ax.set_ylabel("別の処理を足す前と比べた倍")
    ax.set_title("別の処理（平均1ms）をロックを持ったまま済ませると（1秒400件・1時間）")
    save(fig, f"a{NO}_ratio.png", SRC + "。別の処理の時間は乱数 seed 2631")

    # ---- 図2：別の処理の平均と待ちの倍 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ms = [0.0] + [e["extra_mean_ms"] for e in ext]
    hv = [1.0] + [e["hold_ratio"] for e in ext]
    wv = [1.0] + [e["wait_ratio"] for e in ext]
    fv2 = [1.0] + [e["formula_ratio"] for e in ext]
    ax.plot(ms, hv, color=GRAY, marker="o", ls="--", label="持つ時間の平均の倍")
    ax.plot(ms, wv, color=BLUE, marker="o", lw=2, label="平均の待ちの倍（数えた値）")
    ax.plot(ms, fv2, color=ORANGE, marker="x", ls=":", label="平均の待ちの倍（式）")
    for xx, yy in zip(ms[1:], wv[1:]):
        ax.annotate(f"{r4(yy)}倍", (xx, yy), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=8.5, color=BLUE)
    ax.set_xticks(ms); ax.set_xticklabels(["0（足さない）", "0.5", "1", "2"])
    ax.set_xlabel("ロックを持ったまま済ませる別の処理の平均（ms）")
    ax.set_ylabel("足す前と比べた倍")
    ax.set_ylim(0, max(wv) * 1.2)
    ax.set_title("別の処理が長いほど、待ちの倍は持つ時間の倍より大きく離れる")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, f"a{NO}_extra_mean.png", SRC + "。1秒400件・1時間・1件ずつのロック")

    # ---- 図3：表全体に1つのロックでは、待ちが止まらない ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(G["t"][idx] / 1000, b[idx], color=ORANGE, lw=1.2, label="別の処理を足す（使われている割合 1.2）")
    ax.plot(G["t"][idx] / 1000, a[idx], color=BLUE, lw=1.2, label="足さない（同 0.8）")
    ax.set_xlabel("来た時刻（秒）"); ax.set_ylabel("待ち（ms）")
    ax.set_xlim(0, 60); ax.set_ylim(0, max(b) * 1.08)
    ax.set_title("表全体に1つのロック・1秒400件では、別の処理を足すと待ちが伸び続ける（最初の60秒）")
    ax.title.set_fontsize(11.5)
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    save(fig, f"a{NO}_table_60s.png", SRC + "。50件おきに描いた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
