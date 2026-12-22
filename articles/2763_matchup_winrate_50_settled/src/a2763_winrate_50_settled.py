"""2763 使われる割合が落ち着いた日に、どの型の全体の勝率も50%にそろうのか、いちばん離れた型は何%なのか？（相性表）

企画164の共通の場（選び直す人5%）。主は5つの型の表 TABLE5、3つの型の表 TABLE3_ADJ も並べる。落ち着いた日＝101〜200日。
式の割合での勝率・乱数を使わない割合のくり返しでの勝率・シミュレーション（1,000回）の勝率を分けて出す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, eq_iter, equilibrium, field_check, q_inv, round_half_up, FIELD_EXPECTED, TABLE3_ADJ, TABLE5, TYPES3, TYPES5,
                    M_DEF, H_DEF, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SEED, REPS = 2763, 1000
EPS = 1e-9                      # ちょうど1ポイント（勝率51% など）を計算の端数で落とさないためのゆとり
SRC = "出典：作成者が置いた架空のデータ（記事2763）"


def far(w_pct, types):
    k = int(np.argmax(np.abs(np.asarray(w_pct) - 50)))
    return types[k], float(w_pct[k])


def sim_part(W, types, m=M_DEF, H=H_DEF, d0=101, d1=200):
    S = simulate(W, reps=REPS, seed=SEED, m=m, H=H)
    w, n = S["w"][:, d0 - 1:d1] * 100, S["n"][:, d0 - 1:d1]
    mean = w.mean((0, 1)); dev = np.abs(w - 50)
    big = dev.max(2)
    pooled = (w * n).sum((0, 1)) / n.sum((0, 1))
    r = {"winrate_pct": mean.tolist(), "far_type": far(mean, types)[0], "far_pct": far(mean, types)[1],
         "minus50_pt": (mean - 50).tolist(), "pooled_winrate_pct": pooled.tolist(),
         "all_players_winrate_pct": float((w * n).sum() / n.sum()),
         "share_pct": (S["X"][:, d0 - 1:d1].mean((0, 1)) * 100).tolist(),
         "daily_absdev_mean_pt": dev.mean((0, 1)).tolist(),
         "daily_q10_pct": [float(q_inv(w[:, :, i].ravel(), 0.1)) for i in range(len(types))],
         "daily_q90_pct": [float(q_inv(w[:, :, i].ravel(), 0.9)) for i in range(len(types))],
         "daily_far_q50_pt": float(q_inv(big.ravel(), 0.5)), "daily_far_max_pt": float(big.max()),
         "days_far_over20_pct": float((big > 20 + EPS).mean() * 100),
         "days_all_within1_pct": float((big <= 1 + EPS).mean() * 100), "days_all_within2_pct": float((big <= 2 + EPS).mean() * 100),
         "days_type_within1_pct": ((dev <= 1 + EPS).mean((0, 1)) * 100).tolist(),
         "days_zero_users": (n == 0).sum((0, 1)).tolist(), "days_total": int(n.shape[0] * n.shape[1])}
    return r, S


def fixed_part(W, types, m=M_DEF, H=H_DEF):
    """式の割合での勝率と、くり返しの落ち着いた割合での勝率"""
    e = equilibrium(W); x = eq_iter(W, m=m, H=H); o = {}
    for nm, s in (("formula", e), ("iter", x)):
        w = W @ s * 100
        o[nm] = {"share_pct": (s * 100).tolist(), "winrate_pct": w.tolist(), "minus50_pt": (w - 50).tolist(),
                 "far_type": far(w, types)[0], "far_pct": far(w, types)[1], "all_players_winrate_pct": float(s @ w)}
    return o


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    s5, S5 = sim_part(TABLE5, TYPES5); s3, S3 = sim_part(TABLE3_ADJ, TYPES3)
    out["main"] = {"five": {**fixed_part(TABLE5, TYPES5), "sim": s5}, "three": {**fixed_part(TABLE3_ADJ, TYPES3), "sim": s3}}

    # ---- 確かめ ----
    rob = []

    def add(name, W, types, r):
        rob.append({"variant": name, "far_type": r["far_type"], "far_pct": r["far_pct"],
                    "days_all_within1_pct": r["days_all_within1_pct"],
                    **{f"winrate_{t}": (r["winrate_pct"][i] if i < len(types) else "") for i, t in enumerate(TYPES5)}})
    det = {}
    for W, types, nm, key, base in ((TABLE5, TYPES5, "5つの型", "five", s5), (TABLE3_ADJ, TYPES3, "3つの型", "three", s3)):
        add(f"{nm}：主な置き方", W, types, base)
        add(f"{nm}：151〜200日だけ", W, types, sim_part(W, types, d0=151)[0])
        for m in (0.01, 0.10):
            add(f"{nm}：選び直す人{int(m * 100)}%", W, types, sim_part(W, types, m=m)[0])
        for H, hn in ((0.005, "0.5ポイントで2倍"), (0.02, "2ポイントで2倍")):
            add(f"{nm}：選び方 {hn}", W, types, sim_part(W, types, H=H)[0])
        det[key + "_iter_H2pt"] = fixed_part(W, types, H=0.02)["iter"]
    out["robust"] = rob; out["robust_detail"] = det

    with open(RES / "a2763_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0]); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    rows = []
    for key, types in (("five", TYPES5), ("three", TYPES3)):
        o = out["main"][key]
        for i, t in enumerate(types):
            rows.append({"table": key, "type": t, **{f"{k}_share_pct": o[k]["share_pct"][i] for k in ("formula", "iter", "sim")},
                         **{f"{k}_winrate_pct": o[k]["winrate_pct"][i] for k in ("formula", "iter", "sim")}})
    wcsv(RES / "winrate_by_type.csv", rows)
    with open(DATA / "daily_mean_winrate.csv", "w", encoding="utf-8") as f:
        f.write("day," + ",".join(f"five_{t}" for t in TYPES5) + "," + ",".join(f"three_{t}" for t in TYPES3) + "\n")
        a, b = S5["w"].mean(0) * 100, S3["w"].mean(0) * 100
        for k in range(200):
            f.write(f"{k + 1}," + ",".join(f"{v:.6f}" for v in np.r_[a[k], b[k]]) + "\n")

    # ---- 図1：型ごとの勝率（50%からのずれ） ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True, gridspec_kw={"width_ratios": [5, 3]})
    for ax, key, types, tt in ((axes[0], "five", TYPES5, "5つの型の表"), (axes[1], "three", TYPES3, "3つの型の表")):
        o = out["main"][key]
        for j, (k, nm, c) in enumerate((("formula", "式の割合での勝率", LIGHT), ("iter", "くり返しの落ち着いた割合での勝率", GRAY),
                                        ("sim", "シミュレーション（101〜200日の平均）", BLUE))):
            v = np.array(o[k]["minus50_pt"]); p = np.arange(len(types)) + (j - 1) * 0.28
            ax.bar(p, v, 0.26, color=c, label=nm)
            for a, b in zip(p, v):
                b = 0.0 if abs(b) < 1e-9 else b
                ax.text(a, b + (0.12 if b >= 0 else -0.12), f"{round_half_up(50 + b, 1):.1f}", ha="center", va="bottom" if b >= 0 else "top", fontsize=7)
        ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(range(len(types))); ax.set_xticklabels([f"型{t}" for t in types])
        ax.set_title(tt, fontsize=12); ax.set_ylim(-10.5, 2.2)
    axes[0].set_ylabel("勝率の50%からのずれ（ポイント）")
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    save(fig, "a2763_winrate_gap.png", SRC + "。棒の数字は勝率（%）。シミュレーションは1,000回", y=-0.03)

    # ---- 図2：日ごとの勝率（1,000回の平均） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); m5 = S5["w"].mean(0) * 100
    for i, (t, c) in enumerate(zip(TYPES5, [ORANGE, GREEN, GRAY, BLUE, INK])):
        ax.plot(np.arange(1, 201), m5[:, i], color=c, lw=1.7, label=f"型{t}")
    ax.axhline(50, color=INK, lw=0.7, ls=":"); ax.axvspan(101, 200, color=LIGHT, alpha=0.25, lw=0)
    ax.set_xlim(1, 200); ax.set_ylim(37, 60); ax.set_xlabel("日"); ax.set_ylabel("型の勝率（%）")
    ax.legend(frameon=False, fontsize=9, ncol=5, loc="upper center")
    ax.set_title("5つの型の表では、落ち着いた日も型A・B・Cは50%に届かない")
    save(fig, "a2763_daily_winrate.png", SRC + "。シミュレーション1,000回の日ごとの平均。うすい青＝101〜200日。縦の軸は37%から")

    # ---- 図3：3つの型、日ごとのいちばん大きなずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); big = np.abs(S3["w"][:, 100:] * 100 - 50).max(2).ravel()
    b5 = np.abs(S5["w"][:, 100:] * 100 - 50).max(2).ravel()
    bins = np.arange(0, 20.5, 0.5); wt = 100 / len(big)
    ax.hist(big, bins=bins, weights=np.full(len(big), wt), color=BLUE, alpha=0.85, label="3つの型の表")
    ax.hist(b5, bins=bins, weights=np.full(len(b5), wt), color=ORANGE, alpha=0.7, label="5つの型の表")
    ax.axvline(1, color=INK, lw=0.9, ls="--"); ax.text(1.2, ax.get_ylim()[1] * 0.95, "1ポイント", fontsize=8.5)
    ax.set_xlim(0, 20); ax.set_xlabel("その日、50%からいちばん離れた型のずれ（ポイント）"); ax.set_ylabel("日の割合（%）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("3つの型では多くの日が1ポイント以内、5つの型では離れたまま")
    save(fig, "a2763_daily_gap_hist.png", SRC + "。1,000回×101〜200日の10万日。20ポイントより大きいずれは図の外")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
