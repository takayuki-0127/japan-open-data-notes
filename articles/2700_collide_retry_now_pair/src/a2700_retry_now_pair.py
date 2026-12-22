"""2700 ぶつかったらすぐ送り直す決まりでは、2台がぶつかると何回続けてぶつかり、届くまで何ms待つのか？（送信のぶつかり）

ほかの台のいない2台だけ（pair_walk(np.random.default_rng(2700), 10000, jit=1.0)、1万組）。
2台目の送り始めは1台目から一様0〜10ms 遅れ（ぶつかった最初の送り）。どちらも送り終わりから一様0〜1ms の準備の時間で送り直す。
送り始めの差が10ms 以上になった回で2台とも届く。ぶつかった回数は最初の1回を含む。待ちは自分の最初の送り始めから届いた送り終わりまで。
確かめ：準備の時間 0〜0.25・0〜0.5・0〜2・0〜4ms（どれも default_rng(2700)）、でたらめに0〜100ms 待つ決まり（default_rng(270001)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from common import (pair_walk, field_check, FIELD_EXPECTED, q_inv, MSG_MS, JITTER_MS, RAND_WAIT_MS, N_DEV, RATE_PER_MIN,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2700
N_PAIR = 10000
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。ほかの台のいない2台だけの架空の通り道、乱数 seed 2700"
JITS = [0.25, 0.5, 1.0, 2.0, 4.0]


def formula_rounds(jit):
    """目安：差は1回ごとに一様0〜jit の差（ばらつきの2乗の平均 jit²/6）ずつ動く。端を越える分を無視すると
    回数の平均 ≒ 1＋(100−100/3)÷(jit²/6)"""
    return 1 + (MSG_MS ** 2 - MSG_MS ** 2 / 3) / (jit ** 2 / 6)


def stats(rd, wA, wB, d, jit, left):
    w = np.r_[wA, wB]
    D = (wB + d) - wA                     # 届いた回の送り始めの差（2台目−1台目）
    over = np.abs(D) - MSG_MS              # 10ms を越えた分
    return {"jit_ms": jit, "rounds_mean": float(rd.mean()), "rounds_q50": float(q_inv(rd, 0.5)),
            "rounds_q90": float(q_inv(rd, 0.9)), "rounds_q99": float(q_inv(rd, 0.99)), "rounds_max": int(rd.max()),
            "rounds_eq1_pct": float((rd == 1).mean() * 100), "rounds_ge100_pct": float((rd >= 100).mean() * 100),
            "rounds_ge1000_pct": float((rd >= 1000).mean() * 100),
            "wait_mean_ms": float(w.mean()), "wait_q50_ms": float(q_inv(w, 0.5)), "wait_q90_ms": float(q_inv(w, 0.9)),
            "wait_q99_ms": float(q_inv(w, 0.99)), "wait_max_ms": float(w.max()),
            "wait_per_round_ms": float(w.mean() / rd.mean()),
            "formula_rounds_mean": formula_rounds(jit),
            "over_mean_ms": float(over.mean()), "over_max_ms": float(over.max()),
            # 差の2乗で照らす：E[D²]＝E[d²]＋回数×jit²/6（届いた回の差の2乗の平均を数えた値で入れる）
            "check_rounds_from_D2": float((np.mean(D ** 2) - np.mean(d ** 2)) / (jit ** 2 / 6)),
            "left_unfinished": int(left)}


def run_jit(jit):
    rng = np.random.default_rng(NO)
    d = np.random.default_rng(NO).random(N_PAIR) * MSG_MS      # pair_walk が最初に引く2台目のずれと同じ値
    rd, wA, wB, left = pair_walk(rng, N_PAIR, jit=jit)
    return stats(rd, wA, wB, d, jit, left), rd, np.r_[wA, wB]


def rand100():
    """同じ2台が、でたらめに0〜100ms 待って送り直す（比べ）。乱数は pair_walk と同じ引き方"""
    rng = np.random.default_rng(NO * 100 + 1)
    d = rng.random(N_PAIR) * MSG_MS; rr = np.ones(N_PAIR, np.int64); act = np.arange(N_PAIR)
    tA = np.zeros(N_PAIR); tB = d.copy()
    while len(act):
        tA[act] += MSG_MS + rng.random(len(act)) * RAND_WAIT_MS
        tB[act] += MSG_MS + rng.random(len(act)) * RAND_WAIT_MS
        h = np.abs(tB[act] - tA[act]) < MSG_MS; rr[act[h]] += 1; act = act[h]
    w = np.r_[tA + MSG_MS, tB + MSG_MS - d]
    return {"wait_rule": "でたらめに0〜100ms", "rounds_mean": float(rr.mean()), "rounds_max": int(rr.max()),
            "rounds_eq1_pct": float((rr == 1).mean() * 100), "wait_mean_ms": float(w.mean()),
            "wait_q50_ms": float(q_inv(w, 0.5)), "wait_q90_ms": float(q_inv(w, 0.9)), "wait_q99_ms": float(q_inv(w, 0.99))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    res = {}; main_rd = main_w = None
    for j in JITS:
        s, rd, w = run_jit(j)
        res[j] = s
        if j == JITTER_MS:
            main_rd, main_w = rd, w
        print("jit", j, round(time.time() - t0, 1))
    m = dict(res[JITTER_MS])
    # 準備の時間を0にすると：差は変わらないので、ぶつかり続ける（式どおり。数えない）
    m["jit0_note"] = "準備の時間0ms では差が変わらず永久にぶつかる（式どおり）"
    # 共通の場の1,000台の送る量と、好きな時に送る決まりで届く数の山の目安
    m["field_send_per_s"] = N_DEV * RATE_PER_MIN / 60
    m["formula_peak_pure_per_s"] = 50 / np.e
    m["field_send_over_formula_peak"] = (N_DEV * RATE_PER_MIN / 60) / (50 / np.e)
    out["main"] = m
    rows = [res[j] for j in JITS]
    out["by_jitter"] = rows
    for j in [0.5, 2.0]:
        out[f"ratio_rounds_jit{j}_vs_1"] = res[j]["rounds_mean"] / res[1.0]["rounds_mean"]
    r100 = rand100()
    out["rand100"] = r100
    print("rand", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_jitter.csv", rows)
    with open(DATA / "pairs_jit1.csv", "w", encoding="utf-8") as f:
        f.write("pair,rounds,wait_dev1_ms,wait_dev2_ms\n")
        for i in range(N_PAIR):
            f.write(f"{i + 1},{main_rd[i]},{main_w[i]:.6f},{main_w[N_PAIR + i]:.6f}\n")

    # ---- 図1：ぶつかった回数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bins = np.arange(0, 4001, 100)
    ax.hist(main_rd, bins=bins, color=BLUE, alpha=0.9)
    for v, lab, c in [(m["rounds_q50"], "中央値", INK), (m["rounds_mean"], "平均", ORANGE), (m["rounds_q90"], "90%点", GRAY)]:
        ax.axvline(v, color=c, ls="--", lw=1.2)
        ax.text(v + 40, ax.get_ylim()[1] * (0.9 if lab != "平均" else 0.78), f"{lab}\n{v:,.0f}回" if lab != "平均" else f"{lab}\n{v:,.3f}回",
                fontsize=8.5, color=c)
    ax.set_xlabel("続けてぶつかった回数（最初の1回を含む）"); ax.set_ylabel("組の数（1万組のうち）")
    ax.set_title("準備の時間0〜1ms ですぐ送り直す2台", fontsize=12)
    save(fig, f"a{NO}_rounds_hist.png", SRC + "。100回刻み")

    # ---- 図2：準備の時間の幅と回数 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    js = np.array(JITS)
    ax.plot(js, [r["rounds_mean"] for r in rows], "o-", color=BLUE, ms=7, label="数えた平均")
    jx = np.linspace(0.22, 4.4, 200)
    ax.plot(jx, formula_rounds(jx), color=GRAY, ls="--", lw=1.2, label="目安 1＋(100−100/3)÷(幅²/6)")
    for r in rows:
        ax.annotate(f"{r['rounds_mean']:,.1f}回", (r["jit_ms"], r["rounds_mean"]), textcoords="offset points", xytext=(8, 4),
                    fontsize=8.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(JITS); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.set_xlabel("準備の時間の幅（一様0〜幅 ms、対数の目盛）"); ax.set_ylabel("ぶつかった回数の平均（対数の目盛）")
    ax.legend(fontsize=9, loc="upper right", frameon=False)
    ax.set_title("幅を半分にすると、回数は約4倍", fontsize=12)
    save(fig, f"a{NO}_rounds_by_jitter.png", SRC + "。どの幅も1万組")

    # ---- 図3：待ち（すぐ送り直す と でたらめに0〜100ms） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labs = ["中央値", "平均", "90%点", "99%点"]
    a = [m["wait_q50_ms"], m["wait_mean_ms"], m["wait_q90_ms"], m["wait_q99_ms"]]
    b = [r100["wait_q50_ms"], r100["wait_mean_ms"], r100["wait_q90_ms"], r100["wait_q99_ms"]]
    x = np.arange(4)
    ax.plot(x, a, "o", color=BLUE, ms=9, label="すぐ送り直す（準備0〜1ms）")
    ax.plot(x, b, "s", color=ORANGE, ms=9, label="でたらめに0〜100ms 待つ")
    for i in range(4):
        ax.vlines(x[i], b[i], a[i], color=LIGHT, lw=2, zorder=0)
        ax.text(i + 0.08, a[i], f"{a[i]:,.0f}ms", va="center", fontsize=8.5)
        ax.text(i + 0.08, b[i], f"{b[i]:,.0f}ms", va="center", fontsize=8.5)
    ax.set_yscale("log"); ax.set_ylim(30, 1e5); ax.set_xlim(-0.4, 3.6)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylabel("届くまでの待ち（ms、対数の目盛）")
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    ax.set_title("届くまでの待ち（2台×1万組）", fontsize=12)
    save(fig, f"a{NO}_wait_compare.png", SRC + "（でたらめに待つ決まりは seed 270001）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
