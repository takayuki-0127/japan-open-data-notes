"""2648 倒す時間を平均の1.8秒と置いた式の見込みは、倒す時間が右に長く散らばる人で、上限で出なかった数をどれだけ少なく見るのか？（敵の出る間隔）

企画154の共通の場（場の種2637）の10,000回をそのまま使う（場面で新しく乱数を引かない。場面の種2648は使わない）。
一定2秒・上限20・倒す時間の平均1.8秒。
  式の見込み：出る速さ0.5体/秒が倒す速さ1/1.8体/秒より小さいので、上限で出なかった数は0体（式どおり）
  左右対称の山（既定）：1.8×max(1＋0.2z, 0.2)
  右に長い形：1.8×exp(σz−σ²/2)、σ＝√ln(1＋CV²)、CV＝1.0（平均1.8秒のまま、中央値1.273秒）
上限20 では値が小さいので、上限10 の値も主な結果に並べる。
確かめ：CV0.5・1.5、上限30、でたらめの出方（平均2秒）。
"""
import gc
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, spawn_random, kill_sym, kill_right, run_drop, count_stats, field_check,
                    q_inv, round_half_up, FIELD_EXPECTED, T_PLAY, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2648）。企画154の共通の場（乱数 seed 2637）"
T = T_PLAY
MU = 1.8
SHAPES = (("sym", "左右対称の山"), ("right05", "右に長い形 CV0.5"), ("right10", "右に長い形 CV1.0"), ("right15", "右に長い形 CV1.5"))


def kill_of(F, shape):
    if shape == "sym":
        return kill_sym(F, MU)
    return kill_right(F, MU, {"right05": 0.5, "right10": 1.0, "right15": 1.5}[shape])


def mean_count_fast(r):
    """時間で平均した同時にいる数＝（出た敵が0〜600秒の中でいた時間の合計）÷600（count_stats の mean と同じ量）"""
    A, D = r["A"], r["D"]
    valid = (A < T) & (D > A)
    return np.where(valid, np.minimum(D, T) - np.where(valid, A, 0.0), 0.0).sum(1) / T


def one(A, S, cap, with_stats):
    r = run_drop(A, S, cap)
    b = r["blocked"]
    o = {"cap": cap, "blocked": float(b.mean()), "share_any": float((b > 0).mean() * 100),
         "blocked_given_any": float(b[b > 0].mean()) if (b > 0).any() else 0.0,
         "p90": float(q_inv(b, 0.9)), "p99": float(q_inv(b, 0.99)), "max_blocked": int(b.max()),
         "S_mean": float(S.mean()), "S_median": float(np.median(S)),
         "S_share_over_4s": float((S > 4.0).mean() * 100)}
    if with_stats:
        st = count_stats(r["A"], r["D"], minutes=False)
        o.update({"mean_count": float(st["mean"].mean()), "max_count": float(st["max"].mean())})
    else:
        o.update({"mean_count": float(mean_count_fast(r).mean()), "max_count": None})
    return o, b.copy()


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    del F["place"], F["pos"]   # この記事では出る場所・遊ぶ人の場所を使わない（メモリを軽くする）
    gc.collect()
    C = spawn_const(F)
    out["formula"] = {"spawn_rate": 0.5, "kill_rate": 1 / MU, "blocked_formula": 0.0}

    rows, per_play, kill_hist = [], {}, {}
    hbins = np.arange(0, 12.01, 0.2)
    for shape, label in SHAPES:
        S = kill_of(F, shape)
        h, _ = np.histogram(S[:, :300].ravel(), bins=hbins)
        kill_hist[shape] = h / S[:, :300].size
        for cap in (20, 10, 30):
            o, b = one(C, S, cap, with_stats=cap in (20, 10))
            rows.append({"spawn": "const", "shape": shape, "label": label, **o})
            if shape in ("sym", "right10") and cap in (20, 10):
                per_play[(shape, cap)] = b
        del S
        gc.collect()
    R = spawn_random(F)
    for shape in ("sym", "right10"):
        o, _ = one(R, kill_of(F, shape), 20, with_stats=False)
        rows.append({"spawn": "random", "shape": shape, "label": dict(SHAPES)[shape], **o})
        gc.collect()
    del R

    def pick(shape, cap, spawn="const"):
        return next(x for x in rows if x["shape"] == shape and x["cap"] == cap and x["spawn"] == spawn)
    main_ = {"cap20_sym": pick("sym", 20), "cap20_right10": pick("right10", 20),
             "cap10_sym": pick("sym", 10), "cap10_right10": pick("right10", 10)}
    main_["cap20_under_by_formula"] = main_["cap20_right10"]["blocked"] - out["formula"]["blocked_formula"]
    main_["cap10_under_by_formula"] = main_["cap10_right10"]["blocked"] - out["formula"]["blocked_formula"]
    out["main"] = main_
    out["all"] = rows

    with open(RES / "a2648_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_shape_cap.csv", "w", encoding="utf-8") as f:
        ks = ["spawn", "shape", "label", "cap", "blocked", "share_any", "blocked_given_any", "p90", "p99", "max_blocked",
              "mean_count", "max_count", "S_mean", "S_median", "S_share_over_4s"]
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x[k] is None else (f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k])) for k in ks) + "\n")
    with open(DATA / "plays_blocked.csv", "w", encoding="utf-8") as f:
        f.write("play,sym_cap20,right10_cap20,sym_cap10,right10_cap10\n")
        cols = [("sym", 20), ("right10", 20), ("sym", 10), ("right10", 10)]
        for i in range(F["N"]):
            f.write(f"{i + 1}," + ",".join(str(per_play[c][i]) for c in cols) + "\n")
    with open(DATA / "kill_time_hist.csv", "w", encoding="utf-8") as f:
        f.write("sec_from,sec_to," + ",".join(s for s, _ in SHAPES) + "\n")
        for j in range(len(hbins) - 1):
            f.write(f"{hbins[j]:.1f},{hbins[j + 1]:.1f}," + ",".join(f"{kill_hist[s][j]:.6f}" for s, _ in SHAPES) + "\n")

    # ---- 図1：回ごとの出なかった数の分かれ方（右に長い形 CV1.0、上限20 と10） ----
    edges = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 10 ** 6)]
    names = ["0体", "1〜2体", "3〜5体", "6〜10体", "11〜20体", "21体以上"]
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    ix = np.arange(len(edges)); w = 0.38
    for k, (cap, col) in enumerate(((20, BLUE), (10, ORANGE))):
        b = per_play[("right10", cap)]
        v = [((b >= lo) & (b <= hi)).mean() * 100 for lo, hi in edges]
        ax.bar(ix + (k - 0.5) * w, v, w, color=col, label=f"上限{cap}（平均{main_[f'cap{cap}_right10']['blocked']:.3f}体）")
        for j, vv in enumerate(v):
            ax.text(ix[j] + (k - 0.5) * w, vv + 1, f"{vv:.2f}%", ha="center", fontsize=7.5)
    ax.set_xticks(ix); ax.set_xticklabels(names)
    ax.set_ylim(0, 105)
    ax.set_xlabel("1回（10分）で上限のために出なかった数"); ax.set_ylabel("回の割合（%、10,000回のうち）")
    ax.set_title("右に長い形（CV1.0・平均1.8秒）で出なかった数の分かれ方")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, "a2648_blocked_dist.png", SRC)

    # ---- 図2：形と上限ごとの出なかった数の平均 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    caps = (10, 20, 30); cols = (ORANGE, BLUE, GRAY)
    ix = np.arange(len(SHAPES)); w = 0.26
    top = max(pick(s, c)["blocked"] for s, _ in SHAPES for c in caps)
    for k, (cap, col) in enumerate(zip(caps, cols)):
        v = [pick(s, cap)["blocked"] for s, _ in SHAPES]
        ax.bar(ix + (k - 1) * w, v, w, color=col, label=f"上限{cap}")
        for j, vv in enumerate(v):
            ax.text(ix[j] + (k - 1) * w, vv + top * 0.015, f"{round_half_up(vv, 3):.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(ix); ax.set_xticklabels([lb for _, lb in SHAPES], fontsize=9)
    ax.set_ylim(0, top * 1.15)
    ax.set_xlabel("倒す時間の形（どれも平均1.8秒）"); ax.set_ylabel("上限で出なかった数（体、10,000回の平均）")
    ax.set_title("式の見込みは0体。形と上限ごとの、上限で出なかった数")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2648_blocked_by_shape_cap.png", SRC)

    # ---- 図3：倒す時間の形 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    mid = (hbins[:-1] + hbins[1:]) / 2
    ax.plot(mid, kill_hist["sym"] / 0.2, color=GRAY, lw=1.8, label="左右対称の山（既定）")
    ax.plot(mid, kill_hist["right10"] / 0.2, color=ORANGE, lw=1.8, label="右に長い形 CV1.0")
    ax.axvline(MU, color=INK, lw=1, ls="--", label="平均1.8秒")
    ax.axvline(2.0, color=BLUE, lw=1, ls=":", label="出る間隔2秒")
    ax.set_xlim(0, 8)
    ax.set_xlabel("1体を倒す時間（秒）"); ax.set_ylabel("割合（1秒あたり）")
    ax.set_title(f"平均が同じ1.8秒の2つの形（4秒を超える敵は右に長い形で{main_['cap20_right10']['S_share_over_4s']:.2f}%）")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, "a2648_kill_time_shape.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
