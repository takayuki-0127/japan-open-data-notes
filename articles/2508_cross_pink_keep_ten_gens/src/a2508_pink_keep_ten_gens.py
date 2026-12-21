"""2508 混ざって出る印（赤と白で桃色）では、桃色どうしの子のうち桃色は何%で、桃色だけを選んで残しても、10代のあいだに桃色の割合は上がるのか？（掛け合わせ）

企画143の共通の場（場の種2505）の掛け合わせ（cross）で、色だけを「混ざって出る印」にする（赤0・白1、赤赤＝赤、赤白＝桃、白白＝白）。
始めの40匹は全部桃色。1代ごとに40匹をでたらめに20組（1組4匹、子80匹）にし、桃色の子を優先して40匹を残す
（足りなければ赤・白からでたらめに足す）。親は残らない。10代、10,000回。代ごとに子80匹のうち桃色の割合を数える。
比べる式：桃色どうしの子は 赤1/4・桃1/2・白1/4。
確かめ：赤だけを残す、組を見た目の同じものどうしにする（桃色を残す）。
乱数：置き方ごとに np.random.default_rng(2508) を作り直し、1代ごとに up（10,000, 40）→ uk（10,000, 80, 4特徴, 2）→ ue（10,000, 80）の順に引く。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (cross, field_check, FIELD_EXPECTED, N_TRAITS, KIDS, N_KEEP, RUNS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2508
GENS = 10
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の箱庭の生き物、色だけ混ざって出る印、40匹・20組・子80匹、10,000回（乱数 seed {NO}）"
PINK, RED = "#d9649a", "#c8372d"


def blend_run(keep="pink", pair="random"):
    """keep：残す子の色（"pink" 桃色・"red" 赤）。pair："random" でたらめ、"look" 見た目の同じものどうし"""
    rng = np.random.default_rng(NO)
    g = np.zeros((RUNS, N_KEEP, N_TRAITS, 2), np.int8)
    g[:, :, 0] = [0, 1]
    npair = N_KEEP // 2; nk = npair * KIDS
    ar = np.arange(RUNS)[:, None]
    rec = []
    last_pink_count = None
    for t in range(1, GENS + 1):
        up = rng.random((RUNS, N_KEEP)); uk = rng.random((RUNS, nk, N_TRAITS, 2)); ue = rng.random((RUNS, nk))
        if pair == "random":
            o = np.argsort(up, axis=1)
        else:
            sp = g[..., 0, :].sum(-1)
            o = np.argsort(sp + up * 1e-3, axis=1)
        pa = np.repeat(o[:, 0::2], KIDS, 1); pb = np.repeat(o[:, 1::2], KIDS, 1)
        kid = cross(g[ar, pa], g[ar, pb], uk)
        s = kid[..., 0, :].sum(-1)              # 0 赤・1 桃・2 白
        pink_n = (s == 1).sum(1)
        want = (s == 1) if keep == "pink" else (s == 0)
        o2 = np.argsort(-(want + ue * 1e-3), axis=1)[:, :N_KEEP]
        g = np.take_along_axis(kid, o2[:, :, None, None], 1)
        kept = g[..., 0, :].sum(-1)
        rec.append({"gen": t, "pink": float((s == 1).mean()), "red": float((s == 0).mean()), "white": float((s == 2).mean()),
                    "pink_min_run": float(((s == 1).mean(1)).min()), "pink_max_run": float(((s == 1).mean(1)).max()),
                    "runs_pink_under40": float((pink_n < N_KEEP).mean()),
                    "kept_pink": float((kept == 1).mean())})
        last_pink_count = pink_n
    return rec, last_pink_count


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    pk, pk_cnt10 = blend_run("pink", "random")
    rd, _ = blend_run("red", "random")
    pl, _ = blend_run("pink", "look")
    ps = [r["pink"] for r in pk]
    main_ = {"formula": {"red": 0.25, "pink": 0.5, "white": 0.25},
             "pink_gen1": pk[0]["pink"], "red_gen1": pk[0]["red"], "white_gen1": pk[0]["white"],
             "pink_min_gen": min(ps), "pink_max_gen": max(ps), "pink_mean_10": float(np.mean(ps)),
             "pink_gen10": ps[-1], "pink_gen10_minus_gen1_pt": 100 * (ps[-1] - ps[0]),
             "red_min_gen": min(r["red"] for r in pk), "red_max_gen": max(r["red"] for r in pk),
             "runs_pink_under40_mean": float(np.mean([r["runs_pink_under40"] for r in pk])),
             "kept_pink_mean": float(np.mean([r["kept_pink"] for r in pk])),
             "gen10_pink_count_q05": float(np.quantile(pk_cnt10, 0.05, method="inverted_cdf")),
             "gen10_pink_count_q95": float(np.quantile(pk_cnt10, 0.95, method="inverted_cdf"))}
    out = {"field_check": fc, "main": main_, "keep_pink_by_gen": pk, "keep_red_by_gen": rd, "keep_pink_look_pair_by_gen": pl,
           "keep_pink_look_pair_mean_10": float(np.mean([r["pink"] for r in pl]))}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = [{"gen": a["gen"], "keep_pink_pink": a["pink"], "keep_pink_red": a["red"], "keep_pink_white": a["white"],
             "keep_pink_runs_under40": a["runs_pink_under40"], "keep_pink_kept_pink": a["kept_pink"],
             "look_pair_pink": c["pink"], "keep_red_pink": b["pink"], "keep_red_red": b["red"]}
            for a, b, c in zip(pk, rd, pl)]
    wcsv(RES / "by_gen.csv", rows)
    hist = np.bincount(pk_cnt10, minlength=81)
    wcsv(DATA / "gen10_pink_count.csv", [{"pink_kids_of_80": i, "runs": int(hist[i])} for i in range(81)])

    gens = np.arange(1, GENS + 1)
    # 図1：代ごとの桃色の割合（3つの置き方）
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.plot(gens, [100 * r["pink"] for r in pk], color=PINK, lw=2.2, marker="o", ms=5, label="桃色を残す（でたらめに組む）")
    ax.plot(gens, [100 * r["pink"] for r in pl], color=BLUE, lw=1.4, ls="--", marker="s", ms=4, label="桃色を残す（見た目の同じものどうしで組む）")
    ax.plot(gens, [100 * r["pink"] for r in rd], color=GRAY, lw=1.8, marker="^", ms=5, label="赤を残す（確かめ）")
    ax.axhline(50, color=INK, lw=0.8, ls=":")
    ax.set_xticks(gens)
    ax.set_xlabel("代")
    ax.set_ylabel("子80匹のうち桃色の割合（%、10,000回の平均）")
    ax.set_ylim(0, 60)
    ax.set_title("桃色だけ残しても、子の桃色は10代とも50%のまま")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, f"a{NO}_pink_by_gen.png", SRC + "。点線は50%")

    # 図2：桃色を残すときの子の色の内わけ
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    r_ = np.array([100 * r["red"] for r in pk]); p_ = np.array([100 * r["pink"] for r in pk]); w_ = np.array([100 * r["white"] for r in pk])
    ax.bar(gens, r_, 0.65, color=RED, label="赤（赤赤）")
    ax.bar(gens, p_, 0.65, bottom=r_, color=PINK, label="桃（赤白）")
    ax.bar(gens, w_, 0.65, bottom=r_ + p_, color=LIGHT, label="白（白白）")
    ax.set_xticks(gens)
    ax.set_xlabel("代")
    ax.set_ylabel("子80匹の色の内わけ（%）")
    ax.set_ylim(0, 100)
    ax.set_title("どの代も 赤・桃・白が 1/4・1/2・1/4 のまま")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    save(fig, f"a{NO}_color_mix_by_gen.png", SRC + "。桃色を残す・でたらめに組む", y=-0.08)

    # 図3：10代目の子80匹のうち桃色の数（回ごと）
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xs = np.arange(81)
    m = (xs >= 20) & (xs <= 60)
    ax.bar(xs[m], 100 * hist[m] / RUNS, 0.85, color=PINK)
    ax.axvline(N_KEEP, color=INK, lw=1, ls="--")
    ax.annotate("残す数40匹", (N_KEEP, ax.get_ylim()[1] * 0.8), xytext=(N_KEEP + 7, ax.get_ylim()[1] * 0.8), va="center", fontsize=9, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set_xlabel("10代目の子80匹のうち桃色の数（匹）")
    ax.set_ylabel("回の割合（%）")
    ax.set_title("10代目も、子の桃色の数は80匹の半分（40匹）のまわりに散らばる")
    save(fig, f"a{NO}_gen10_pink_count.png", SRC + "。桃色を残す・でたらめに組む、20〜60匹の範囲")
    print(json.dumps({"all_equal": fc["all_equal"], "main": main_, "look_pair": [r["pink"] for r in pl],
                      "red": [r["pink"] for r in rd]}, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
