"""2506 見た目で強く出る特徴の親を選んで掛け合わせると、相手が弱い印を隠し持つ割合しだいで、珍しい特徴の子の割合は4分の1からどれだけ下がるのか？（掛け合わせ）

企画143の共通の場（場の種2505）の始めの40匹（start_pool、10,000回分）から、回ごとに色の見た目が強い最初の1匹を相手に選び、
色が（強・弱）と分かっている親と掛け合わせて子4匹を作る。相手が弱い印を隠し持っていた割合と、色の珍しい子の割合を数える。
比べる式：h＝2p(1−p)/(1−p²)、子の割合＝h/4。両方とも見た目で選んだ野生なら h²/4。
確かめ：両方とも野生（2匹目＝色の見た目が強い2匹目）、野生の弱い印の割合 p＝0.05・0.1・0.5（start_pool(p_weak=p)）。
乱数：np.random.default_rng(2506)。主の子4匹 → 両方とも野生の子4匹 → p＝0.05・0.1・0.5 の子4匹 の順に（10,000, 4, 4特徴, 2）を引く。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (cross, is_rare, make_freqs, start_pool, carrier_given_strong, field_check, FIELD_EXPECTED,
                    N_TRAITS, KIDS, RUNS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2506
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の箱庭の生き物、共通の場の始めの40匹（乱数 seed 2505）から相手を選び、子4匹（乱数 seed {NO}）"
FR = make_freqs()


def nth_strong(pool, k):
    """回ごとに、色の見た目が強い k 番目（1始まり）の1匹の番号"""
    strong = ~is_rare(pool, FR)[..., 0]
    return np.argmax(np.cumsum(strong, 1) >= k, 1)


def kids_of(A, B, rng):
    """A・B（10,000, 4特徴, 2）を掛け合わせた子4匹の、色の珍しい見た目（10,000, 4）"""
    u = rng.random((RUNS, KIDS, N_TRAITS, 2))
    kid = cross(np.broadcast_to(A[:, None], (RUNS, KIDS, N_TRAITS, 2)), np.broadcast_to(B[:, None], (RUNS, KIDS, N_TRAITS, 2)), u)
    return is_rare(kid, FR)[..., 0]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    rng = np.random.default_rng(NO)
    known = np.zeros((N_TRAITS, 2), np.int8); known[0] = [0, 1]
    pool = start_pool()
    ar = np.arange(RUNS)
    i1 = nth_strong(pool, 1)
    B = pool[ar, i1]
    A = np.broadcast_to(known, B.shape)
    rr = kids_of(A, B, rng)
    carrier = (B[:, 0, :] == 1).any(-1)
    p = 0.25
    h = carrier_given_strong(p)
    main_ = {
        "p_weak": p, "h_formula": h, "rate_formula": h / 4, "base_rate": 0.25,
        "drop_pt_formula": 100 * (0.25 - h / 4), "ratio_formula": (h / 4) / 0.25,
        "h_sim": float(carrier.mean()), "rate_sim": float(rr.mean()),
        "drop_pt_sim": 100 * (0.25 - float(rr.mean())), "ratio_sim": float(rr.mean()) / 0.25,
        "rate_if_carrier": float(rr[carrier].mean()), "rate_if_not_carrier": float(rr[~carrier].mean()),
        "at_least_one_of4_sim": float(rr.any(1).mean()),
        "at_least_one_of4_formula": h * (1 - 0.75 ** 4),
        "partner_index_mean": float(i1.mean() + 1),
    }
    # 両方とも野生（2匹目は色の見た目が強い2匹目）
    B2 = pool[ar, nth_strong(pool, 2)]
    rr2 = kids_of(B, B2, rng)
    c2 = (B2[:, 0, :] == 1).any(-1)
    both = {"formula": h ** 2 / 4, "sim": float(rr2.mean()), "both_carrier_sim": float((carrier & c2).mean()),
            "both_carrier_formula": h ** 2, "ratio_formula": (h ** 2 / 4) / 0.25}
    sweep = []
    for pw in (0.05, 0.1, 0.25, 0.5):
        if pw == 0.25:
            hs, rs = main_["h_sim"], main_["rate_sim"]
        else:
            pl = start_pool(p_weak=pw)
            Bp = pl[ar, nth_strong(pl, 1)]
            rp = kids_of(np.broadcast_to(known, Bp.shape), Bp, rng)
            hs, rs = float((Bp[:, 0, :] == 1).any(-1).mean()), float(rp.mean())
        hf = carrier_given_strong(pw)
        sweep.append({"p_weak": pw, "h_formula": hf, "rate_formula": hf / 4, "h_sim": hs, "rate_sim": rs,
                      "drop_pt_formula": 100 * (0.25 - hf / 4), "ratio_formula": hf})
    out = {"field_check": fc, "main": main_, "both_wild": both, "sweep_p": sweep}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "sweep_p.csv", sweep)
    cnt = rr.sum(1)
    dist = [{"rare_kids": c, "carrier_share": float(((cnt == c) & carrier).mean()), "not_carrier_share": float(((cnt == c) & ~carrier).mean())}
            for c in range(KIDS + 1)]
    wcsv(RES / "count_dist.csv", dist)
    with open(DATA / "runs_partner.csv", "w", encoding="utf-8") as f:
        f.write("run,partner_no,partner_color_a,partner_color_b,rare_kids_of_4\n")
        for i in range(RUNS):
            f.write(f"{i + 1},{int(i1[i]) + 1},{int(B[i, 0, 0])},{int(B[i, 0, 1])},{int(cnt[i])}\n")
    ps = np.round(np.arange(0.01, 0.61, 0.01), 2)
    wcsv(DATA / "curve_p.csv", [{"p_weak": float(q), "h_formula": carrier_given_strong(q), "rate_formula": carrier_given_strong(q) / 4} for q in ps])

    # 図1：3つの置き方の珍しい子の割合
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labels = ["相手も（強・弱）と\n分かっている", "相手＝手もとの\n見た目が強い1匹", "両方とも手もとの\n見た目が強い1匹"]
    fval = [25.0, 100 * h / 4, 100 * h ** 2 / 4]
    sval = [None, 100 * main_["rate_sim"], 100 * both["sim"]]
    x = np.arange(3)
    ax.bar(x - 0.2, fval, 0.4, color=LIGHT, label="式（1/4、h/4、h²/4）")
    ax.bar(x[1:] + 0.2, sval[1:], 0.4, color=BLUE, label="10,000回の掛け合わせ")
    for i, v in enumerate(fval):
        ax.text(i - 0.2, v + 0.5, f"{v:.2f}", ha="center", fontsize=9)
    for i in (1, 2):
        ax.text(i + 0.2, sval[i] + 0.5, f"{sval[i]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("色の珍しい子の割合（%）")
    ax.set_ylim(0, 29)
    ax.set_title("相手を見た目で選ぶと、珍しい子は1/4から下がる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_rate_three_ways.png", SRC + "。h＝相手が弱い印を隠し持つ割合（式0.4）")

    # 図2：野生の弱い印の割合と子の割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(ps, [100 * carrier_given_strong(q) / 4 for q in ps], color=BLUE, lw=2, label="式 h/4（h＝2p(1−p)/(1−p²)）")
    ax.axhline(25, color=GRAY, ls="--", lw=1.2, label="相手が（強・弱）と分かっているとき 25%")
    ax.scatter([s["p_weak"] for s in sweep], [100 * s["rate_sim"] for s in sweep], color=ORANGE, zorder=5, s=36, label="10,000回の掛け合わせ")
    for s in sweep:
        ax.annotate(f"{100 * s['rate_sim']:.2f}%", (s["p_weak"], 100 * s["rate_sim"]), xytext=(4, -13), textcoords="offset points", fontsize=9)
    ax.set_xlabel("野生の1つの印が弱く出る印である割合 p")
    ax.set_ylabel("色の珍しい子の割合（%）")
    ax.set_ylim(0, 28); ax.set_xlim(0, 0.62)
    ax.set_title("弱い印が少ない場ほど、見た目が強い相手は隠し持たない")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, f"a{NO}_rate_by_p.png", SRC + "。p＝0.25 が共通の場、ほかは確かめ")

    # 図3：相手が隠し持つか別の、4匹のうち珍しい子の数
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xs = np.arange(KIDS + 1)
    a_ = np.array([100 * d["not_carrier_share"] for d in dist]); b_ = np.array([100 * d["carrier_share"] for d in dist])
    ax.bar(xs, a_, 0.6, color=GRAY, label="相手が隠し持っていない（強・強）")
    ax.bar(xs, b_, 0.6, bottom=a_, color=BLUE, label="相手が隠し持つ（強・弱）")
    for i in xs:
        ax.text(i, a_[i] + b_[i] + 1, f"{a_[i] + b_[i]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{c}匹" for c in xs])
    ax.set_xlabel("4匹のうち色の珍しい子の数")
    ax.set_ylabel("回の割合（%）")
    ax.set_ylim(0, 85)
    ax.set_title("6割ほどの回は相手が隠し持たず、珍しい子は出ない")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_count_by_partner.png", SRC)
    print(json.dumps({"all_equal": fc["all_equal"], "main": main_, "both": both, "sweep": sweep}, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
