"""2514 子を4匹見て全部が強く出る特徴だったとき、親が弱い印を隠し持つ見込みは何%まで下がり、何匹見れば5%を切るのか？（掛け合わせ）

企画143の共通の場（場の種2505）の決まり：見た目は2つの印のうち強い方で決まり、子は親それぞれの2つの印から1つずつを半々で受け取る。
調べる親＝色が（強・弱）の親どうしから生まれ、色の見た目が強い1匹（隠し持つ見込み 2/3）。相手＝色が珍しい見た目（弱・弱）。
子 n 匹が全部強い見た目だったときに、調べる親が弱い印を隠し持つ見込みを式で出し、シミュレーション20万匹で確かめる（場面の種2514）。
乱数の引く順番：調べる親の2つの印（20万×2）→ 子12匹が調べる親から弱い印を受け取るか（20万×12）→
  確かめ（相手が（強・弱））の子12匹が相手から弱い印を受け取るか（20万×12）。
確かめ：相手が（強・弱）（子が強い見た目の割合 3/4）、調べる親が野生（見込み 0.4）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, FIELD_EXPECTED, posterior_carrier, carrier_given_strong, P_WEAK,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2514）"
SEED = 2514
N = 200000
NMAX = 12
SIM_N = (1, 2, 3, 4, 5, 6, 8)


def first_below(prior, q, th=0.05):
    return int(next(k for k in range(200) if posterior_carrier(k, prior=prior, q_strong=q) < th))


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("field_check", fc["all_equal"], round(time.time() - t0, 1))

    # ---- 式 ----
    cases = {
        "partner_rare": dict(prior=2 / 3, q=0.5, label="相手が珍しい見た目（弱・弱）"),
        "partner_carrier": dict(prior=2 / 3, q=0.75, label="相手が（強・弱）"),
        "wild_prior": dict(prior=carrier_given_strong(P_WEAK), q=0.5, label="調べる親が野生（見込み0.4）、相手が珍しい見た目"),
    }
    formula = {}
    for k, c in cases.items():
        formula[k] = dict(label=c["label"], prior=c["prior"], q_strong=c["q"],
                          by_n=[posterior_carrier(n, prior=c["prior"], q_strong=c["q"]) for n in range(0, 21)],
                          first_below_5pct=first_below(c["prior"], c["q"]),
                          first_below_1pct=first_below(c["prior"], c["q"], 0.01))

    # ---- シミュレーション ----
    rng = np.random.default_rng(SEED)
    par = (rng.random((N, 2)) < 0.5).astype(np.int8)     # （強・弱）どうしの子の色の印（0 強・1 弱）
    look_strong = ~(par == 1).all(1)
    carry = (par == 1).any(1)
    pass_weak = rng.random((N, NMAX)) < 0.5              # 隠し持つなら1匹ごとに1/2で弱い印を渡す
    weak_kid = pass_weak & carry[:, None]                 # 相手（弱・弱）は必ず弱い印を渡すので、子が珍しい見た目になる
    partner_weak = rng.random((N, NMAX)) < 0.5            # 確かめ：相手（強・弱）が弱い印を渡すか
    weak_kid_c = weak_kid & partner_weak
    sim = []
    for n in range(0, NMAX + 1):
        ok = look_strong & ~weak_kid[:, :n].any(1)
        okc = look_strong & ~weak_kid_c[:, :n].any(1)
        sim.append(dict(n=n, formula=posterior_carrier(n), sim=float(carry[ok].mean()), n_left=int(ok.sum()),
                        n_left_carrier=int((ok & carry).sum()), n_left_clean=int((ok & ~carry).sum()),
                        formula_partner_carrier=posterior_carrier(n, q_strong=0.75), sim_partner_carrier=float(carry[okc].mean()),
                        n_left_partner_carrier=int(okc.sum())))
    n_strong = int(look_strong.sum())
    sim_info = dict(n_parents=N, n_look_strong=n_strong, share_look_strong=float(look_strong.mean()),
                    prior_sim=float(carry[look_strong].mean()))
    print("sim", round(time.time() - t0, 1))

    main_ = dict(n4=posterior_carrier(4), n5=posterior_carrier(5), n6=posterior_carrier(6),
                 drop_point_n0_to_n4=100 * (posterior_carrier(0) - posterior_carrier(4)),
                 ratio_n4_over_n0=posterior_carrier(4) / posterior_carrier(0),
                 first_below_5pct=formula["partner_rare"]["first_below_5pct"],
                 sim_n4=sim[4]["sim"], sim_n5=sim[5]["sim"], sim_n6=sim[6]["sim"],
                 likelihood_all_strong_n4_if_carrier=0.5 ** 4,
                 share_all_strong_n4=(2 / 3) * 0.5 ** 4 + 1 / 3)
    out = {"field_check": fc, "main": main_, "formula": formula, "sim_info": sim_info, "sim": sim}
    with open(RES / "a2514_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            ks = list(rows[0].keys()); w = csv.writer(f, lineterminator="\n"); w.writerow(ks)
            for x in rows:
                w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])
    wcsv(RES / "sim_by_n.csv", sim)
    wcsv(DATA / "formula_by_n.csv",
         [dict(n=n, partner_rare=formula["partner_rare"]["by_n"][n], partner_carrier=formula["partner_carrier"]["by_n"][n],
               wild_prior=formula["wild_prior"]["by_n"][n]) for n in range(0, 21)])

    # ---- 図1：見込みの下がり方（式） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(0, 21)
    for k, col, mk in [("partner_rare", BLUE, "o"), ("partner_carrier", ORANGE, "s"), ("wild_prior", GREEN, "^")]:
        y = 100 * np.array(formula[k]["by_n"])
        ax.plot(x, y, marker=mk, ms=4, color=col, label=formula[k]["label"] + f"：{formula[k]['first_below_5pct']}匹で5%未満")
    ax.axhline(5, color=INK, ls="--", lw=0.8); ax.text(9.3, 5.6, "5%", va="bottom", fontsize=9)
    y4 = 100 * posterior_carrier(4)
    ax.annotate(f"4匹で {y4:.2f}%", xy=(4, y4), xytext=(6.5, 30), fontsize=9.5, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax.set_xticks(range(0, 21, 2)); ax.set_xlim(-0.3, 21)
    ax.set_ylim(0, 72); ax.set_xlabel("見た子の数（全部が強い見た目）"); ax.set_ylabel("弱い印を隠し持つ見込み（%）")
    ax.set_title("子が全部強い見た目なら見込みは下がるが、5%を切る数は相手しだい", fontsize=12)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a2514_posterior_by_n.png", SRC + "。式の値", y=-0.03)

    # ---- 図2：式とシミュレーション ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.arange(len(SIM_N))
    fv = [100 * posterior_carrier(n) for n in SIM_N]; sv = [100 * sim[n]["sim"] for n in SIM_N]
    ax.bar(xs - 0.18, fv, 0.36, color=LIGHT, label="式")
    ax.bar(xs + 0.18, sv, 0.36, color=BLUE, label="シミュレーション（20万匹）")
    for i in range(len(SIM_N)):
        ax.text(xs[i] + 0.18, sv[i] + 0.8, f"{sv[i]:.2f}", ha="center", fontsize=8.5)
    ax.axhline(5, color=INK, ls="--", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels([f"{n}匹" for n in SIM_N]); ax.set_ylim(0, 55)
    ax.set_xlabel("見た子の数（全部が強い見た目）"); ax.set_ylabel("隠し持つ見込み（%）")
    ax.set_title("相手が珍しい見た目のとき：式とシミュレーションはよく合う", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a2514_formula_vs_sim.png", SRC, y=-0.03)

    # ---- 図3：残った親の内わけ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ns = np.arange(0, 9)
    cl = np.array([sim[n]["n_left_clean"] for n in ns]); ca = np.array([sim[n]["n_left_carrier"] for n in ns])
    ax.bar(ns, cl / 1000, color=GRAY, label="隠し持たない親")
    ax.bar(ns, ca / 1000, bottom=cl / 1000, color=ORANGE, label="隠し持つ親")
    for n in ns:
        ax.text(n, (cl[n] + ca[n]) / 1000 + 2, f"{100 * ca[n] / (cl[n] + ca[n]):.1f}%", ha="center", fontsize=8.5, color=ORANGE)
    ax.set_xticks(ns); ax.set_xlabel("見た子の数（全部が強い見た目だった親だけを残す）")
    ax.set_ylabel("残った親の数（千匹）"); ax.set_ylim(0, 165)
    ax.set_title("隠し持つ親は1匹見るごとに半分に減り、隠し持たない親は減らない", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a2514_left_parents.png", SRC + "。数字は残った親のうち隠し持つ親の割合", y=-0.03)

    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
