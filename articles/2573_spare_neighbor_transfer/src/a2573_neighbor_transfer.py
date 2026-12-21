"""2573 足りない拠点へ隣の拠点から1日で回す決まりを入れると、分けて置くときより予備の合計は何%減り、1か所にまとめるときとの差はどれだけ残るのか？（予備の置き分け）

企画148の共通の場（場の種2565）。16拠点を輪に並べ（S01 の隣は S02 と S16）、どの拠点も同じ S を持つ。
その日の終わりに、S01 から順に、待ちのある拠点は右隣（番号＋1）→左隣（番号−1）の順で、隣の手元のうち
「残す数」（既定3個）を超える分から待ちの数まで回してもらう。回した品は次の日の朝に届く。
拠点と日の足りない日が2% 以下になるいちばん小さい S をシミュレーション（360日を1,000回）で探す（式はない）。
既定の決まりは common.simulate(transfer_keep=3) と同じ。順や向きを変える確かめのため、同じ作りの関数をこのファイルに書いた。
場を作り直す確かめだけ make_demand(seed=257301〜257305) を使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, need_S, short_rate, short_days, simulate, field_check, _pmf, FIELD_EXPECTED,
                    N_SITES, MU, LEAD, REVIEW, WARM, DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2573
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"
S_RANGE = list(range(12, 21))
S_VAR = list(range(14, 19))                  # 確かめの置き方で流す S（1%・2%・5% の境が入る範囲）


def sim_transfer(dem, S, keep=3, dirs=(1, -1), start=0, lead=LEAD, review=REVIEW, rule="fixed"):
    """隣から回す決まりのシミュレーション。
    rule="fixed"（この記事の主な決まり）：待ちの数から、その日にすでに回してもらった数を引いた残りまでを、次の隣から回してもらう
      （右隣と左隣から合わせて待ちの数まで）。
    rule="common"：common.simulate(transfer_keep=keep) と同じ作り。待ちの数を回してもらう前の値のまま使うので、
      右隣と左隣のそれぞれから待ちの数まで回してもらえる（合わせて待ちの数の2倍まで）。
    dirs：見る隣の順（+1＝右隣、−1＝左隣）。start：回す順を始める拠点の添字（そこから番号の順に回る）。
    返り値：足りない日 (years, DAYS, n) bool と、回した数の合計（日0〜359）"""
    Y, J, n = dem.shape
    Sv = np.full(n, S, dtype=np.int64)
    net = np.tile(Sv, (Y, 1)).astype(np.int64)
    pipe = np.zeros((Y, J + lead + 2, n), dtype=np.int64)
    onway = np.zeros((Y, n), dtype=np.int64)
    short = np.zeros((Y, DAYS, n), dtype=bool)
    moved = 0
    order = [(start + t) % n for t in range(n)]
    for j in range(J):
        a = j - WARM
        net += pipe[:, j]; onway -= pipe[:, j]
        if (a % 7) in review:
            q = np.maximum(Sv[None, :] - (net + onway), 0)
            pipe[:, j + lead] += q; onway += q
        net -= dem[:, j]
        if a >= 0:
            short[:, a] = net < 0
        got = np.zeros((Y, n), dtype=np.int64)
        for i in order:
            for dd in dirs:
                nb = (i + dd) % n
                need = np.maximum(-net[:, i] - (got[:, i] if rule == "fixed" else 0), 0)
                give = np.minimum(need, np.maximum(net[:, nb] - keep, 0))
                net[:, nb] -= give; got[:, i] += give
                pipe[:, j + 1, i] += give; onway[:, i] += give
                if a >= 0:
                    moved += int(give.sum())
    return short, moved


def find_S(rates, target):
    ok = [S for S, v in rates.items() if v <= target * 100]
    return min(ok) if ok else None


def lin2(r, S):
    """割合が2% をはさむ S−1 と S を直線で結び、2% になる S（整数でない）"""
    a, b = r[S - 1], r[S]
    return (S - 1) + (a - 2.0) / (a - b)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand()
    S1, Sp = need_S(MU), need_S(MU * N_SITES)

    # ---- 主な比べ：残す数3、右隣→左隣、S01 から（両隣から合わせて待ちの数まで） ----
    rates, moved, by_site = {}, {}, {}
    for S in S_RANGE:
        sh, mv = sim_transfer(dem, S, keep=3)
        rates[S] = 100 * float(sh.mean())
        moved[S] = mv
        by_site[S] = (100 * sh.mean(axis=(0, 1))).tolist()
    S9 = find_S(rates, 0.02)
    sh9, _ = sim_transfer(dem, S9, keep=3)
    any9 = 100 * float(sh9.any(axis=2).mean())
    del sh9
    # common.simulate(transfer_keep=3) の作り（両隣それぞれから待ちの数まで）
    rates_c, moved_c = {}, {}
    for S in S_RANGE:
        sh, mv = sim_transfer(dem, S, keep=3, rule="common")
        rates_c[S] = 100 * float(sh.mean()); moved_c[S] = mv
    Sc9 = find_S(rates_c, 0.02)
    same_as_common = bool(np.array_equal(simulate(dem, Sc9, transfer_keep=3)["short"],
                                         sim_transfer(dem, Sc9, keep=3, rule="common")[0]))
    sep_rates = {S: 100 * float(short_days(dem, S).mean()) for S in S_RANGE}
    sep_form = {S: 100 * short_rate(S, MU) for S in S_RANGE}
    sep17_any = 100 * float(short_days(dem, S1).any(axis=2).mean())
    p_day_gt3 = 100 * float(1 - _pmf(MU, 3).sum())
    p_day_gt2 = 100 * float(1 - _pmf(MU, 2).sum())
    need_total = float(dem[:, WARM:].sum())
    main_ = {
        "keep": 3, "p_one_day_need_gt3_pct": p_day_gt3, "p_one_day_need_gt2_pct": p_day_gt2,
        "rate_by_S_pct": {str(S): rates[S] for S in S_RANGE},
        "S_site": S9, "rate_at_S_pct": rates[S9], "rate_at_S_minus1_pct": rates[S9 - 1],
        "total": N_SITES * S9, "sep_S_site": S1, "sep_total": N_SITES * S1, "pool_S": Sp,
        "cut_pct_vs_sep": 100 * (1 - N_SITES * S9 / (N_SITES * S1)),
        "gap_vs_pool": N_SITES * S9 - Sp, "ratio_vs_pool": N_SITES * S9 / Sp,
        "rate_cut_at_sepS_pct_points": sep_rates[S1] - rates[S1],
        "S_line_2pct_transfer": lin2(rates, S9), "S_line_2pct_sep_formula": lin2(sep_form, S1),
        "rate_cut_at_sepS_rel_pct": 100 * (1 - rates[S1] / sep_rates[S1]),
        "moved_per_site_day_at_S": moved[S9] / (dem.shape[0] * DAYS * N_SITES),
        "moved_share_of_need_pct_at_S": 100 * moved[S9] / need_total,
        "moved_share_of_need_pct_S16": 100 * moved[16] / need_total,
        "any_site_short_at_S_pct": any9, "sep_any_site_short_S17_pct": sep17_any,
        "by_site_rate_at_S_min_pct": min(by_site[S9]), "by_site_rate_at_S_max_pct": max(by_site[S9]),
        "sep_rate_sim_by_S_pct": {str(S): sep_rates[S] for S in S_RANGE},
        "sep_rate_formula_by_S_pct": {str(S): sep_form[S] for S in S_RANGE},
        "common_rule": {"rate_by_S_pct": {str(S): rates_c[S] for S in S_RANGE}, "S_site": Sc9, "total": N_SITES * Sc9,
                        "cut_pct_vs_sep": 100 * (1 - Sc9 / S1), "gap_vs_pool": N_SITES * Sc9 - Sp,
                        "ratio_vs_pool": N_SITES * Sc9 / Sp,
                        "moved_share_of_need_pct_S16": 100 * moved_c[16] / need_total,
                        "same_as_common_simulate": same_as_common},
    }
    out["main"] = main_
    print("main", round(time.time() - t0, 1), S9, rates[S9], Sc9)

    # ---- 確かめ：残す数・向き・順 ----
    var_defs = [("残す数3・右隣→左隣・S01から（主な比べ）", dict(keep=3)),
                ("残す数1", dict(keep=1)), ("残す数5", dict(keep=5)),
                ("右隣だけ", dict(keep=3, dirs=(1,))), ("左隣→右隣", dict(keep=3, dirs=(-1, 1))),
                ("S09から回す", dict(keep=3, start=8))]
    var = []
    for name, kw in var_defs:
        rr = rates if name.startswith("残す数3・") else {S: 100 * float(sim_transfer(dem, S, **kw)[0].mean()) for S in S_VAR}
        s2, s1_, s5 = find_S(rr, 0.02), find_S(rr, 0.01), find_S(rr, 0.05)
        var.append({"variant": name, "rate_S15_pct": rr[15], "rate_S16_pct": rr[16], "rate_S17_pct": rr[17],
                    "S_2pct": s2, "total_2pct": N_SITES * s2, "cut_pct_vs_sep_2pct": 100 * (1 - s2 / S1),
                    "S_1pct": s1_, "S_5pct": s5})
        print(name, round(time.time() - t0, 1))
    out["variants"] = var

    # ---- 確かめ：上限1%・5%（分けて置く・まとめる・隣から回す） ----
    tg = []
    for t in (0.01, 0.02, 0.05):
        a = need_S(MU, target=t); b = need_S(MU * N_SITES, target=t); c = find_S(rates, t); cc = find_S(rates_c, t)
        tg.append({"target_pct": 100 * t, "sep_S_site": a, "sep_total": N_SITES * a, "pool_S": b,
                   "transfer_S_site": c, "transfer_total": N_SITES * c, "cut_pct_vs_sep": 100 * (1 - c / a),
                   "gap_vs_pool": N_SITES * c - b, "ratio_vs_pool": N_SITES * c / b,
                   "common_rule_S_site": cc, "common_rule_cut_pct_vs_sep": 100 * (1 - cc / a)})
    out["targets"] = tg

    # ---- 確かめ：場を作り直す ----
    rs = []
    for kk in range(1, 6):
        d2 = make_demand(seed=NO * 100 + kk)
        r = {"seed": NO * 100 + kk}
        for S in (16, 17):
            r[f"rate_S{S}_pct"] = 100 * float(sim_transfer(d2, S, keep=3)[0].mean())
        rs.append(r)
        del d2
    out["reseed"] = rs
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[c]:.6f}" if isinstance(x[c], float) else str(x[c]) for c in ks) + "\n")
    wcsv(RES / "variants.csv", var)
    wcsv(RES / "targets.csv", tg)
    wcsv(RES / "reseed.csv", rs)
    curve = [{"S_site": S, "transfer_sim_pct": rates[S], "common_rule_sim_pct": rates_c[S], "sep_sim_pct": sep_rates[S],
              "sep_formula_pct": sep_form[S]} for S in S_RANGE]
    wcsv(DATA / "rate_by_S.csv", curve)
    totals = [{"way": "分けて置く", "S_site": S1, "total": N_SITES * S1},
              {"way": "隣から回す（残す数3・両隣で合わせて待ちの数まで）", "S_site": S9, "total": N_SITES * S9},
              {"way": "隣から回す（共通の場のコードの作り・両隣それぞれ待ちの数まで）", "S_site": Sc9, "total": N_SITES * Sc9},
              {"way": "1か所にまとめる", "S_site": Sp, "total": Sp}]
    wcsv(DATA / "totals.csv", totals)

    # ---- 図1：S と足りない日の割合 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    x = np.array(S_RANGE)
    ax.plot(x, [sep_form[S] for S in S_RANGE], "-", color=BLUE, lw=1.5, label="分けて置く（式）")
    ax.plot(x, [sep_rates[S] for S in S_RANGE], "o", color=BLUE, ms=4, label="分けて置く（シミュレーション）")
    ax.plot(x, [rates[S] for S in S_RANGE], "s-", color=ORANGE, ms=5, lw=1.5,
            label="隣から回す・両隣で合わせて待ちの数まで（主な決まり）")
    ax.plot(x, [rates_c[S] for S in S_RANGE], "^--", color=GRAY, ms=4, lw=1.0,
            label="隣から回す・両隣それぞれ待ちの数まで（共通の場のコードの作り）")
    ax.axhline(2, color=GRAY, ls=":", lw=1.0)
    ax.text(x[-1], 2.2, "2%", color=GRAY, ha="right", fontsize=9)
    ax.set_xticks(x); ax.set_xlabel("1拠点の持ち高の目標 S（個）"); ax.set_ylabel("拠点と日の足りない日の割合（%）")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8.3)
    ax.set_title(f"S＝16：分けて{sep_rates[16]:.2f}%、隣から回す{rates[16]:.2f}%（2%を超える）", fontsize=11.5)
    save(fig, f"a{NO}_rate_by_S.png", SRC + "。360日を1,000回")

    # ---- 図2：予備の合計 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    vals = [t["total"] for t in totals]
    ax.bar(range(4), vals, color=[BLUE, ORANGE, LIGHT, GREEN], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 4, f"{v}個", ha="center", fontsize=10)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"分けて置く\n（16×{S1}）", f"隣から回す\n両隣で合わせて\n待ちの数まで（16×{S9}）",
                        f"（参考）共通の場の\nコードの作り（16×{Sc9}）", "1か所にまとめる"], fontsize=9)
    ax.set_ylim(0, 310); ax.set_ylabel("足りない日2%以下に要る予備の合計（個）")
    ax.set_title(f"隣から回しても{N_SITES * S9}個、まとめた所との差{main_['gap_vs_pool']}個が残る", fontsize=11.5)
    save(fig, f"a{NO}_totals.png", SRC + "。分けて置く・まとめるの S は式、隣から回すの S はシミュレーション", y=-0.03)

    # ---- 図3：決まりを変えたときの S＝15・16・17 の割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y = np.arange(len(var))[::-1]
    h = 0.26
    for off, key, col, lab in [(h, "rate_S15_pct", LIGHT, "S＝15"), (0, "rate_S16_pct", ORANGE, "S＝16"),
                               (-h, "rate_S17_pct", BLUE, "S＝17")]:
        ax.barh(y + off, [v[key] for v in var], height=h, color=col, label=lab)
    for yi, v in zip(y, var):
        ax.text(max(v["rate_S15_pct"], v["rate_S16_pct"]) + 0.08, yi, f"→ S＝{v['S_2pct']}", va="center", fontsize=8.5)
    ax.axvline(2, color=GRAY, ls="--", lw=0.9)
    ax.set_yticks(y); ax.set_yticklabels([v["variant"] for v in var], fontsize=8.5)
    ax.set_xlabel("拠点と日の足りない日の割合（%）。右の「→ S」は2%以下になるいちばん小さい S")
    ax.set_xlim(0, max(v["rate_S15_pct"] for v in var) + 1.2)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("残す数・向き・順を変えた確かめ（破線は2%）")
    save(fig, f"a{NO}_variants.png", SRC + "。360日を1,000回", y=-0.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
