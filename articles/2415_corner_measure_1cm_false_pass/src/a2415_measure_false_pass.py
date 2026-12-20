"""2415 通路の幅と物の寸法に±1cmの測り違いがあると、計算で通るとした物のうち何%が実は通らないのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。基準の角（1.0m→1.4m、直角）、平らに回す。
本当の値＝共通の場の値。測った値＝本当の値＋（−1〜＋1cm の一様）を、通路の幅 a・b（くり返しごとに1つ、5,000個に共通）と
物ごとの L・w に足す（厚さは平らでは効かないので足さない）。1回のくり返しで引く順番は a→b→L（5,000）→w（5,000）。
くり返し200回（種2415）。数える量＝測った値で通るとした物のうち、本当の値では通らない物の割合（200回を合わせた割合）。
確かめ：くり返し100・300回（同じ種で続けて引いた最初の100回・300回）、±0.5・±2cm、物だけ・通路だけに測り違い（各100回）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lmax, measure, field_check, q_inv, FIELD_EXPECTED, A_IN, B_OUT, ERR,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2415
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画135の共通の場（乱数 seed 2409）、測り違いの乱数 seed {NO}"


def run(L, w, pf, R, err=ERR, use_corr=True, use_obj=True):
    """くり返し R 回。どの置き方でも default_rng(2415) から同じ順番（a→b→L→w）で引き、使わない分は本当の値に戻す"""
    rng = np.random.default_rng(NO)
    # 軽くする書き方：lmax は a・b が広いほど長く、w が広いほど短い。測り違いは ±err 以内なので、
    # L＋err ≤ lmax(a−err, b−err, w＋err) の物はどの回も必ず通る、L−err ＞ lmax(a＋err, b＋err, w−err) の物は必ず通らない。
    # その間の物だけ lmax を計算する（境に 1e-6m の余裕を取る。全部を計算した場合と判定は同じ。README の確かめを参照）
    ec = err if use_corr else 0.0; eo = err if use_obj else 0.0
    lo_b = lmax(A_IN - ec, B_OUT - ec, w + eo); hi_b = lmax(A_IN + ec, B_OUT + ec, np.maximum(w - eo, 0.0))
    sure_pass = (L + eo) <= lo_b - 1e-6
    sure_fail = (L - eo) > hi_b + 1e-6
    mid = ~(sure_pass | sure_fail)
    rows = []
    for r in range(R):
        a_ = measure(A_IN, rng, err); b_ = measure(B_OUT, rng, err)
        L_ = measure(L, rng, err); w_ = measure(w, rng, err)
        if not use_corr:
            a_, b_ = A_IN, B_OUT
        if not use_obj:
            L_, w_ = L, w
        j = sure_pass.copy()
        j[mid] = L_[mid] <= lmax(a_, b_, w_[mid])
        jp = int(j.sum()); fp = int((j & ~pf).sum()); fn = int((~j & pf).sum())
        rows.append({"rep": r + 1, "da_cm": float((a_ - A_IN) * 100), "db_cm": float((b_ - B_OUT) * 100),
                     "judged_pass": jp, "false_pass": fp, "false_fail": fn, "false_pass_pct": fp / jp * 100})
    return rows


def check_full(L, w, R=5):
    """軽くした書き方と、5,000個全部の lmax を計算した書き方で、最初の R 回の判定が同じか"""
    rng = np.random.default_rng(NO)
    full = []
    for r in range(R):
        a_ = measure(A_IN, rng, ERR); b_ = measure(B_OUT, rng, ERR)
        L_ = measure(L, rng, ERR); w_ = measure(w, rng, ERR)
        full.append(int((L_ <= lmax(a_, b_, w_)).sum()))
    return full


def summ(rows, npf):
    jp = np.array([r["judged_pass"] for r in rows]); fp = np.array([r["false_pass"] for r in rows])
    fn = np.array([r["false_fail"] for r in rows]); pct = np.array([r["false_pass_pct"] for r in rows])
    return {"R": len(rows), "judged_pass_mean": float(jp.mean()), "false_pass_mean": float(fp.mean()),
            "false_pass_pct_pooled": float(fp.sum() / jp.sum() * 100),
            "false_pass_pct_mean_of_reps": float(pct.mean()),
            "false_pass_pct_q10": float(q_inv(pct, 0.1)), "false_pass_pct_q50": float(q_inv(pct, 0.5)),
            "false_pass_pct_q90": float(q_inv(pct, 0.9)),
            "false_pass_pct_min": float(pct.min()), "false_pass_pct_max": float(pct.max()),
            "false_fail_mean": float(fn.mean()), "false_fail_pct_of_true_pass": float(fn.sum() / (npf * len(rows)) * 100),
            "reps_false_pass_zero": int((fp == 0).sum())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L, w, t = make_field()
    lm = lmax(A_IN, B_OUT, w)
    pf = L <= lm
    npf = int(pf.sum())

    rows300 = run(L, w, pf, 300)
    rows = rows300[:200]
    m = summ(rows, npf)
    m["true_pass"] = npf
    # 通路の幅の測り違い（da＋db）と、くり返しごとの割合の関係
    da = np.array([r["da_cm"] for r in rows]); db = np.array([r["db_cm"] for r in rows])
    pct = np.array([r["false_pass_pct"] for r in rows])
    m["corr_pct_vs_da_plus_db"] = float(np.corrcoef(da + db, pct)[0, 1])
    m["corr_pct_vs_da"] = float(np.corrcoef(da, pct)[0, 1])
    m["corr_pct_vs_db"] = float(np.corrcoef(db, pct)[0, 1])
    both_wide = (da > 0) & (db > 0); both_narrow = (da < 0) & (db < 0)
    fpa = np.array([r["false_pass"] for r in rows]); jpa = np.array([r["judged_pass"] for r in rows])
    m["pooled_pct_both_wide"] = float(fpa[both_wide].sum() / jpa[both_wide].sum() * 100)
    m["pooled_pct_both_narrow"] = float(fpa[both_narrow].sum() / jpa[both_narrow].sum() * 100)
    m["reps_both_wide"] = int(both_wide.sum()); m["reps_both_narrow"] = int(both_narrow.sum())
    # 本当の値で境の近くの物（上限との差が±2cm 以内）
    gap = lm - L
    m["near_edge_2cm_n"] = int((np.abs(gap) <= 0.02).sum())
    m["near_edge_2cm_pass_n"] = int(((gap >= 0) & (gap <= 0.02)).sum())
    full = check_full(L, w)
    m["check_full_first5_judged_pass"] = full
    m["check_full_first5_equal"] = full == [r["judged_pass"] for r in rows[:5]]
    lo_b = lmax(A_IN - ERR, B_OUT - ERR, w + ERR); hi_b = lmax(A_IN + ERR, B_OUT + ERR, np.maximum(w - ERR, 0.0))
    m["uncertain_n_1cm"] = int((~(((L + ERR) <= lo_b - 1e-6) | ((L - ERR) > hi_b + 1e-6))).sum())
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    rob = [dict(variant="±1cm、通路と物（主、200回）", **summ(rows, npf))]
    rob.append(dict(variant="±1cm、通路と物（最初の100回）", **summ(rows300[:100], npf)))
    rob.append(dict(variant="±1cm、通路と物（300回）", **summ(rows300, npf)))
    for name, kw in [("±0.5cm、通路と物（100回）", dict(err=0.005)), ("±2cm、通路と物（100回）", dict(err=0.02)),
                     ("±1cm、物だけ（100回）", dict(use_corr=False)), ("±1cm、通路だけ（100回）", dict(use_obj=False))]:
        rob.append(dict(variant=name, **summ(run(L, w, pf, 100, **kw), npf)))
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "reps_200.csv", rows)

    # 図1：くり返しごとの割合
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(0, pct.max() + 0.2, 0.1)
    ax.hist(pct, bins=bins, color=BLUE, alpha=0.9)
    ax.axvline(m["false_pass_pct_pooled"], color=ORANGE, lw=2)
    ax.text(m["false_pass_pct_pooled"] + 0.05, ax.get_ylim()[1] * 0.9,
            f"200回を合わせた割合 {m['false_pass_pct_pooled']:.3f}%", color=ORANGE, fontsize=9.5)
    ax.set_xlim(0, None)
    ax.set_xlabel("通るとした物のうち、実は通らない物の割合（%、くり返しごと）"); ax.set_ylabel("回の数（200回のうち）")
    ax.set_title("くり返しごとの割合は大きく振れる（±1cm、通路と物）", fontsize=12)
    save(fig, f"a{NO}_hist_per_rep.png", SRC)

    # 図2：通路の幅の測り違いと割合
    fig, ax = plt.subplots(figsize=(8, 4.4))
    sc = ax.scatter(da + db, pct, s=14, c=da, cmap="coolwarm", vmin=-1, vmax=1)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("入る通路 a の測り違い（cm）", fontsize=9)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("通路の幅の測り違いの合計 a＋b（cm、＋は広く測った）")
    ax.set_ylabel("実は通らない物の割合（%）"); ax.set_ylim(0, None)
    ax.set_title("通路を広く測った回ほど、通るとした物の中に通らない物がまざる", fontsize=12)
    save(fig, f"a{NO}_corridor_error.png", SRC)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    y = np.arange(len(rob))[::-1]
    for yi, r in zip(y, rob):
        ax.plot([r["false_pass_pct_q10"], r["false_pass_pct_q90"]], [yi, yi], color=LIGHT, lw=6, solid_capstyle="butt")
        ax.plot(r["false_pass_pct_pooled"], yi, "o", color=BLUE if yi == y[0] else INK, ms=6)
        ax.text(max(r["false_pass_pct_q90"], r["false_pass_pct_pooled"]) + 0.08, yi,
                f"{r['false_pass_pct_pooled']:.3f}%（{r['false_pass_pct_q10']:.3f}〜{r['false_pass_pct_q90']:.3f}%）",
                va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([r["variant"] for r in rob], fontsize=8.5)
    ax.set_xlim(0, max(r["false_pass_pct_q90"] for r in rob) * 1.55)
    ax.set_xlabel("実は通らない物の割合（%）：点は合わせた割合、帯はくり返しごとの10%点〜90%点")
    ax.set_title("置き方を変えた確かめ", fontsize=12)
    save(fig, f"a{NO}_checks.png", SRC + "。同じ種から引き、使わない測り違いは0に戻した")
    print("done", round(time.time() - t0, 1))


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


if __name__ == "__main__":
    main()
