"""2383 力の差が3cmの2人を刻み5cmで比べると、強い方が上になる大会は何%なのか？（跳ぶ高さ）

共通の場の24人ではなく、本当の力200cm と203cm の2人を置く。場面の種2383で、大会ごとに
その日の調子の標準正規2個（×2cm）、続けて毎回の振れの標準正規 2×100 個（×3cm）を引き、1万回数える。
ほかの決まり（始まり180cm・1つの高さで3回・3回続けて失敗で終わり・疲れ0.3cm・順位①〜③）は共通の場と同じ。
確かめ：刻み2・3cm、力の差1〜6cm（弱い方200cm のまま、同じ乱数で強い方の力だけ変える）、順位を記録だけで並べた場合。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, heights, ranks, field_check, FIELD_EXPECTED, START, FORM_SD, TRY_SD, MAX_ATT,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2383）。場面の乱数 seed 2383"
SEED = 2383
N_MEETS = 10_000
WEAK = 200.0


def make_pair(seed=SEED, n=N_MEETS):
    rng = np.random.default_rng(seed)
    d = np.empty((n, 2)); e = np.empty((n, 2, MAX_ATT))
    for m in range(n):
        d[m] = FORM_SD * rng.standard_normal(2)
        e[m] = TRY_SD * rng.standard_normal((2, MAX_ATT))
    return d, e


def compare(d, e, gap, step, tiebreak=True):
    b = np.array([WEAK, WEAK + gap])
    r = simulate(b, d, e, hs=heights(START, step))
    rk = ranks(r, tiebreak=tiebreak)
    weak, strong = rk[:, 0], rk[:, 1]
    rw, rs = r["rec"][:, 0], r["rec"][:, 1]
    same_rec = (rw == rs) | (np.isnan(rw) & np.isnan(rs))
    res = {"gap": gap, "step": step, "tiebreak": int(tiebreak),
           "strong_above": float(np.mean(strong < weak)), "same_rank": float(np.mean(strong == weak)),
           "weak_above": float(np.mean(strong > weak)), "same_rec": float(np.mean(same_rec))}
    # 同じ記録の大会で、②・③のどこで決まったか
    fa_eq = r["fail_at_rec"][:, 0] == r["fail_at_rec"][:, 1]
    ft_eq = r["fail_to_rec"][:, 0] == r["fail_to_rec"][:, 1]
    res["decided_by_rec"] = float(np.mean(~same_rec))
    res["decided_by_2"] = float(np.mean(same_rec & ~fa_eq))
    res["decided_by_3"] = float(np.mean(same_rec & fa_eq & ~ft_eq))
    res["not_decided"] = float(np.mean(same_rec & fa_eq & ft_eq))
    if tiebreak:
        sr = same_rec
        res["strong_above_given_same_rec"] = float(np.mean(strong[sr] < weak[sr]))
        res["weak_above_given_same_rec"] = float(np.mean(strong[sr] > weak[sr]))
        res["strong_above_given_diff_rec"] = float(np.mean(strong[~sr] < weak[~sr]))
    res["mean_rec_weak"] = float(np.nanmean(rw)); res["mean_rec_strong"] = float(np.nanmean(rs))
    res["no_rec"] = int(np.isnan(rw).sum() + np.isnan(rs).sum())
    return res


def wcsv(path, rows):
    ks = []
    for x in rows:
        for k in x:
            if k not in ks:
                ks.append(k)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if k not in x else (f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k])) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED,
                           "note": "この記事は共通の場の24人を使わない。common.py が共通の場と同じ作りであることの確かめ"}}
    d, e = make_pair()
    out["pair_draw_check"] = {"meet1_d": [float(v) for v in d[0]], "meet1_e_weak_first3": [float(v) for v in e[0, 0, :3]]}

    main_ = {f"step{s}": compare(d, e, 3.0, s) for s in (5, 3, 2)}
    main_["step5_rec_only"] = compare(d, e, 3.0, 5, tiebreak=False)
    out["main"] = main_

    grid = []
    for s in (2, 3, 5):
        for g in (1, 2, 3, 4, 5, 6):
            for tb in (True, False):
                grid.append(compare(d, e, float(g), s, tiebreak=tb))
    out["grid"] = grid
    # 半分ずつ（5,000回）で分けた振れ（確かめ）
    half = []
    for k, sl in enumerate((slice(0, 5000), slice(5000, 10000))):
        half.append({"half": k + 1, **{f"step{s}_strong_above": compare(d[sl], e[sl], 3.0, s)["strong_above"] for s in (2, 3, 5)}})
    out["halves"] = half

    with open(RES / "a2383_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "grid.csv", grid)
    wcsv(RES / "main_by_step.csv", [main_[k] for k in ("step2", "step3", "step5", "step5_rec_only")])
    # data：刻み5cm の1万回の記録（2人）
    b = np.array([WEAK, WEAK + 3.0])
    r5 = simulate(b, d, e, hs=heights(START, 5)); rk5 = ranks(r5)
    with open(DATA / "meets_step5.csv", "w", encoding="utf-8") as f:
        f.write("meet,rec_weak,rec_strong,fail_at_rec_weak,fail_at_rec_strong,fail_to_rec_weak,fail_to_rec_strong,rank_weak,rank_strong\n")
        for m in range(N_MEETS):
            f.write(f"{m + 1},{r5['rec'][m, 0]:.0f},{r5['rec'][m, 1]:.0f},{r5['fail_at_rec'][m, 0]},{r5['fail_at_rec'][m, 1]},"
                    f"{r5['fail_to_rec'][m, 0]},{r5['fail_to_rec'][m, 1]},{rk5[m, 0]},{rk5[m, 1]}\n")

    # ---- 図1：刻みごとの、強い方が上・同じ順位・弱い方が上 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    keys = ["step2", "step3", "step5"]
    lab = ["刻み2cm", "刻み3cm", "刻み5cm"]
    left = np.zeros(3)
    for k, col, nm in (("strong_above", BLUE, "強い方（203cm）が上"), ("same_rank", GRAY, "同じ順位"),
                       ("weak_above", ORANGE, "弱い方（200cm）が上")):
        v = np.array([main_[x][k] * 100 for x in keys])
        ax.barh(range(3), v, left=left, color=col, label=nm, height=0.55)
        for i, vv in enumerate(v):
            if vv >= 5:
                ax.text(left[i] + vv / 2, i, f"{vv:.2f}%", ha="center", va="center", fontsize=9, color="white")
        left += v
    ax.set_yticks(range(3)); ax.set_yticklabels(lab); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("1万回の大会のうちの割合（%）")
    ax.set_title("力の差3cm の2人：順位①〜③で並べた結果")
    ax.legend(ncol=3, fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, "a2383_share_by_step.png", SRC, y=-0.1)

    # ---- 図2：力の差と、強い方が上の割合 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for s, col in ((2, BLUE), (3, GREEN), (5, ORANGE)):
        xs = [x["gap"] for x in grid if x["step"] == s and x["tiebreak"] == 1]
        ys = [x["strong_above"] * 100 for x in grid if x["step"] == s and x["tiebreak"] == 1]
        ys2 = [x["strong_above"] * 100 for x in grid if x["step"] == s and x["tiebreak"] == 0]
        ax.plot(xs, ys, "o-", color=col, label=f"刻み{s}cm（①〜③）")
        ax.plot(xs, ys2, "o--", color=col, alpha=0.6, mfc="white", label=f"刻み{s}cm（記録だけ）")
    ax.axvline(3, color=GRAY, lw=1, ls=":")
    ax.set_xlabel("2人の本当の力の差（cm）"); ax.set_ylabel("強い方が上の順位の大会（%）")
    ax.set_ylim(0, 100)
    ax.set_title("力の差と刻みで、強い方が上になる割合")
    ax.legend(fontsize=8.5, frameon=False, ncol=2, loc="lower right")
    save(fig, "a2383_gap_curve.png", SRC)

    # ---- 図3：刻み5cm で、どこで決まったか ----
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    m5 = main_["step5"]; m2 = main_["step2"]
    parts = [("decided_by_rec", BLUE, "①記録で決まる"), ("decided_by_2", GREEN, "②記録の高さでの失敗"),
             ("decided_by_3", LIGHT, "③記録の高さまでの失敗"), ("not_decided", GRAY, "③でも同じ（同じ順位）")]
    left = np.zeros(2)
    for k, col, nm in parts:
        v = np.array([m2[k] * 100, m5[k] * 100])
        ax.barh([0, 1], v, left=left, color=col, label=nm, height=0.55)
        for i, vv in enumerate(v):
            if vv >= 4:
                ax.text(left[i] + vv / 2, i, f"{vv:.2f}%", ha="center", va="center", fontsize=9,
                        color="white" if col in (BLUE, GREEN, GRAY) else INK)
        left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels(["刻み2cm", "刻み5cm"]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("1万回の大会のうちの割合（%）")
    ax.set_title("2人の順位がどの決まりで決まったか（力の差3cm）")
    ax.legend(ncol=2, fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "a2383_decided_by.png", SRC, y=-0.24)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
