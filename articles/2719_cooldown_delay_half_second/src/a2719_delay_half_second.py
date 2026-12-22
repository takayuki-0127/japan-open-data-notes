"""2719 待ち時間が明けた技を遊ぶ人が平均0.5秒遅れて使うと、待ち時間3秒の技と60秒の技とで、使える回数は何%ずつ減るのか？（技の待ち時間）

企画160の共通の場（場の種2709、戦いの長さ100,000回）のまま、技1（3秒）と技4（60秒）を1つずつ見る。
1回目は0秒、2回目からは明けてから遅れて使う。遅れ＝一様0〜1秒（平均0.5秒）を ms に四捨五入。
使った時刻が戦いの長さより前（t＜L）なら数える。遅れのない回数は uses_alone。
乱数：np.random.default_rng(2719) で、技1 の一様0〜1 を 100,000×102個、技4 を 100,000×7個の順に引く
（列の数＝floor(300000÷待ち時間ms)＋2）。確かめの乱数は同じ流れの続きで、技2・技3（一様0〜1秒）、
技1・技4（一様0〜2秒）の順に引く。遅れを一定0.5秒にした場合は乱数を使わない。
場を作り直す確かめ（seed 271901〜271905）では、長さだけを作り直し、遅れは default_rng(2719) から同じ順で引き直す。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, uses_alone, round_half_up,
                    CD_MS, SKILLS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2719
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画160の共通の場、乱数 seed 2709・遅れの乱数 seed 2719"
R = round_half_up
LMAX = 300000


def delayed_uses(L, cd, rng, width_ms=1000):
    """遅れ＝一様0〜width_ms を ms に四捨五入。1回目0秒、以後は前の時刻＋待ち時間＋遅れ"""
    m = int(LMAX // cd) + 2
    dl = np.floor(rng.random((len(L), m)) * width_ms + 0.5).astype(np.int64)
    tt = np.concatenate([np.zeros((len(L), 1), np.int64), np.cumsum(cd + dl[:, :m - 1], axis=1)], axis=1)
    assert (tt[:, -1] >= L).all()
    return (tt < L[:, None]).sum(1), float(dl[:, :m - 1].mean())


def summarize(L, cd, cnt, mean_delay_ms):
    base = uses_alone(L, cd)
    return {"cd_ms": int(cd), "base_mean": R(base.mean(), 4), "delay_mean": R(cnt.mean(), 4),
            "drop_pct_of_means": R((1 - cnt.mean() / base.mean()) * 100, 4),
            "drop_pct_mean_per_battle": R((1 - cnt / base).mean() * 100, 4),
            "drop_uses_mean": R((base - cnt).mean(), 4), "drop_uses_max": int((base - cnt).max()),
            "formula_rate_drop_pct": R((1 - cd / (cd + mean_delay_ms)) * 100, 4),
            "share_changed_pct": R((cnt != base).mean() * 100, 3)}, base


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def draw_all(L, rng):
    """主な値と確かめの遅れを、決めた順で引く"""
    res = {}
    for nm, c in (("技1", 3000), ("技4", 60000)):
        res[(nm, "u1")] = delayed_uses(L, c, rng)
    for nm, c in (("技2", 8000), ("技3", 20000)):
        res[(nm, "u1")] = delayed_uses(L, c, rng)
    for nm, c in (("技1", 3000), ("技4", 60000)):
        res[(nm, "u2")] = delayed_uses(L, c, rng, 2000)
    return res


def main():
    t0 = time.time()
    F = make_field()
    L = F["L_ms"]
    got = field_check(F)
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    rng = np.random.default_rng(NO)
    res = draw_all(L, rng)
    cds = dict(zip(SKILLS, [int(c) for c in CD_MS]))

    main_r = {}
    per = {}
    for nm in ("技1", "技4"):
        cnt, dl = res[(nm, "u1")]
        s, base = summarize(L, cds[nm], cnt, 500)
        s["delay_draw_mean_ms"] = R(dl, 4)
        main_r[nm] = s
        per[nm] = (base, cnt)
    main_r["drop_ratio_skill1_over_skill4"] = R(main_r["技1"]["drop_pct_of_means"] / main_r["技4"]["drop_pct_of_means"], 4)

    # 確かめ：技ごと（一様0〜1秒）、一定0.5秒、一様0〜2秒
    robust = []
    for nm in SKILLS:
        c = cds[nm]
        s, base = summarize(L, c, res[(nm, "u1")][0], 500)
        robust.append({"skill": nm, "delay": "一様0〜1秒", **s})
        const = uses_alone(L, c + 500, motion_ms=0)
        s, _ = summarize(L, c, const, 500)
        robust.append({"skill": nm, "delay": "一定0.5秒", **s})
        if (nm, "u2") in res:
            s, _ = summarize(L, c, res[(nm, "u2")][0], 1000)
            robust.append({"skill": nm, "delay": "一様0〜2秒", **s})

    # 長さの帯ごと（data）
    edges = np.array([30, 45, 60, 90, 120, 180, 240, 300.01]) * 1000
    band = np.digitize(L, edges) - 1
    band_rows = []
    for b in range(len(edges) - 1):
        m = band == b
        row = {"L_from_s": int(edges[b] / 1000), "L_to_s": int(round(edges[b + 1] / 1000)), "n": int(m.sum())}
        for nm in ("技1", "技4"):
            bs, cn = per[nm]
            k = "s1" if nm == "技1" else "s4"
            row[f"{k}_base_mean"] = R(bs[m].mean(), 4); row[f"{k}_delay_mean"] = R(cn[m].mean(), 4)
            row[f"{k}_drop_pct"] = R((1 - cn[m].mean() / bs[m].mean()) * 100, 4)
            row[f"{k}_share_changed_pct"] = R((cn[m] != bs[m]).mean() * 100, 3)
        band_rows.append(row)

    # 技4 で回数が変わった戦いの長さ
    b4, c4 = per["技4"]
    ch = c4 != b4
    main_r["技4"]["changed_L_s_min_max"] = [R(L[ch].min() / 1000, 1), R(L[ch].max() / 1000, 1)]
    # 遅れの合計が届く範囲：k 回目を使う時刻が k×60秒＋遅れの合計 → L が 60秒の倍数のすぐ上だけ変わる
    rem = (L[ch] - 1) % 60000 + 1          # 60秒の倍数からのはみ出し（1〜60,000ms）
    main_r["技4"]["changed_excess_ms_max"] = int(rem.max())
    d1 = per["技1"][0] - per["技1"][1]
    main_r["技1"]["drop_uses_share"] = {str(k): R((d1 == k).mean() * 100, 3) for k in range(int(d1.min()), int(d1.max()) + 1)}

    # 場を作り直す
    refield = []
    for k in range(1, 6):
        Lk = make_field(seed=NO * 100 + k)["L_ms"]
        rk = np.random.default_rng(NO)
        r1 = delayed_uses(Lk, 3000, rk)[0]; r4 = delayed_uses(Lk, 60000, rk)[0]
        s1, _ = summarize(Lk, 3000, r1, 500); s4, _ = summarize(Lk, 60000, r4, 500)
        refield.append({"seed": NO * 100 + k, "L_mean_s": R(Lk.mean() / 1000, 4),
                        "s1_drop_pct": s1["drop_pct_of_means"], "s4_drop_pct": s4["drop_pct_of_means"],
                        "s1_share_changed_pct": s1["share_changed_pct"], "s4_share_changed_pct": s4["share_changed_pct"]})

    out = {"no": NO, "field_check": fc, "main": main_r, "robust": robust, "by_length_band": band_rows, "refield": refield}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", robust)
    wcsv(RES / "refield.csv", refield)
    wcsv(DATA / "by_length_band.csv", band_rows)

    # ---- 図1：技ごとの減り（式どおりと数えた値） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    rr = [r for r in robust if r["delay"] == "一様0〜1秒"]
    xx = np.arange(4); wd = 0.36
    fv = [r["formula_rate_drop_pct"] for r in rr]; cv = [r["drop_pct_of_means"] for r in rr]
    ax.bar(xx - wd / 2, fv, wd, color=LIGHT, label="式どおり（1秒あたり：1−待ち時間÷(待ち時間＋0.5秒)）")
    ax.bar(xx + wd / 2, cv, wd, color=BLUE, label="戦いの回数の平均どうし（100,000回）")
    for i in range(4):
        ax.text(xx[i] - wd / 2, fv[i] + 0.3, f"{fv[i]:.2f}", ha="center", fontsize=8.5)
        ax.text(xx[i] + wd / 2, cv[i] + 0.3, f"{cv[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels([f"{nm}（{cds[nm] // 1000}秒）" for nm in SKILLS])
    ax.set_ylabel("使える回数の減り（%）"); ax.set_ylim(0, max(fv) * 1.3)
    ax.set_title("明けてから平均0.5秒遅れて使うときの、技ごとの回数の減り")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, f"a{NO}_drop_by_skill.png", SRC + "。遅れは一様0〜1秒、1回目は0秒で遅れなし")

    # ---- 図2：長さの帯ごとの減り ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    lab = [f"{r['L_from_s']}〜{r['L_to_s']}" for r in band_rows]
    xb = np.arange(len(band_rows))
    y1 = [r["s1_drop_pct"] for r in band_rows]; y4 = [r["s4_drop_pct"] for r in band_rows]
    ax.plot(xb, y1, "o-", color=BLUE, label=f"技1（3秒）　全体 {main_r['技1']['drop_pct_of_means']:.2f}%")
    ax.plot(xb, y4, "s-", color=ORANGE, label=f"技4（60秒）　全体 {main_r['技4']['drop_pct_of_means']:.2f}%")
    for x_, a, b in zip(xb, y1, y4):
        ax.text(x_, a + 0.4, f"{a:.2f}", ha="center", fontsize=8, color=BLUE)
        ax.text(x_, b + 0.4, f"{b:.2f}", ha="center", fontsize=8, color=ORANGE)
    ax.set_xticks(xb); ax.set_xticklabels(lab)
    ax.set_xlabel("戦いの長さの帯（秒）"); ax.set_ylabel("回数の平均の減り（%）")
    ax.set_ylim(0, max(y1) * 1.2)
    ax.set_title("戦いの長さの帯ごとの、遅れによる回数の減り")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    save(fig, f"a{NO}_drop_by_length.png", SRC)

    # ---- 図3：遅れの置き方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, nm, col in ((axes[0], "技1", BLUE), (axes[1], "技4", ORANGE)):
        rs = [r for r in robust if r["skill"] == nm]
        labs = [r["delay"] for r in rs]
        ys = [r["drop_pct_of_means"] for r in rs]; fs = [r["formula_rate_drop_pct"] for r in rs]
        xq = np.arange(len(rs))
        ax.bar(xq - 0.18, fs, 0.36, color=LIGHT, label="式どおり（1秒あたり）")
        ax.bar(xq + 0.18, ys, 0.36, color=col, label="戦いの回数の平均どうし")
        top = max(fs + ys)
        for i in range(len(rs)):
            ax.text(xq[i] - 0.18, fs[i] + top * 0.02, f"{fs[i]:.2f}", ha="center", fontsize=8)
            ax.text(xq[i] + 0.18, ys[i] + top * 0.02, f"{ys[i]:.2f}", ha="center", fontsize=8)
        ax.set_xticks(xq); ax.set_xticklabels(labs, fontsize=9)
        ax.set_ylim(0, top * 1.3); ax.set_title(f"{nm}（{cds[nm] // 1000}秒）", fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("使える回数の減り（%）")
    fig.suptitle("遅れの置き方ごとの回数の減り", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_by_delay_setting.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
