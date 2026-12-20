"""2387 刻みを1秒に60回から120回に倍にすると、2,000個の弾の見逃しは半分になるのか、何分の1になるのか？（当たり判定）

企画133の共通の場（場の種2385、1,000面×2,000個）の乱数をそのまま使う。確かめ方 end。
刻みを60回と120回（比べに30・240回）にして、1面2,000個あたりの見逃しの数の1,000面の平均と、その比（60回÷120回）を数える。
比べる式：1個ずつの見逃しの確率 max(0, 1−L/(vx·刻み))、L＝w＋s。その200万個の和÷1,000面を式の見逃しの数とする。
確かめ：速さの上限を1,500・6,000にして場を作り直す（make_field と同じ順番で引き、速さだけ一様(50, 上限)。
seed 238701・238702）、厚さを全部10、場の種を変える（make_field(seed=238703〜238705)）、面ごとの比の10%点〜90%点。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, FIELD_EXPECTED, q_inv,
                    WALLS, SIZE_MIN, SIZE_MAX, SPEED_MIN, ANGLE_MAX, ROUNDS, N_SHOTS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2387
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の面、共通の場（1,000面×2,000個、乱数 seed 2385）"
HZS = (30, 60, 120, 240)


def make_field_vmax(seed, vmax, rounds=ROUNDS, n=N_SHOTS):
    """make_field と同じ順番で引き、速さだけ一様(50, vmax) にする（場を作り直す確かめ用）"""
    rng = np.random.default_rng(seed)
    s = rng.uniform(SIZE_MIN, SIZE_MAX, (rounds, n))
    v = rng.uniform(SPEED_MIN, vmax, (rounds, n))
    w = WALLS[rng.integers(0, len(WALLS), (rounds, n))]
    theta = rng.uniform(-ANGLE_MAX, ANGLE_MAX, (rounds, n))
    ph = rng.random((rounds, n))
    return dict(s=s, v=v, w=w, theta=theta, ph=ph)


def per_round(F, hz, w=None):
    """面ごとの見逃しの数（1,000個）と、式の見逃しの確率（200万個）"""
    ticks, per = tick_times(hz)
    t_in, t_out, vx = slab_interval(F, per, w=w)
    found, _ = detect(t_in, t_out, ticks, "end")
    ww = F["w"] if w is None else w
    p = np.maximum(0.0, 1.0 - (ww + F["s"]) / (vx / hz))
    return (~found).sum(axis=1), p


def summarize(F, name, w=None):
    c, ps = {}, {}
    for hz in HZS:
        c[hz], ps[hz] = per_round(F, hz, w)
    r = {"variant": name}
    for hz in HZS:
        r[f"miss_per_round_{hz}"] = float(c[hz].mean())
        r[f"formula_per_round_{hz}"] = float(ps[hz].sum() / c[hz].size)
    r["ratio_60_over_120"] = r["miss_per_round_60"] / r["miss_per_round_120"]
    r["ratio_30_over_60"] = r["miss_per_round_30"] / r["miss_per_round_60"]
    r["ratio_120_over_240"] = (r["miss_per_round_120"] / r["miss_per_round_240"]) if r["miss_per_round_240"] > 0 else "なし（240回で見逃し0）"
    r["formula_ratio_60_over_120"] = r["formula_per_round_60"] / r["formula_per_round_120"]
    # 60回で見逃し得る弾（確率＞0）のうち、120回で確率0になる弾の分（式の見逃しの数の内わけ）
    can60 = ps[60] > 0
    r["share_can60_become_zero_120_pct"] = 100.0 * float((ps[120][can60] == 0).mean())
    r["formula_60_from_zero_at_120_pct"] = 100.0 * float(ps[60][can60 & (ps[120] == 0)].sum() / ps[60].sum())
    return r, c


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 主な問い ----
    r_main, c = summarize(F, "共通の場（速さ50〜3,000、厚さ5〜40）")
    ratio_r = c[60] / c[120]
    r_main["per_round_ratio_60_over_120_mean"] = float(ratio_r.mean())
    r_main["per_round_ratio_60_over_120_q10"] = float(q_inv(ratio_r, 0.1))
    r_main["per_round_ratio_60_over_120_q50"] = float(q_inv(ratio_r, 0.5))
    r_main["per_round_ratio_60_over_120_q90"] = float(q_inv(ratio_r, 0.9))
    r_main["per_round_ratio_min"] = float(ratio_r.min())
    r_main["rounds_ratio_le_2"] = int((ratio_r <= 2).sum())
    for hz in HZS:
        r_main[f"miss_pct_{hz}"] = 100.0 * float(c[hz].sum()) / (c[hz].size * N_SHOTS)
    out["main"] = r_main
    per_round_rows = [{"round": i + 1, **{f"miss_{hz}": int(c[hz][i]) for hz in HZS}} for i in range(c[60].size)]
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    variants = [r_main]
    r, _ = summarize(F, "厚さを全部10", w=10.0); variants.append(r)
    del F
    for k, vmax in ((1, 1500.0), (2, 6000.0)):
        G = make_field_vmax(NO * 100 + k, vmax)
        r, _ = summarize(G, f"速さ50〜{vmax:,.0f}（seed {NO * 100 + k}）"); variants.append(r)
        del G
    for k in (3, 4, 5):
        G = make_field(seed=NO * 100 + k)
        r, _ = summarize(G, f"場の種 {NO * 100 + k}"); variants.append(r)
        del G
    out["variants"] = variants
    print("checks", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows, keys=None):
        with open(path, "w", encoding="utf-8") as fo:
            ks = keys or list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    keys = ["variant"] + [f"miss_per_round_{hz}" for hz in HZS] + [f"formula_per_round_{hz}" for hz in HZS] + \
           ["ratio_30_over_60", "ratio_60_over_120", "ratio_120_over_240", "formula_ratio_60_over_120",
            "share_can60_become_zero_120_pct", "formula_60_from_zero_at_120_pct"]
    wcsv(RES / "variants.csv", variants, keys)
    wcsv(DATA / "per_round_misses.csv", per_round_rows)

    # ---- 図1：刻みの回数と見逃しの数 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(len(HZS))
    y = [r_main[f"miss_per_round_{hz}"] for hz in HZS]
    ax.bar(x, y, 0.58, color=BLUE, label="数えた値（1面2,000個あたり、1,000面の平均）")
    half = [None] + [y[i - 1] / 2 for i in range(1, len(y))]
    ax.hlines(half[1:], x[1:] - 0.29, x[1:] + 0.29, color=ORANGE, lw=2.4, label="前の回数の半分（倍にして半分になる場合）")
    for i, (xi, yi) in enumerate(zip(x, y)):
        top = yi if (half[i] is None or half[i] - yi > 40) else max(yi, half[i])   # 半分の線と重なるときだけ線の上に書く
        ax.text(xi, top + 12, f"{yi:.3f}", ha="center", va="bottom", fontsize=9)
    for i in range(1, len(HZS)):
        ax.text(x[i] - 0.5, (y[i - 1] + y[i]) / 2 + 40, f"{y[i - 1] / y[i]:.3f}分の1", ha="center", fontsize=8.5,
                color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"1秒に{hz}回" for hz in HZS])
    ax.set_ylim(0, max(y) * 1.15)
    ax.set_ylabel("見逃しの数（1面2,000個あたり）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("刻みを倍にするたび、見逃しは半分よりずっと大きく減る")
    save(fig, f"a{NO}_miss_by_hz.png", SRC + "。刻みの終わりの位置だけで確かめた場合")

    # ---- 図2：面ごとの比（60回÷120回） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.hist(ratio_r, bins=np.arange(3.0, 11.01, 0.2), color=LIGHT, edgecolor="white")
    ax.axvline(2, color=ORANGE, lw=1.6, ls="--")
    ax.text(2.1, ax.get_ylim()[1] * 0.92, "半分なら2", color=ORANGE, fontsize=9, va="top")
    ax.axvline(r_main["ratio_60_over_120"], color=BLUE, lw=1.6)
    ax.text(r_main["ratio_60_over_120"] + 0.1, ax.get_ylim()[1] * 0.92,
            f"平均どうしの比 {r_main['ratio_60_over_120']:.3f}", color=BLUE, fontsize=9, va="top")
    ax.set_xlim(1.5, 11.2)
    ax.set_xlabel("面ごとの見逃しの数の比（60回÷120回）"); ax.set_ylabel("面の数（1,000面のうち）")
    ax.set_title(f"1,000面とも比は2を超え、10%点〜90%点は{r_main['per_round_ratio_60_over_120_q10']:.2f}〜"
                 f"{r_main['per_round_ratio_60_over_120_q90']:.2f}")
    save(fig, f"a{NO}_ratio_per_round.png", SRC)

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    yy = np.arange(len(variants))[::-1]
    ax.barh(yy, [r["ratio_60_over_120"] for r in variants], 0.6, color=BLUE, label="数えた比（60回÷120回）")
    ax.plot([r["formula_ratio_60_over_120"] for r in variants], yy, "D", color=ORANGE, ms=5, label="式の比")
    for y_, r in zip(yy, variants):
        ax.text(max(r["ratio_60_over_120"], r["formula_ratio_60_over_120"]) + 0.15, y_,
                f"{r['ratio_60_over_120']:.3f}", va="center", fontsize=9)
    ax.axvline(2, color=GRAY, lw=1.2, ls="--")
    ax.text(2.05, yy[-1] - 0.55, "半分なら2", color=GRAY, fontsize=8.5)
    ax.set_yticks(yy); ax.set_yticklabels([r["variant"] for r in variants], fontsize=9)
    ax.set_xlim(0, max(r["ratio_60_over_120"] for r in variants) * 1.18)
    ax.set_ylim(yy[-1] - 0.8, yy[0] + 0.5)
    ax.set_xlabel("見逃しの数の比（60回÷120回）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("置き方を変えても比は2より大きいが、値は速さの幅で大きく動く", pad=26)
    save(fig, f"a{NO}_ratio_checks.png", SRC + "。速さの上限を変えた場は seed 238701・238702、場の種を変えた場は 238703〜238705")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
