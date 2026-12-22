"""2942 中止の割合を、予定した全部の回で割るのと、申し込みが1人以上あった回だけで割るのとで、何ポイント違うのか？（開く人数の下限）

共通の場（場の種2937、200回×2,000期）のうち、40回を見込みの平均2人の新しい講座に置きかえる。
0人の回は必ず中止なので、外すと分子からも分母からも同じ数だけ減る。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2942、乱数の種 2937）"
REMAKE = (293701, 293702, 293703)          # 場を作り直す確かめの種


def ratio(a, b, k=1.0):
    """期ごとの合計どうしの割り算と、期を束にした引き直しの幅。k=100 なら%"""
    return [k * x for x in boot_band(lambda x, y: x / y, a, b)]


def mean3(v, k=1.0):
    return [k * x for x in mean_band(v)]


def swing(v):
    """1期ごとの値の10%点・真ん中・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(row):
    """幅つきの値（平均・下・上）を3列に広げる"""
    out = {}
    for k, v in row.items():
        if isinstance(v, list):
            out[k], out[k + "_low"], out[k + "_high"] = v
        else:
            out[k] = v
    return out



def zero_and_stop(q, small, m, base=MEAN):
    """0人の回の割合と、中止の割合（場の置き方から出す）"""
    w = q / PER_TERM; z = (1 - w) * exact_counts(base)[0]; s = (1 - w) * exact_stop(m, base)
    if q:
        z += w * exact_counts(small)[0]; s += w * exact_stop(m, small)
    return float(z), float(s)


def count(q=40, small=2.0, m=MINIMUM, seed=FIELD_SEED):
    mu = np.full(PER_TERM, MEAN); mu[PER_TERM - q:] = small
    n = make_field(mu, seed=seed)["apply"]; z, c = (n == 0).sum(1), (n < m).sum(1); t = np.full(len(z), PER_TERM)
    fz, fs = zero_and_stop(q, small, m)
    r = {"new_rounds": q, "new_mean": float(small), "minimum": m, "zero_per_term": mean3(z),
         "stop_per_term": mean3(c), "stop_all_pct": ratio(c, t, 100), "stop_nonzero_pct": ratio(c - z, t - z, 100),
         "gap_points": [100 * v for v in boot_band(lambda c, z, t: c / t - (c - z) / (t - z), c, z, t)],
         "gap_formula_points": 100 * fz * (1 - fs) / (1 - fz), "stop_all_formula_pct": 100 * fs}
    # 数えた合計から、式（0人の割合×開いた割合÷（1−0人の割合））で出した差
    Z, C = z.sum() / t.sum(), c.sum() / t.sum(); r["gap_from_counts_points"] = float(100 * Z * (1 - C) / (1 - Z))
    return r, n, z, c


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    base, n, z, c = count(); d = 100 * (c / PER_TERM - (c - z) / (PER_TERM - z))
    base["gap_swing"] = swing(d); base["zero_swing"] = swing(z); base["stop_swing"] = swing(c)
    base["stop_all_swing"] = swing(100 * c / PER_TERM); base["stop_nonzero_swing"] = swing(100 * (c - z) / (PER_TERM - z))
    base["terms_without_zero"] = int((z == 0).sum())
    out["main"] = base

    # ふだんの160回と新しい40回に分ける
    gr = []
    for name, s in (("ふだんの講座160回", slice(0, 160)), ("新しい講座40回", slice(160, 200))):
        a = n[:, s]; zz, cc = (a == 0).sum(1), (a < MINIMUM).sum(1); t = np.full(len(zz), a.shape[1])
        gr.append({"group": name, "rounds": a.shape[1], "zero_per_term": mean3(zz), "stop_per_term": mean3(cc),
                   "stop_all_pct": ratio(cc, t, 100), "stop_nonzero_pct": ratio(cc - zz, t - zz, 100),
                   "gap_points": [100 * v for v in boot_band(lambda c, z, t: c / t - (c - z) / (t - z), cc, zz, t)]})
    out["groups"] = gr

    # 置き方を変える
    st = [("主な置き方（40回・平均2人）", base)]
    for name, q, s, m in [("新しい講座なし", 0, 2, 8), ("平均0.5人", 40, .5, 8), ("平均1人", 40, 1, 8), ("平均3人", 40, 3, 8),
                          ("20回", 20, 2, 8), ("80回", 80, 2, 8), ("下限5人", 40, 2, 5), ("下限12人", 40, 2, 12)]:
        st.append((name, count(q, s, m)[0]))
    out["settings"] = [{"name": a, **{k: v for k, v in b.items() if not k.endswith("_swing") and k != "terms_without_zero"}} for a, b in st]
    # 新しい講座の平均だけを上げたときの、2つの割合の動き（0.5人→3人）
    a = count(40, .5)[0:4]; b = count(40, 3)[0:4]; t = np.full(len(z), PER_TERM)
    out["new_mean_half_to_3"] = {
        "all_change_points": mean3(100 * (b[3] - a[3]) / PER_TERM),
        "nonzero_change_points": [100 * v for v in boot_band(lambda c1, z1, c0, z0, t: (c1 - z1) / (t - z1) - (c0 - z0) / (t - z0), b[3], b[2], a[3], a[2], t)]}
    out["remake"] = [{"seed": s, **{k: v for k, v in count(seed=s)[0].items() if k in ("zero_per_term", "stop_all_pct", "stop_nonzero_pct", "gap_points")}} for s in REMAKE]

    json.dump(out, open(RES / "a2942_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", [flat(r) for r in out["settings"]])
    write_csv(RES / "groups.csv", [flat(r) for r in gr])
    write_csv(DATA / "terms.csv", [{"term": i + 1, "zero": int(z[i]), "stopped": int(c[i]), "gap_points": float(d[i])} for i in range(len(z))])

    src = SRC
    rr = lambda v, k=1: round_half_up(v, k)
    # 図1：分母の作り
    Z, C = base["zero_per_term"][0], base["stop_per_term"][0]; O = PER_TERM - C
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for y, zz in ((1, Z), (0, 0)):
        ax.barh(y, O, color=BLUE, height=.5, label="開いた回" if y else None); ax.barh(y, C - Z, left=O, color=ORANGE, height=.5, label="中止（1人以上）" if y else None)
        if zz: ax.barh(y, zz, left=O + C - Z, color=GRAY, height=.5, label="中止（0人の回）")
        ax.text(O / 2, y, f"{rr(O)}回", ha="center", va="center", color="white"); ax.text(O + (C - Z) / 2, y, f"{rr(C - Z)}回", ha="center", va="center", color="white")
    ax.text(202, 1, f"中止 {rr(base['stop_all_pct'][0])}%\n（0人の回 {rr(Z)}回）", va="center", fontsize=9.5); ax.text(202, 0, f"中止 {rr(base['stop_nonzero_pct'][0])}%", va="center", fontsize=9.5)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["予定した\n全部の回", "申し込みが\n1人以上の回"]); ax.set_xlim(0, 245); ax.set_xticks(range(0, 201, 50)); ax.set_ylim(-.45, 1.45)
    ax.set_xlabel("1期あたりの回数（2,000期の平均）"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(.42, 1.17)); fig.suptitle("0人の回を外すと、中止の数と分母が同じだけ減る", y=1.06, fontsize=13)
    save(fig, "a2942_two_denominators.png", src + "。200回のうち40回は見込みの平均2人の新しい講座", y=-.06)

    # 図2：1期ごとの差
    fig, ax = plt.subplots(figsize=(8, 4.2)); ax.hist(d, bins=np.arange(0, 5.01, .2), color=GRAY, edgecolor="white", label="1期ごとの差")
    ax.axvline(base["gap_points"][0], color=INK, lw=1.6, label=f"2,000期をまとめた差 {rr(base['gap_points'][0], 2)}ポイント")
    ax.set_xlim(0, 5); ax.set_xlabel("2つの中止の割合の差（ポイント）"); ax.set_ylabel("期の数（2,000期のうち）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("1期だけ見ると、差は1ポイント弱から3ポイント弱まで振れる")
    save(fig, "a2942_gap_per_term.png", src + f"。200回のうち40回は見込みの平均2人の新しい講座。10%点{rr(base['gap_swing'][0], 2)}〜90%点{rr(base['gap_swing'][2], 2)}ポイント")

    # 図3：新しい講座の平均を変えたときの2つの割合
    pick = {r["new_mean"]: r for r in out["settings"] if r["new_rounds"] == 40 and r["minimum"] == 8}; ms = sorted(pick)
    fig, ax = plt.subplots(figsize=(8, 4.4)); A = [pick[k]["stop_all_pct"][0] for k in ms]; B = [pick[k]["stop_nonzero_pct"][0] for k in ms]
    ax.plot(ms, A, "-o", color=INK, label="予定した全部の回で割る"); ax.plot(ms, B, "--s", color=GRAY, label="申し込みが1人以上の回で割る")
    for k, a_, b_ in zip(ms, A, B):
        ax.text(k, a_ + .35, f"{rr(a_)}%", ha="center", fontsize=9); ax.text(k + .06, b_ - .85, f"{rr(b_)}%", ha="left", fontsize=9)
    ax.set_xticks(ms); ax.set_xticklabels([f"{k:g}人" for k in ms]); ax.set_xlim(.2, 3.3); ax.set_ylim(34, 47); ax.set_xlabel("新しい講座（40回）の見込みの平均"); ax.set_ylabel("中止の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("新しい講座の申し込みが増えると、2つの割合は逆に動く")
    save(fig, "a2942_new_course_mean.png", src + "。縦の軸は34%から始めている")
    print("秒 %.1f" % (time.time() - t0))


if __name__ == "__main__":
    main()
