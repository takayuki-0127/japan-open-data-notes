"""2937 平均8人の講座200回で、下限5人と8人の中止の回数を比べる（開く人数の下限）"""
import json, time
from common import *

NO = 2937
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2937）"


def R(x, nd=4):
    return round_half_up(x, nd)


def band(t, k=1):
    """（平均, 下, 上）を k 倍して四捨五入で並べる（割合は k=100 で％）"""
    return [R(k * z) for z in t]


def sway(v, k=1):
    """1期の振れ（10%点と90%点）"""
    return [R(k * z) for z in q_inv(v, [.1, .9])]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))


def stopped(F, m):
    """1期（200回）ごとの中止の回数"""
    return (F["apply"] < m).sum(1)


def pair(F, mean, spread):
    """下限5人と8人の中止の回数・差・何倍か（［平均, 下, 上］）と式の値"""
    a, b = stopped(F, 5), stopped(F, 8)
    return {"min5": band(mean_band(a)), "min8": band(mean_band(b)), "diff": band(mean_band(b - a)), "ratio": band(boot_band(lambda x, y: x / y, b, a)),
            "min5_formula": R(200 * exact_stop(5, mean, spread)), "min8_formula": R(200 * exact_stop(8, mean, spread))}


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(8); n = F["apply"]; a, b = stopped(F, 5), stopped(F, 8); p = exact_counts(8)
    out["main"] = {**pair(F, 8, SPREAD), "min5_sway": sway(a), "min8_sway": sway(b), "diff_sway": sway(b - a), "min5_min_max": [int(a.min()), int(a.max())], "min8_min_max": [int(b.min()), int(b.max())],
                   "min5_%": band(mean_band(a / 200), 100), "min8_%": band(mean_band(b / 200), 100), "min5_formula_%": R(100 * exact_stop(5, 8)), "min8_formula_%": R(100 * exact_stop(8, 8)),
                   "apply_mean": R(n.mean()), "apply_sd": R(n.std()), "apply_sd_formula": R((8 + (8 * SPREAD) ** 2) ** .5)}
    out["between_5_and_7"] = {str(k): {"counted": band(mean_band((n == k).sum(1))), "formula": R(200 * p[k])} for k in (5, 6, 7)}
    var = []
    for s in (0, .1, .3, .5):
        z = pair(F if s == SPREAD else make_field(8, s), 8, s)
        var.append({"spread": s, "apply_sd_formula": R((8 + (8 * s) ** 2) ** .5), **{f"{k}{e}": v for k in ("min5", "min8", "diff", "ratio") for e, v in zip(("", "_low", "_high"), z[k])}, "min5_formula": z["min5_formula"], "min8_formula": z["min8_formula"]})
    write_csv(RES / "by_spread.csv", var); out["by_spread"] = var
    mean = [{"mean": M, "min5_formula": R(200 * exact_stop(5, M)), "min8_formula": R(200 * exact_stop(8, M)), "min_equals_mean_formula": R(200 * exact_stop(M, M)), "min_equals_mean_formula_%": R(100 * exact_stop(M, M))} for M in range(6, 21)]
    write_csv(RES / "by_mean_formula.csv", mean); out["by_mean_formula"] = mean
    out["remade_fields"] = {str(s): {k: v for k, v in pair(make_field(8, seed=s), 8, SPREAD).items() if "formula" not in k} for s in (293701, 293702, 293703)}
    # ばらつき0の回数が式と合うか、種を変えて作り直した場でも見る
    out["remade_spread0"] = {str(s): {k: v for k, v in pair(make_field(8, 0, seed=s), 8, 0).items() if k in ("min5", "min8")} for s in (293701, 293702, 293703)}
    c = np.bincount(n.ravel(), minlength=31)
    write_csv(DATA / "apply_counts.csv", [{"apply": k, "sessions_per_200_counted": R(c[k] / TERMS), "sessions_per_200_formula": R(200 * p[k])} for k in range(31)])
    write_csv(DATA / "stopped_per_term.csv", [{"term": i + 1, "stopped_min5": int(x), "stopped_min8": int(y)} for i, (x, y) in enumerate(zip(a, b))])
    dump(out); M = out["main"]

    # 図1：申し込みの数ごとの回数と、2つの下限
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 6), sharex=True); k = np.arange(26); y = c[:26] / TERMS
    for ax, m, key in zip(axes, (5, 8), ("min5", "min8")):
        ax.bar(k[k < m], y[k < m], color=ORANGE, width=.78, label="中止になった回"); ax.bar(k[k >= m], y[k >= m], color=BLUE, width=.78, label="開いた回")
        ax.axvline(m - .5, color=INK, ls=":", lw=1.6, label="下限"); ax.set_title(f"下限{m}人：200回のうち中止は{R(M[key][0], 1)}回", fontsize=12); ax.set_ylabel("200回のうちの回数"); ax.set_ylim(0, 26); ax.legend(frameon=False, loc="upper right", fontsize=10)
    axes[1].set_xlabel("締めの日の申し込みの数（人）"); axes[1].set_xticks(range(0, 26, 2)); fig.suptitle("平均が同じ8人でも、下限を3人上げると中止の回は約2.9倍になる", y=.99); fig.tight_layout()
    save(fig, "a2937_two_minimums.png", SRC + "。2,000期の平均。26人以上の回は描いていない")

    # 図2：1期ごとの振れ
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    for v, m, col in ((a, 5, BLUE), (b, 8, ORANGE)):
        ax.hist(v, bins=np.arange(12, 128, 2) - .5, color=col, label=f"下限{m}人（平均{R(v.mean(), 1)}回）")
    ax.set_xlabel("1期（200回）のうち中止になった回数"); ax.set_ylabel("期の数（2,000期のうち）"); ax.legend(frameon=False); ax.set_ylim(0, None)
    ax.set_title("期ごとに振れても、2つの下限の中止の回数は重ならない" if a.max() < b.min() else "期ごとの中止の回数"); save(fig, "a2937_per_term.png", SRC + "。1本の棒は2回分の幅")

    # 図3：平均との近さ
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); x = [z["mean"] for z in mean]
    ax.plot(x, [z["min_equals_mean_formula"] for z in mean], "o-", color=ORANGE, label="下限を平均と同じ人数にする"); ax.plot(x, [z["min5_formula"] for z in mean], "o-", color=BLUE, label="下限は5人のまま")
    ax.set_ylim(0, 125); ax.set_xticks(x); ax.set_xlabel("申し込みの見込みの平均（人）"); ax.set_ylabel("200回のうち中止の回数"); ax.legend(frameon=False, loc="upper right", ncol=2)
    for q, key, dy in ((8, "min_equals_mean_formula", 5), (8, "min5_formula", 6)):
        v = mean[2][key]; ax.text(q + .1, v + dy, f"平均8人：{R(v, 1)}回", fontsize=10)
    ax.set_title("下限が平均と同じなら、平均6〜20人のどこでも約半分が中止になる（式）"); save(fig, "a2937_closeness.png", f"出典：作成者が置いた架空のデータ（記事{NO}）。場の置き方から式で出した値")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
