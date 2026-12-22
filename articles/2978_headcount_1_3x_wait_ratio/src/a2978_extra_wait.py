"""2978 窓口の人数の偏りが平均の1.3倍のとき、いちばん多い窓口の待ちは平均の窓口の何倍になり、
偏りを半分の1.15倍に減らすと、待ちの上乗せも半分になるのか？（受付の窓口）

共通の場（場の種2973）の来る時刻と受付の時間を使い、窓口6つのうち1つに来る人の割合だけを決めて流す。
平均の窓口＝6分の1、偏り t 倍の窓口＝6分の t。人の選び方は場面の乱数 [2978, 4]。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の催しの受付（記事2978、乱数の種 2973・2978）"
K = 6
M = 60.0


def band(v):
    """催しごとの値：平均、平均の幅（±1.96×標準偏差÷√回数）、1回の催しの振れ（10%点〜90%点）"""
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi, "q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9))}


def rband(fn, *cols):
    """1,000回の平均どうしの割り算と、催しを束にした引き直しの幅"""
    m, lo, hi = boot_band(fn, *cols)
    return {"mean": m, "lo": lo, "hi": hi}


def wcsv(folder, name, rows):
    ks = list(rows[0])
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, **bands):
    """幅つきの値を、csv の1行に平らに並べる"""
    r = {"setting": name}
    for k, b in bands.items():
        for z in ("mean", "lo", "hi"):
            r[f"{k}_{z}"] = b[z]
    return r


def err(b):
    return [[b["mean"] - b["lo"]], [b["hi"] - b["mean"]]]


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def one_window(F, V, times):
    """人数が平均の times 倍の窓口1つだけを流す。返り値：催しごとの待ちの平均（分）、最大（分）、人数"""
    inn = V < times / K
    w = serve_lines(F["arr"], np.where(inn, 0, 1), np.where(inn, F["svc"], 0.), 2)[0]
    w = np.where(inn, w, 0.); n = inn.sum(1)
    return w.sum(1) / M / n, w.max(1) / M, n


def compare(F, V):
    """平均・1.15倍・1.3倍の窓口の待ちと、残る上乗せ"""
    b, h, t = (one_window(F, V, q)[0] for q in (1., 1.15, 1.3))
    return {"avg": band(b), "w115": band(h), "w130": band(t), "times130": rband(lambda x, y: x / y, t, b), "times115": rband(lambda x, y: x / y, h, b),
            "extra115": band(h - b), "extra130": band(t - b), "remain_pct": rband(lambda x, y, z: 100 * (y - z) / (x - z), t, h, b),
            "gap_from_half": band((h - b) - (t - b) / 2)}, t


def main():
    out = {"field_check": checked()}
    F = make_field(); V = np.random.default_rng([2978, 4]).random(F["u"].shape)
    A, t_peak = compare(F, V); out["main"] = A
    out["formula"] = {f"last30_work_over_time_{n}": PEOPLE / K * q * .5 * SVC_MEAN / PEAK_SEC for n, q in (("avg", 1.), ("w115", 1.15), ("w130", 1.3))}
    out["formula"].update({f"whole_work_over_time_{n}": PEOPLE / K * q * SVC_MEAN / OPEN_SEC for n, q in (("avg", 1.), ("w115", 1.15), ("w130", 1.3))})

    # ---- 偏りを変える ----
    B = one_window(F, V, 1.); by_t = []
    for q in (.9, 1., 1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 1.7):
        a = one_window(F, V, q)
        by_t.append({"imbalance": q, **{k: x for k, x in flat("", people=band(a[2]), wait=band(a[0]), times=rband(lambda x, y: x / y, a[0], B[0]), extra=band(a[0] - B[0]),
                     max=band(a[1]), max_times=rband(lambda x, y: x / y, a[1], B[1])).items() if k != "setting"}})
    out["by_imbalance"] = by_t; wcsv(RES, "by_imbalance.csv", by_t)

    # ---- 半分にするのをほかの偏りから始める ----
    halves = []
    W = {q: one_window(F, V, q)[0] for q in (1.1, 1.2, 1.25, 1.35, 1.5, 1.7)}
    for a, b in ((1.2, 1.1), (1.5, 1.25), (1.7, 1.35)):
        halves.append({"from": a, "to": b, **{k: x for k, x in flat("", remain=rband(lambda x, y, z: 100 * (y - z) / (x - z), W[a], W[b], B[0])).items() if k != "setting"}})
    out["other_halves"] = halves; wcsv(RES, "other_halves.csv", halves)

    # ---- 場の置き方を変える ----
    setts = [("主な場", {}), ("均した来方", dict(peak_share=.25)), ("最後の30分に7割", dict(peak_share=.7)), ("受付15秒", dict(svc_mean=15.)), ("受付30秒", dict(svc_mean=30.)),
             ("受付の時間が全員同じ", dict(svc_log_sd=0.)), ("受付の時間の対数の幅1", dict(svc_log_sd=1.))]
    var = []; t_even = None
    for name, kw in setts:
        C, t = compare(make_field(**kw), V) if kw else (A, t_peak)
        if name == "均した来方": t_even = t
        var.append(flat(name, **C))
    out["variants"] = var; wcsv(RES, "variants.csv", var)
    out["w130_even_minus_peak"] = band(t_even - t_peak)

    remade = []
    for sd in (297801, 297802, 297803):
        C, _ = compare(make_field(sd), V); remade.append({"seed": sd, **{k: x for k, x in flat("", times130=C["times130"], extra130=C["extra130"], extra115=C["extra115"], remain=C["remain_pct"]).items() if k != "setting"}})
    out["remade_fields"] = remade; wcsv(RES, "remade_fields.csv", remade)
    finish(out, "a2978_main.json")

    # ---- 図 ----
    S = [b for b in by_t if b["imbalance"] >= 1]; slope = A["extra130"]["mean"] / .3
    wcsv(DATA, "extra_by_imbalance.csv", [{"imbalance": b["imbalance"], "extra_min": b["extra_mean"], "proportional_line_min": slope * (b["imbalance"] - 1)} for b in S])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot([b["imbalance"] for b in S], [b["extra_mean"] for b in S], color=LIGHT, lw=2.5, marker="o", ms=5, zorder=1, label="数えた上乗せ（ほかの偏り）")
    ax.plot([1, 1.7], [0, slope * .7], color=INK, lw=1.1, ls=":", label="1.3倍の値から、偏りに比例するとした線")
    for q, c, mk, y, lb in ((1., GRAY, "D", 0., "平均の窓口"), (1.15, PURPLE, "s", A["extra115"]["mean"], "1.15倍の窓口"), (1.3, BLUE, "o", A["extra130"]["mean"], "1.3倍の窓口")):
        ax.plot(q, y, mk, color=c, ms=9, ls="none", label=lb, zorder=3)
    ax.annotate(f"{round_half_up(A['extra130']['mean'], 2):.2f}分", (1.3, A["extra130"]["mean"]), xytext=(9, -14), textcoords="offset points")
    ax.annotate(f"{round_half_up(A['extra115']['mean'], 2):.2f}分（1.3倍のときの{round_half_up(A['remain_pct']['mean'], 1)}%。半分の線の値は{round_half_up(A['extra130']['mean'] / 2, 2):.2f}分）", (1.15, A["extra115"]["mean"]), xytext=(9, -16), textcoords="offset points", fontsize=10)
    for b in S[-2:]: ax.annotate(f"{round_half_up(b['extra_mean'], 2):.2f}分", (b["imbalance"], b["extra_mean"]), xytext=(-9, 4), textcoords="offset points", ha="right", fontsize=10)
    ax.set_xticks([1, 1.15, 1.3, 1.5, 1.7]); ax.set_xticklabels(["1倍", "1.15倍", "1.3倍", "1.5倍", "1.7倍"])
    ax.set_xlabel("窓口の人数の偏り（平均の何倍か）"); ax.set_ylabel("平均の窓口より長い待ち（上乗せ、分）"); ax.set_ylim(-.6, 16.8)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("主な場では、偏りを半分にすると上乗せもほぼ半分になる")
    save(fig, "a2978_extra_by_imbalance.png", SRC + "。窓口6つ、1,000回の平均")

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    vs = [{**b, "setting": "主な場（1.3倍→1.15倍）" if b["setting"] == "主な場" else b["setting"]} for b in var]
    vs += [{"setting": f"もとの偏り{h['from']}倍→{h['to']}倍", **{f"remain_pct_{z}": h[f"remain_{z}"] for z in ("mean", "lo", "hi")}} for h in halves]
    vs = sorted(vs, key=lambda b: b["remain_pct_mean"]); lo, hi = (round_half_up(vs[i]["remain_pct_mean"], 1) for i in (0, -1))
    for k, b in enumerate(vs):
        ax.barh(k, b["remain_pct_mean"], .6, color=PURPLE, hatch="//", edgecolor="white", label="偏りを半分にした窓口に残る上乗せ" if k == 0 else None)
        ax.errorbar(b["remain_pct_mean"], k, xerr=[[b["remain_pct_mean"] - b["remain_pct_lo"]], [b["remain_pct_hi"] - b["remain_pct_mean"]]], color=INK, capsize=3, lw=1.2)
        ax.text(52.5, k, f"{round_half_up(b['remain_pct_mean'], 1):.1f}%", va="center", fontsize=10)
    ax.axvline(50, color=INK, ls=":", lw=1.3, label="ちょうど半分（50%）", zorder=0)
    ax.set_yticks(range(len(vs))); ax.set_yticklabels([b["setting"] for b in vs]); ax.set_xlim(0, 62); ax.set_ylim(-.6, len(vs) + .5)
    ax.set_xticks(range(0, 51, 10)); ax.set_xlabel("残る上乗せ（半分にする前の上乗せを100%として）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title(f"偏りを半分にしたとき残る上乗せは、置き方で{lo:.1f}〜{hi:.1f}%")
    save(fig, "a2978_remaining_by_setting.png", SRC + "。黒い線は引き直しの幅")

    fig, ax = plt.subplots(figsize=(8, 4.4)); D = {b["setting"]: b for b in var}
    for k, nm in enumerate(("主な場", "均した来方")):
        for dx, key, c, h, lb in ((-.26, "avg", GRAY, None, "平均の窓口"), (0, "w115", PURPLE, "//", "1.15倍の窓口"), (.26, "w130", BLUE, None, "1.3倍の窓口")):
            b = {z: D[nm][f"{key}_{z}"] for z in ("mean", "lo", "hi")}
            ax.bar(k + dx, b["mean"], .24, color=c, hatch=h, edgecolor="white", label=lb if k == 0 else None); ax.errorbar(k + dx, b["mean"], err(b), color=INK, capsize=3, lw=1.2)
            ax.text(k + dx, b["hi"] + .25, f"{round_half_up(b['mean'], 2):.2f}分", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["最後の30分に半分が来る（主な場）", "2時間に均して来る"]); ax.set_ylabel("待ちの平均（分）"); ax.set_ylim(0, 17)
    ax.legend(frameon=False, ncol=3, fontsize=9.5, loc="upper left"); ax.set_title("倍率の大きさは、平均の窓口がどれだけ待つかで変わる")
    save(fig, "a2978_wait_peak_vs_even.png", SRC + "。窓口6つ、1,000回の平均。黒い線は平均の幅")


if __name__ == "__main__":
    main()
