"""3063 物が出た穴の数に1穴の受け持つ広さを掛けて場所の広さを見込むと、径30mの場所1か所ごとの見込みは平均何%外れるのか？（試し掘りの間隔）

共通の場（場の種3057、5,000回）で、20か所とも径30m、当たった穴からは必ず物が出ると置く。
物が出た穴の数×1穴の受け持つ広さ（20mおきなら400㎡）を場所の広さの見込みとし、本当の広さからの外れを1か所ごとに数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3063
SRC = "出典：作成者が置いた架空のデータ（記事3063、乱数の種 3057）"
REMAKE = tuple(range(306301, 306306))      # 場を作り直す確かめの種


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def pct(f):
    """1回ごとの割合（%）"""
    return 100. * f.mean(-1)


def rng(*k):
    return np.random.default_rng(list(k))


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """図に付ける幅（平均と、平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def sg(x, nd=1):
    """符号つきの表示"""
    v = round_half_up(x, nd); return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.{nd}f}"


EB = {"ecolor": INK, "elinewidth": 1}

def area(d):
    """径 d の円の広さ（㎡）"""
    return np.pi * d * d / 4


def ratio(x, y):
    return x / y


def summary(n, d, s):
    """物が出た穴の数 n［回×場所］から、見込みの外れをまとめる。off は向きなし、signed は向き付き、found は見つかった場所だけ"""
    e = 100 * (n * s * s / area(d) - 1); f = n > 0
    return {"diam_m": d, "step_m": s, "true_area": float(area(d)), "off_pct": m3(np.abs(e).mean(1)), "signed_pct": m3(e.mean(1)), "found_share_pct": m3(pct(f)),
            "found_off_pct": b3(ratio, (np.abs(e) * f).sum(1), f.sum(1)), "found_signed_pct": b3(ratio, (e * f).sum(1), f.sum(1))}


def formula(d, s, cells=1000):
    """比べる式：並びの1ますを細かく区切り、場所の真ん中がそこに来たときの当たる穴の数から外れを出して平均する"""
    g = (np.arange(cells) + .5) / cells * s; c = np.zeros(200)
    for part in np.array_split(g, 10):
        x, y = np.meshgrid(g, part); c += np.bincount(hit_count(np.stack([x, y], -1), d, s).ravel(), minlength=200)
    w = c / c.sum(); e = 100 * (np.arange(200) * s * s / area(d) - 1)
    return {"diam_m": d, "step_m": s, "off_pct": float(w @ np.abs(e)), "found_signed_pct": float(w[1:] @ e[1:] / w[1:].sum()), "found_share_pct": float(100 * (1 - w[0]))}


def long_hits(xy, d, step, times, ang):
    """広さが径 d の円と同じで、長さが幅の times 倍ある長円に当たった穴の数"""
    a, c = d / 2 * np.sqrt(times), d / 2 / np.sqrt(times); dx, dy, _, _ = holes_near(xy, step, a); co, si = np.cos(ang)[..., None], np.sin(ang)[..., None]
    return (((dx * co + dy * si) / a) ** 2 + ((dy * co - dx * si) / c) ** 2 < 1).sum(-1)


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); XY = F["xy"]; n = hit_count(XY, 30., 20.); e = 100 * (n * 400 / area(30.) - 1)
    res["main"] = {**summary(n, 30., 20.), "formula": formula(30., 20.)}
    res["by_holes"] = [{"holes": k, "estimate_m2": 400 * k, "share_pct": float(100 * (n == k).mean()), "signed_pct": float(100 * (400 * k / area(30.) - 1))} for k in range(1, n.max() + 1)]
    res["pooled"] = [{"sites": k, "off_pct": m3(np.abs(e.reshape(RUNS, SITES // k, k).mean(-1)).mean(1))} for k in (1, 2, 5, 10, 20)]
    res["pooled_swing_20"] = swing(e.mean(1))
    res["by_diam"] = [summary(hit_count(XY, d, 20.), d, 20.) for d in (10., 15., 20., 24., 28., 30., 40., 50., 60.)]
    res["by_diam_formula"] = [formula(r["diam_m"], 20.) for r in res["by_diam"]]
    res["by_step"] = [summary(hit_count(XY, d, s), d, s) for s, d in ((30., 30.), (20., 30.), (15., 30.), (10., 30.), (5., 30.), (10., 15.))]
    res["by_step_formula"] = [formula(r["diam_m"], r["step_m"]) for r in res["by_step"]]
    ev = ((F["u"] < .5) & (np.arange(MAX_HIT) < n[..., None])).sum(-1); A = rng(NO, 4).random((RUNS, SITES)) * np.pi
    res["other"] = [{"setting": k, **summary(v, 30., 20.)} for k, v in (("物の出る割合50%", ev), ("1列ごとに半分ずらす", hit_count(XY, 30., 20., stagger=True)), ("長さが幅の4倍の場所", long_hits(XY, 30., 20., 4, A)))]
    res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); a = hit_count(G["xy"], 30., 20.); z = summary(a, 30., 20.)
        res["remake"].append({"seed": sd, "off_pct": z["off_pct"], "signed_pct": z["signed_pct"], "pooled20_off_pct": m3(np.abs(100 * (a * 400 / area(30.) - 1).mean(1)))})
    json.dump(res, open(RES / "a3063_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_diam.csv", res["by_diam"]); write_csv(RES / "by_step.csv", res["by_step"]); write_csv(RES / "by_holes.csv", res["by_holes"]); write_csv(RES / "other_settings.csv", res["other"])
    line = [formula(float(d), 20., 300) for d in np.arange(10, 60.5, 1.)]; write_csv(DATA / "formula_by_diam.csv", line); write_csv(DATA / "pooled.csv", res["pooled"])

    # 図1：見込みの値と割合
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); H = res["by_holes"]
    ax.bar([z["estimate_m2"] for z in H], [z["share_pct"] for z in H], 160, color=BLUE, label="見込みがこの広さになった場所の割合")
    for z in H: ax.text(z["estimate_m2"], z["share_pct"] + 1.2, f"{t(z['share_pct'], 1)}%\n（外れ{sg(z['signed_pct'])}%）", ha="center", fontsize=10)
    ax.plot([area(30.)] * 2, [0, 65], color=GRAY, lw=2, ls="--", label=f"本当の広さ {t(area(30.), 1)}㎡", zorder=0); ax.set_xticks([400, 800, 1200, 1600]); ax.set_xticklabels([f"{z['estimate_m2']:,}㎡\n（穴{z['holes']}つ）" for z in H]); ax.set_ylim(0, 88)
    ax.set_xlabel("見込んだ広さ（物が出た穴の数×400㎡）"); ax.set_ylabel("場所の割合（%）"); ax.set_title("径30mの場所の見込みは4通りの値しか取らない"); ax.legend(frameon=False, loc="upper right")
    save(fig, "a3063_four_values.png", SRC + "。20mおき、必ず物が出る。10万か所", y=-.06)

    # 図2：径ごとの外れ
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6)); X = [z["diam_m"] for z in line]
    for ax, k, tt, yl in ((axes[0], "off_pct", "外れの大きさ（全部の場所）", "外れの大きさの平均（%）"), (axes[1], "found_signed_pct", "見つかった場所だけの、向き付きの外れ", "見込みが本当より何%広いか")):
        lo = 0 if k == "off_pct" else 15; q = [z for z in line if z["diam_m"] >= lo]; r = [z for z in res["by_diam"] if z["diam_m"] >= lo]
        ax.plot([z["diam_m"] for z in q], [z[k] for z in q], color=GRAY, lw=1.6, label="式の値"); v, er = err(r, k)
        ax.errorbar([z["diam_m"] for z in r], v, yerr=er, color=BLUE, ls="none", marker="o", ms=6, ecolor=INK, elinewidth=1, label="数えた値"); ax.set_xlabel("場所の径（m）"); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12); ax.legend(frameon=False, loc="upper right"); ax.set_xlim(8, 62)
    axes[0].set_ylim(0, 175); axes[1].set_ylim(-10, 140); axes[1].axhline(0, color=INK, ls=":", lw=1.2); axes[1].text(20, 80, f"径10mは{sg(res['by_diam'][0]['found_signed_pct'][0], 0)}%（図の外）", fontsize=9)
    fig.suptitle("1か所ごとの見込みの外れは、径で変わる（20mおき）", fontsize=13); fig.tight_layout()
    save(fig, "a3063_by_diameter.png", SRC + "。必ず物が出る。縦の細い線は5,000回の平均の幅")

    # 図3：何か所を合わせるか
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); v, er = err(res["pooled"], "off_pct"); K = np.arange(len(v)); ax.bar(K, v, .6, yerr=er, color=BLUE, error_kw=EB, label="外れの大きさの平均")
    for i, z in zip(K, v): ax.text(i, z + .7, f"{t(z, 1)}%", ha="center")
    ax.set_xticks(K); ax.set_xticklabels([f"{z['sites']}か所" if z["sites"] > 1 else "1か所ごと" for z in res["pooled"]]); ax.set_ylim(0, 31); ax.set_ylabel("本当の広さからの外れ（%）"); ax.set_xlabel("広さを合計する場所の数"); ax.set_title("合計では合っていくが、1か所ごとには約25%外れる（径30m・20mおき）"); ax.legend(frameon=False, loc="upper right")
    save(fig, "a3063_pooled.png", SRC + "。必ず物が出る。縦の細い線は5,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
