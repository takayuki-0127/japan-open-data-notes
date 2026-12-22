"""3101 並んだ番号を100年の幅に等間隔に当てて年と読むと、本当の年から平均何年ずれるか（出土品の並べ方）

場所の年が均しく散る場と、30か所のうち18か所が40〜60年に集まる場を、同じ読み方で比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, peaks, type_share, draw_types, arrange, rank_corr, turn, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SITES, SPAN, TYPES, LENGTH, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3101
GATHER = 18                                 # 同じころに集める場所の数（6割）
FAR = 20.0                                  # 「大きく外れた」と数える年の差
EVEN = (np.arange(1, SITES + 1) - .5) * SPAN / SITES      # i 番の場所を読む年：(i−0.5)×100÷30
ENDS = np.linspace(0, SPAN, SITES)          # 別の読み方：1番を0年、30番を100年に当てる
REMAKE = (309301, 309302, 309303, 309304, 309305)      # 場を作り直すときの種
PEAKSETS = {"wide": peaks(TYPES, -20, 120), "narrow": peaks(TYPES, 10, 90)}      # 型の山を外まで／内側だけに置く確かめ
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def swing(v):
    """1回ごとの振れ［10%点, 90%点］"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def ratio_band(x, y):
    """平均どうしの比 x÷y と、回を束にした引き直しの幅"""
    return list(boot_band(lambda a, b: a / b, x, y))


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3093）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def by_chance(sites=SITES):
    """場所をでたらめに並べ、向きだけそろえた番［回×場所］。手がかりがないときの値を出すのに使う"""
    return turn(np.argsort(np.random.default_rng([FIELD_SEED, 5]).random((RUNS, sites)), 1) + 1)


def crowd(F, seed, lo=40., width=20., k=GATHER):
    """でたらめに選んだ k か所の年を、lo から width 年のあいだに均しく置き直す"""
    r = np.random.default_rng([seed, 4]).random(F["t"].shape); m = np.zeros(r.shape, bool)
    np.put_along_axis(m, np.argsort(r, 1)[:, :k], True, 1)
    u = np.random.default_rng([seed, 5]).random(r.shape)
    return dict(F, t=np.sort(np.where(m, lo + width * u, F["t"]), 1))


def read_years(F, n=30, years=EVEN, center=None, length=LENGTH):
    """並べた番を年に直したときの、回ごとのずれ（年）など"""
    q = arrange(F, draw_types(F, type_share(F["t"], center, length), n)); t = F["t"]
    return {"off": np.abs(years[q - 1] - t), "true_order": np.abs(years - t).mean(1), "corr": rank_corr(q), "place": q}


def pair(F, G, **kw):
    """均しい場 F と集まった場 G を同じ読み方で比べる"""
    a, c = read_years(F, **kw), read_years(G, **kw); x, y = a["off"].mean(1), c["off"].mean(1); p, q = a["true_order"], c["true_order"]
    one = lambda r: {"off": band(r["off"].mean(1)), "off_swing": swing(r["off"].mean(1)), "true_order": band(r["true_order"]), "far_pct": band(100. * (r["off"] > FAR).mean(1)), "corr": band(r["corr"])}
    return {"even": one(a), "crowd": one(c), "widen": band(y - x), "times": ratio_band(y, x), "true_order_widen": band(q - p), "true_order_share_pct": {"even": [100 * v for v in ratio_band(p, x)], "crowd": [100 * v for v in ratio_band(q, y)]}}


def main():
    out = {"field_check": check_field()}
    F = make_field(); G = crowd(F, NO); t0, t1 = F["t"], G["t"]
    out["main"] = pair(F, G)
    r0, r1 = read_years(F), read_years(G); inn = (t1 >= 40) & (t1 <= 60)
    out["crowd_inside_40_60"] = {"sites": band(inn.sum(1)), "off_inside": band((r1["off"] * inn).sum(1) / inn.sum(1)), "off_outside": band((r1["off"] * ~inn).sum(1) / (~inn).sum(1)),
                                 "read_width_true_order": band(EVEN[29 - np.argmax(inn[:, ::-1], 1)] - EVEN[np.argmax(inn, 1)])}
    z = by_chance(); out["by_chance"] = {"corr": band(rank_corr(z)), "even": band(np.abs(EVEN[z - 1] - t0).mean(1)), "crowd": band(np.abs(EVEN[z - 1] - t1).mean(1))}
    out["no_noise_corr"] = {k: float(rank_corr(arrange(A, type_share(A["t"]))).mean()) for k, A in (("even", F), ("crowd", G))}      # 割合をそのまま並べたときの相関
    out["finds"] = {str(n): pair(F, G, n=n) for n in (10, 100)}
    out["where"] = {nm: pair(F, crowd(F, NO, *a)) for nm, a in {"0_20": (0.,), "80_100": (80.,), "35_65": (35., 30.), "40_60_12sites": (40., 20., 12)}.items()}
    out["ends_0_100"] = pair(F, G, years=ENDS)
    out["peaks"] = {k: pair(F, G, center=c) for k, c in PEAKSETS.items()}
    out["length"] = {str(int(L)): pair(F, G, length=L) for L in (18., 60.)}
    out["remake"] = []
    for i, s in enumerate(REMAKE):
        A = make_field(s); e = pair(A, crowd(A, NO * 100 + i + 1)); out["remake"].append({"seed": s, "even": e["even"]["off"][0], "crowd": e["crowd"]["off"][0], "widen": e["widen"][0], "times": e["times"][0]})
    out["remake_range"] = {k: span([e[k] for e in out["remake"]]) for k in ("even", "crowd", "widen", "times")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("main", out["main"])] + [(f"finds_{k}", v) for k, v in out["finds"].items()] + [(f"crowd_{k}", v) for k, v in out["where"].items()] + [("read_ends_0_100", out["ends_0_100"])] \
        + [(f"peaks_{k}", v) for k, v in out["peaks"].items()] + [(f"length_{k}", v) for k, v in out["length"].items()]
    write_csv(RES / "cases.csv", [{"case": k, **flat("even_off", v["even"]["off"]), **flat("crowd_off", v["crowd"]["off"]), **flat("widen", v["widen"]), "even_true_order": v["even"]["true_order"][0], "crowd_true_order": v["crowd"]["true_order"][0],
                                   "even_far_pct": v["even"]["far_pct"][0], "crowd_far_pct": v["crowd"]["far_pct"][0], "even_corr": v["even"]["corr"][0], "crowd_corr": v["crowd"]["corr"][0]} for k, v in cases])
    write_csv(DATA / "year_by_number.csv", [{"number": i + 1, "read_year": float(EVEN[i]), "even_true_year": float(t0[:, i].mean()), "crowd_true_year": float(t1[:, i].mean())} for i in range(SITES)])

    # ---- 図1：2つの場のずれと、並びが完全に正しいときのずれ ----
    M = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 4.9))
    for i, (k, col, nm) in enumerate((("even", BLUE, "場所の年が均しく散る場"), ("crowd", ORANGE, "6割が40〜60年に集まる場"))):
        for d, b, c, lb in ((-.2, M[k]["off"], col, nm + "（割合で並べた順）"), (.2, M[k]["true_order"], GRAY, "本当の古い順のまま当てたとき" if i == 0 else None)):
            ax.bar(i + d, b[0], width=.38, color=c, label=lb); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4); ax.text(i + d, b[2] + .3, show(b[0]) + "年", ha="center", fontsize=11)
    ax.set_xticks((0, 1)); ax.set_xticklabels(("年が均しく散る場", "6割が40〜60年に集まる場")); ax.set_ylabel("読んだ年と本当の年の差の平均（年）"); ax.set_ylim(0, 23)
    h, l = ax.get_legend_handles_labels(); o = [0, 2, 1]; ax.legend([h[j] for j in o], [l[j] for j in o], frameon=False, fontsize=10, loc="upper left")
    ax.set_title("6割が同じころに集まると、並びが正しくても年の読みは大きく外れる")
    save(fig, f"a{NO}_years_off.png", SRC + "1か所30個。細い縦線は95%の幅", y=-.03)

    # ---- 図2：番号ごとの、読む年と本当の年 ----
    fig, ax = plt.subplots(figsize=(8.4, 5)); x = np.arange(1, SITES + 1); ax.axhspan(40, 60, color=INK, alpha=.06, lw=0)
    ax.plot(x, EVEN, color=INK, ls=":", lw=1.6, label="番号から読む年（等間隔）")
    ax.plot(x, t0.mean(0), color=BLUE, marker="o", ms=5, lw=0, label="本当の年の平均：均しく散る場"); ax.plot(x, t1.mean(0), color=ORANGE, marker="D", ms=5, lw=0, label="本当の年の平均：6割が40〜60年に集まる場")
    ax.text(30.3, 41, "40〜60年", ha="right", va="bottom", fontsize=9.5, color=INK); ax.set_xlabel("本当の古い順の番号（1番がいちばん古い）"); ax.set_ylabel("年（0が古く、100が新しい）"); ax.set_xlim(0, 31); ax.set_ylim(0, 100)
    ax.set_xticks((1, 5, 10, 15, 20, 25, 30)); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("集まった場では、番号が1つ進んでも年は等間隔には進まない")
    save(fig, f"a{NO}_year_by_number.png", SRC + "5,000回の平均。並べまちがいのない、本当の古い順で描いた", y=-.03)

    # ---- 図3：集まるころ・出た数を変える ----
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.7), sharey=True, gridspec_kw={"width_ratios": (5, 6)})
    W = out["where"]; bars = [("集まり\nなし", M["even"], BLUE), ("0〜20年", W["0_20"]["crowd"], ORANGE), ("40〜60年\n（主）", M["crowd"], ORANGE), ("80〜100年", W["80_100"]["crowd"], ORANGE), ("35〜65年", W["35_65"]["crowd"], ORANGE)]
    for i, (nm, v, col) in enumerate(bars):
        b = v["off"]; axs[0].bar(i, b[0], width=.62, color=col); axs[0].plot([i, i], b[1:], color=INK, lw=1.4); axs[0].text(i, b[2] + .4, show(b[0], 1), ha="center", fontsize=10)
    axs[0].set_xticks(range(5)); axs[0].set_xticklabels([b[0] for b in bars], fontsize=9.5); axs[0].set_xlabel("6割の場所が集まるころ（1か所30個）"); axs[0].set_ylabel("読んだ年と本当の年の差の平均（年）")
    E = {10: out["finds"]["10"], 30: M, 100: out["finds"]["100"]}
    for i, v in enumerate(E.values()):
        for d, k, col, nm in ((-.2, "even", BLUE, "均しく散る場"), (.2, "crowd", ORANGE, "6割が集まる場")):
            b = v[k]["off"]; axs[1].bar(i + d, b[0], width=.38, color=col, label=nm if i == 0 else None); axs[1].plot([i + d] * 2, b[1:], color=INK, lw=1.4); axs[1].text(i + d, b[2] + .4, show(b[0], 1), ha="center", fontsize=10)
    for k, ls, nm in (("even", ":", "均しく散る場"), ("crowd", "--", "6割が集まる場")):
        b = M[k]["true_order"][0]; axs[1].plot((-.42, 2.46), (b, b), color=GRAY, ls=ls, lw=2, label="本当の古い順のまま当てたとき：" + nm); axs[1].text(2.5, b, show(b, 1), va="center", fontsize=10, color=INK)
    axs[1].set_xlim(-.55, 2.8); axs[1].set_xticks(range(3)); axs[1].set_xticklabels([f"{n}個" for n in E]); axs[1].set_xlabel("1か所で出た数（集まるころは40〜60年）"); axs[0].set_ylim(0, 31)
    h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=10, ncol=2, loc="upper center", bbox_to_anchor=(.5, .97))
    fig.suptitle("ずれは集まるころで変わり、出た数を増やしても、等間隔に当てる分は残る", fontsize=13, y=1.02); fig.subplots_adjust(top=.84, wspace=.08)
    save(fig, f"a{NO}_where_and_finds.png", SRC + "細い縦線は95%の幅", y=-.05)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
