"""3364 雑音の大きさが録音ごとに違う200本で、線を全部−45にするのと、録音ごとの雑音の真ん中の値より10上に置くのとで、切れる無音と話を切る割合はそれぞれ何ポイント違うのか？（無音の切り取り）

共通の場（場の種3357）の録音に、録音ごとに違う雑音の平均（−63〜−47を200に等しく分けた値。配る順は乱数の種3364）を当てる。最短0.2秒・残す長さ0秒。
"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空の録音（乱数の種 3357・3364）"
REMAKES = (335701, 335702, 335703, 335704, 335705)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pc(band):
    """割合を%にする。0より下と100より上は止める"""
    return [min(max(100 * v, 0.0), 100.0) for v in band]


def pt(band): return [100 * v for v in band]


def share(F, C, key="rest"):
    """切れた無音の割合（rest）・話を切る割合（talk）と幅。%"""
    T = tally(F, C); return pc(ratio_band(T[key + "_cut"], T[key]))


def differ(F, C, D, key="rest"):
    """C の割合 − D の割合と幅。ポイント"""
    a, b = tally(F, C), tally(F, D); return pt(gap_band(a[key + "_cut"], a[key], b[key + "_cut"], b[key]))


def both(F, C): return {"rest": share(F, C), "talk": share(F, C, "talk"), "times": int(C["times"].sum())}


def span(rows, key):
    v = [r[key] for r in rows]; return [min(v), max(v)]


def band_lines(ax, x, B, across=False):
    B = np.array(B); (ax.hlines if across else ax.vlines)(x, B[:, 1], B[:, 2], color=INK, lw=1.1, zorder=5)


def spread(i=0, lo=-63, hi=-47):
    """録音ごとの雑音の平均。lo〜hi を200に等しく分けた真ん中の値を、でたらめな順に配る"""
    return lo + (hi - lo) * (np.random.default_rng([3364, i]).permutation(RECS) + 0.5) / RECS


def middle(F, x):
    """録音ごとの、無音の点の音量の真ん中の値［録音×1］"""
    return np.array([np.median(x[r][F["kind"][r] == 2]) for r in range(len(x))])[:, None]


def low_tenth(F, x):
    """録音全体の点を小さい順に並べた、下から1割の値［録音×1］"""
    w = np.sort(np.where(F["kind"] > 0, x, 99), 1); return np.array([w[r, int(np.ceil(.1 * F["total"][r])) - 1] for r in range(len(x))])[:, None]


def compare(F, x, line=LINE, up=10):
    A, B = cut(F, x, line), cut(F, x, middle(F, x) + up)
    return {"rest_same": share(F, A), "rest_own": share(F, B), "rest_diff": differ(F, B, A), "talk_same": share(F, A, "talk"), "talk_own": share(F, B, "talk"), "talk_diff": differ(F, B, A, "talk"), "times_same": int(A["times"].sum()), "times_own": int(B["times"].sum())}


def part(T, U, k, key):
    """録音の一部 k の中での、同じ線（T）と録音ごとの線（U）の割合と差"""
    a, n, b = T[key + "_cut"][k], T[key][k], U[key + "_cut"][k]; return {"same": pc(ratio_band(a, n)), "own": pc(ratio_band(b, n)), "diff": pt(gap_band(b, n, a, n))}


def main():
    out = checked(); F = make_field(); n = spread(); x = level(F, noise=n); mid = middle(F, x); A, B = cut(F, x), cut(F, x, mid + 10); a, b = tally(F, A), tally(F, B); o = np.argsort(n)
    out["placed"] = {"first5_noise": n[:5].tolist(), "first3_own_line": (mid + 10)[:3, 0].tolist(), "noise_mean": float(n.mean()), "lines_10_50_90": [float(q_inv(mid + 10, q)) for q in (.1, .5, .9)]}
    out["main"] = compare(F, x); s = 100 * a["rest_cut"] / a["rest"]; u = 100 * b["rest_cut"] / b["rest"]
    out["by_third"] = {nm: {"recs": len(k), "noise_from_to": [float(n[k].min()), float(n[k].max())], "rest": part(a, b, k, "rest"), "talk": part(a, b, k, "talk")} for nm, k in (("静かな67本", o[:67]), ("中ほどの66本", o[67:133]), ("うるさい67本", o[133:]))}
    out["under_half"] = {"same": int((s < 50).sum()), "own": int((u < 50).sum()), "lowest_noise": float(n[s < 50].min()), "own_min_rest_pct": float(u.min())}
    ts, tu = 100 * a["talk_cut"] / a["talk"], 100 * b["talk_cut"] / b["talk"]; out["recs_talk"] = {"own_more": int((tu > ts).sum()), "own_less": int((tu < ts).sum()), "equal": int((tu == ts).sum())}
    out["by_up"] = {str(p): both(F, cut(F, x, mid + p)) for p in (5, 7, 8, 10, 12, 15)}
    out["by_same_line"] = {f"−{-ln}": both(F, cut(F, x, ln)) for ln in (-50, -45, -42, -40, -37, -35)}
    C = cut(F, x, -40); out["own_minus_line40"] = {"rest": differ(F, B, C), "talk": differ(F, B, C, "talk")}
    out["by_spread"] = {"全部−55": compare(F, level(F))} | {nm: compare(F, level(F, noise=spread(0, lo, hi))) for nm, lo, hi in (("−59〜−51", -59, -51), ("−63〜−47", -63, -47), ("−67〜−43", -67, -43))}
    g = low_tenth(F, x); out["low_tenth"] = {**both(F, cut(F, x, g + 10)), "minus_middle_mean": float((g - mid).mean())}
    for nm, m in (("短い", .3), ("長い", 1.)):
        G = make_field(rest_mid=m); y = level(G, noise=n); h = low_tenth(G, y); out["low_tenth_rest_" + nm] = {**both(G, cut(G, y, h + 10)), "minus_middle_mean": float((h - middle(G, y)).mean()), "rest_share_pct": float(100 * (G["kind"] == 2).sum() / G["total"].sum())}
    out["remake"] = []
    for i, s_ in enumerate(REMAKES):
        G = make_field(s_); r = compare(G, level(G, noise=spread(i + 1))); out["remake"].append({"seed": s_, **{k: v[0] for k, v in r.items() if isinstance(v, list)}})
    out["remake_span"] = {k: span(out["remake"], k) for k in out["remake"][0] if k != "seed"}
    dump(out, "a3364_main.json")
    write(RES / "sweeps.csv", [{"changed": c, "value": nm, "rest_cut_pct": r["rest"][0], "talk_cut_pct": r["talk"][0], "times": r["times"]} for c, k in (("雑音の真ん中の値より何上か", "by_up"), ("全部同じ線", "by_same_line")) for nm, r in out[k].items()])
    write(DATA / "by_recording.csv", [{"recording": i + 1, "noise": float(n[i]), "own_line": float(mid[i, 0] + 10), "rest_same_pct": float(s[i]), "rest_own_pct": float(u[i]), "talk_same_pct": float(ts[i]), "talk_own_pct": float(tu[i])} for i in range(RECS)])

    # 図1：録音1本ずつ
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.6))
    for ax, p, q, col, t, top in ((axs[0], s, u, BLUE, "切れた無音（時間の割合、%）", 112), (axs[1], ts, tu, ORANGE, "話を切る割合（%）", 7.6)):
        ax.plot(n, p, "o", color=col, ms=4, label="線を全部−45"); ax.plot(n, q, "^", mfc="white", mec=col, ms=5, mew=.9, label="録音ごとの線（雑音の真ん中の値＋10）")
        ax.set(xlabel="録音ごとの雑音の平均（デシベル）", ylabel=t, ylim=(0, top)); ax.set_xticks([-60, -55, -50], ["−60", "−55", "−50"])
    axs[0].legend(frameon=False, fontsize=9, loc="lower left"); axs[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("−45の線は、うるさい録音で無音も話も切らなくなる。録音ごとの線は、うるさいほど話を多く切る", fontsize=13); save(fig, "a3364_by_recording.png", SRC + "。1つの印が録音1本、200本。最短0.2秒、残さない")

    # 図2：雑音の低い方から3つに分ける
    T = out["by_third"]; X = np.arange(4); fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.5)); m = out["main"]
    for ax, k, col, top, t in ((axs[0], "rest", BLUE, 128, "切れた無音（時間の割合、%）"), (axs[1], "talk", ORANGE, 5.2, "話を切る割合（%）")):
        V, W = [m[k + "_same"]] + [r[k]["same"] for r in T.values()], [m[k + "_own"]] + [r[k]["own"] for r in T.values()]
        ax.bar(X - .2, [v[0] for v in V], width=.38, color=col, label="線を全部−45"); ax.bar(X + .2, [v[0] for v in W], width=.38, color="white", edgecolor=col, hatch="///", label="録音ごとの線"); band_lines(ax, X - .2, V); band_lines(ax, X + .2, W)
        for i in range(4): ax.text(i - .2, V[i][2] + top * .012, f"{V[i][0]:.2f}", ha="center", fontsize=8.5); ax.text(i + .2, W[i][2] + top * .012, f"{W[i][0]:.2f}", ha="center", fontsize=8.5)
        ax.set_xticks(X, ["200本全部"] + list(T)); ax.set(ylabel=t, ylim=(0, top)); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.suptitle("話を切る割合は、静かな録音では減り、うるさい録音では増える", fontsize=13); save(fig, "a3364_by_third.png", SRC + "。雑音の低い方から67・66・67本。最短0.2秒、残さない。細い線は95%の幅")

    # 図3：無音と話の組み合わせ
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); U, L = out["by_up"], out["by_same_line"]
    ax.plot([r["talk"][0] for r in L.values()], [r["rest"][0] for r in L.values()], "o-", color=BLUE, ms=6, label="全部同じ線（印の横は線の高さ）"); ax.plot([r["talk"][0] for r in U.values()], [r["rest"][0] for r in U.values()], "^--", color=BLUE, mfc="white", ms=7, label="録音ごとの線（印の横は何上に置くか）")
    for k, r in L.items(): ax.annotate(k, (r["talk"][0], r["rest"][0]), (4, -14), textcoords="offset points", fontsize=8.5)
    for k, r in U.items(): ax.annotate("＋" + k, (r["talk"][0], r["rest"][0]), (-6, 7), textcoords="offset points", fontsize=8.5, ha="right" if k in "78" else "center")
    ax.set(xlabel="話を切る割合（%）", ylabel="切れた無音（時間の割合、%）", xlim=(0, 6), ylim=(0, 112)); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("無音を同じだけ切るのに、話をどれだけ切るか"); save(fig, "a3364_rest_and_talk.png", SRC + "。録音200本の合計。最短0.2秒、残さない")


if __name__ == "__main__":
    main()
