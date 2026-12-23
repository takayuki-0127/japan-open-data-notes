"""3362 残す長さの合計が同じ0.2秒でも、話の終わりの側だけに残すのと次の話の始めの側だけに残すのとで、話を切る割合は何倍違うのか？（無音の切り取り）

共通の場（場の種3357）を使う。線−45・最短0.2秒。残す側だけを変え、同じ録音で対にして比べる。場面の乱数は使わない。
"""
import csv, json
from common import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

SRC = "出典：作成者が置いた架空の録音（乱数の種 3357）"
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


def talk_ground(ax, F, r, lo, hi):
    """見本図の背景：話の区間をうすい青で塗る"""
    for g in range(0, F["size"].shape[1], 2):
        a, b = max(F["begin"][r, g], lo), min(F["stop"][r, g], hi)
        if a < b: ax.axvspan(a / 100, b / 100, color=LIGHT, alpha=.45, lw=0)


def cut_ribbon(ax, F, C, r, lo, hi, y, h):
    """切る所の帯：無音は青、話は橙"""
    m, k = C["mask"][r, lo:hi], F["kind"][r, lo:hi]
    for on, col in ((m & (k == 2), BLUE), (m & (k == 1), ORANGE)):
        d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)): ax.add_patch(plt.Rectangle(((lo + a) / 100, y), (b - a) / 100, h, color=col, lw=0))


SAMPLE = [Line2D([], [], color=INK, lw=.9, label="音量"), Line2D([], [], color=INK, ls=":", label="線"), Patch(fc=LIGHT, alpha=.45, label="話の区間"), Patch(fc=BLUE, label="切れた無音"), Patch(fc=ORANGE, label="切られた話")]


def sides(F, x, p=20, **k): return cut(F, x, before_talk=p, **k), cut(F, x, after_talk=p, **k)      # 始めの側だけ、終わりの側だけ


def under(n, line=LINE):
    """式：波も雑音もないとき、長さ n 点の下がり方で線の下に入る点の数"""
    return int((TALK - DEPTH * np.arange(1, n + 1) / n < line).sum())


def compare(F, x, p=20, **k):
    A, B = sides(F, x, p, **k); a, b = tally(F, A), tally(F, B)
    return {"start_side": share(F, A, "talk"), "end_side": share(F, B, "talk"), "times": list(boot_band(lambda u, v: u / v, a["talk_cut"], b["talk_cut"])), "rest_start_side": share(F, A), "rest_end_side": share(F, B), "rest_diff_end_minus_start": differ(F, B, A)}


def formula(F, fall=FALL, rise=RISE, line=LINE):
    e, s = under(fall, line), under(rise, line); t = (F["kind"] == 1).sum(); g = RECS * (TALKS - 1)
    return {"end_points": e, "start_points": s, "times": e / s, "start_side": float(100 * e * g / t), "end_side": float(100 * s * g / t)}


def left(F, C):
    """残したあとも欠けている、終わりと始めの割合（%）と、欠けた点の合計"""
    e, s = edges(F, C); return {"end_cut_pct": float(100 * (e > 0).mean()), "start_cut_pct": float(100 * (s > 0).mean()), "end_points": int(e.sum()), "start_points": int(s.sum())}


def main():
    out = checked(); F = make_field(); x = level(F); N, H = cut(F, x), cut(F, x, after_talk=10, before_talk=10); A, B = sides(F, x)
    out["main"] = {**compare(F, x), "formula": formula(F)}
    out["by_side"] = {nm: {**both(F, C), **left(F, C)} for nm, C in (("残さない", N), ("始めの側だけ0.2秒", A), ("終わりの側だけ0.2秒", B), ("前後に0.1秒ずつ", H))}
    out["both_minus_end_side"] = {"rest": differ(F, H, B), "talk": differ(F, H, B, "talk")}
    out["calm"] = {nm: compare(F, level(F, **kw)) for nm, kw in (("波も雑音もない", dict(wave_sd=0, noise=-200, noise_sd=0)), ("波だけある", dict(noise=-200, noise_sd=0)), ("雑音だけある", dict(wave_sd=0)))}
    y = level(F, wave_sd=0, noise=-200, noise_sd=0); long = F["size"][:, 1::2] >= 20; A0, B0 = sides(F, y); u, v = edges(F, A0)[0][long].sum(), edges(F, B0)[1][long].sum()
    out["calm_long_rest"] = {"end_points": int(u), "start_points": int(v), "times": float(u / v)}      # 波も雑音もなく、無音が0.2秒以上の所だけ
    out["by_keep"] = {f"{p / 100:g}": compare(F, x, p) for p in (5, 10, 15, 20)}
    out["by_shape"] = {nm: {**compare(F, level(F, fall=f, rise=r)), "formula": formula(F, f, r)} for nm, f, r in (("終わり0.15秒・始め0.05秒", 15, 5), ("終わり0.05秒・始め0.15秒", 5, 15), ("どちらも0.05秒", 5, 5), ("どちらも0.1秒", 10, 10), ("どちらも0.15秒", 15, 15), ("終わり0.3秒・始め0.05秒", 30, 5))}
    out["by_line"] = {f"−{-ln}": {**compare(F, x, line=ln), "formula": formula(F, line=ln)} for ln in (-50, -45, -40, -35)}
    O = {nm: compare(F, level(F, **kw)) for nm, kw in (("雑音−50", dict(noise=-50)), ("雑音−60", dict(noise=-60)), ("波の標準偏差8", dict(wave_sd=8)))}
    for nm, kw in (("無音が短い（0.3秒）", dict(rest_mid=.3)), ("無音が長い（1秒）", dict(rest_mid=1.)), ("話が短い（1秒）", dict(talk_mid=1.))):
        G = make_field(**kw); O[nm] = compare(G, level(G))
    out["by_other"] = O; out["remake"] = []
    for s in REMAKES:
        G = make_field(s); y = level(G); z = level(G, fall=5, rise=15); out["remake"].append({"seed": s, **{k: v[0] for k, v in compare(G, y).items()}, "swapped_times": compare(G, z)["times"][0]})
    out["remake_span"] = {k: span(out["remake"], k) for k in out["remake"][0] if k != "seed"}
    dump(out, "a3362_main.json")
    write(RES / "sweeps.csv", [{"changed": c, "value": nm, "start_side_talk_pct": r["start_side"][0], "end_side_talk_pct": r["end_side"][0], "times": r["times"][0], "times_low": r["times"][1], "times_high": r["times"][2], "rest_start_side_pct": r["rest_start_side"][0], "rest_end_side_pct": r["rest_end_side"][0]}
                               for c, k in (("残す長さ（秒）", "by_keep"), ("始めと終わりの形", "by_shape"), ("線", "by_line"), ("波と雑音をなくす", "calm"), ("そのほか", "by_other")) for nm, r in out[k].items()])
    write(DATA / "by_side.csv", [{"kept": nm, "talk_cut_pct": r["talk"][0], "rest_cut_pct": r["rest"][0], "end_points_cut": r["end_points"], "start_points_cut": r["start_points"], "times": r["times"]} for nm, r in out["by_side"].items()])

    # 図1：残す側ごと
    ks = list(out["by_side"]); X = np.arange(4); fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.5)); lab = ["残さない", "始めの側だけ\n0.2秒", "終わりの側だけ\n0.2秒", "前後に\n0.1秒ずつ"]
    for ax, k, col, top, t in ((axs[0], "talk", ORANGE, 3.7, "話を切る割合（%）"), (axs[1], "rest", BLUE, 122, "切れた無音（時間の割合、%）")):
        V = [out["by_side"][n][k] for n in ks]; ax.bar(X[:1], V[0][:1], color=col, width=.62, label="残さない"); ax.bar(X[1:], [v[0] for v in V[1:]], color="white", edgecolor=col, hatch="///", width=.62, label="合計0.2秒を残す"); band_lines(ax, X, V)
        for i, v in enumerate(V): ax.text(i, v[2] + top * (.075 if k == "talk" and i == 1 else .015), f"{round_half_up(v[0], 4 if v[0] < .01 else 2):g}", ha="center", fontsize=9.5)
        ax.set_xticks(X, lab); ax.set(ylabel=t, ylim=(0, top))
    f = out["main"]["formula"]; axs[0].plot([1, 2], [f["start_side"], f["end_side"]], "D", color=GRAY, ms=7, mec=INK, mew=.5, ls="none", label="式（波も雑音もないとき）", zorder=6)
    for ax in axs: ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("合計は同じ0.2秒でも、どちら側に残すかで切られる話は変わる", fontsize=13); save(fig, "a3362_by_side.png", SRC + "。録音200本、線−45、最短0.2秒。終わり0.15秒・始め0.05秒。細い線は95%の幅。数字は数えた値")

    # 図2：始めと終わりの形
    Z = out["by_shape"]; ks = list(Z); X = np.arange(len(ks)); fig, axs = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1]}); ax = axs[0]
    ax.bar(X - .2, [Z[k]["start_side"][0] for k in ks], width=.38, color="white", edgecolor=ORANGE, hatch="///", label="始めの側だけに残す"); ax.bar(X + .2, [Z[k]["end_side"][0] for k in ks], width=.38, color="white", edgecolor=ORANGE, hatch="...", label="終わりの側だけに残す")
    band_lines(ax, X - .2, [Z[k]["start_side"] for k in ks]); band_lines(ax, X + .2, [Z[k]["end_side"] for k in ks])
    for i, k in enumerate(ks): ax.text(i - .2, Z[k]["start_side"][2] + .05, f"{Z[k]['start_side'][0]:.2f}", ha="center", fontsize=8.5); ax.text(i + .2, Z[k]["end_side"][2] + .05, f"{Z[k]['end_side'][0]:.2f}", ha="center", fontsize=8.5)
    ax.set(ylabel="話を切る割合（%）", ylim=(0, 5)); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axs[1]; ax.bar(X, [Z[k]["times"][0] for k in ks], width=.55, color="white", edgecolor=INK, label="数えた値"); band_lines(ax, X, [Z[k]["times"] for k in ks]); ax.plot(X, [Z[k]["formula"]["times"] for k in ks], "D", color=GRAY, mec=INK, mew=.5, ms=7, label="式", zorder=6); ax.axhline(1, color=INK, ls=":", lw=1)
    for i, k in enumerate(ks): ax.text(i, max(Z[k]["times"][2], Z[k]["formula"]["times"]) + .22, f"{Z[k]['times'][0]:.2f}", ha="center", fontsize=8.5)
    ax.set(ylabel="始めの側だけ ÷ 終わりの側だけ（倍）", ylim=(0, 7.2)); ax.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axs: ax.set_xticks(X, [k.replace("・", "\n").replace("どちらも", "どちらも\n") for k in ks], fontsize=8.5)
    fig.suptitle("始めと終わりの長さを入れかえると、多く切る側も入れかわる", fontsize=13); save(fig, "a3362_by_shape.png", SRC + "。録音200本、線−45、最短0.2秒、残す長さ0.2秒。点線は1倍。数字は数えた値")

    # 図3：見本
    r = 0; lo, hi = int(F["stop"][r, 0]) - 45, int(F["begin"][r, 2]) + 45; fig, ax = plt.subplots(figsize=(9.4, 4.8)); t = np.arange(lo, hi)
    talk_ground(ax, F, r, lo, hi); ax.plot(t / 100, x[r, lo:hi], color=INK, lw=.9); ax.axhline(LINE, color=INK, ls=":")
    for C, y, s in ((N, -74, "残さない"), (A, -80, "始めの側だけ"), (B, -86, "終わりの側だけ"), (H, -92, "0.1秒ずつ")): cut_ribbon(ax, F, C, r, lo, hi, y, 4); ax.text(lo / 100 + .01, y + 2, s, va="center", fontsize=9)
    ax.set(xlim=(lo / 100, (hi - 1) / 100), ylim=(-95, 2), xlabel="録音の頭からの時間（秒）", ylabel="音量（デシベル）"); ax.legend(handles=SAMPLE, frameon=False, fontsize=9, ncol=5, loc="upper center")
    ax.set_title("片側だけに残すと、反対側の話の欠けはそのまま残る"); save(fig, "a3362_sample.png", SRC + "。1本目の、はじめの無音のまわり")


if __name__ == "__main__":
    main()
