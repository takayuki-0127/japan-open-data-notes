"""3357 無音の音量が平均−55・ばらつき3で10ミリ秒ごとに振れるとき、線−50を越える点は何%で、0.2秒続けて1点も越えない割合は何%なのか？（無音の切り取り）

共通の場（場の種3357）の無音の区間だけを使い、式の値と、続いた点の窓を1点ずつずらして数えた値を並べる。場面の乱数は使わない。
"""
from math import erfc, log, sqrt
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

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
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def pc(b): return [100 * float(v) for v in b]


def span(rows, key): v = [r[key] for r in rows]; return [min(v), max(v)]


def num(v, nd=1): return f"{round_half_up(v, nd):,.{nd}f}"


def bars(ax, x, bands, **k):
    """値の棒と、幅の細い線"""
    v = np.array(bands); b = ax.bar(x, v[:, 0], **k); ax.vlines(x, v[:, 1], v[:, 2], color=INK, lw=1.2); return b


def label(ax, x, y, t, **k): ax.text(x, y, t, ha="center", va="bottom", fontsize=k.pop("fontsize", 9), **k)


OVER = -50.0


def beyond(gap, sd): return .5 * erfc(gap / sd / sqrt(2))      # 左右対称の山の形で、平均を gap より大きく上回る割合


def windows(F, x, line=OVER, n=20):
    """無音の区間の中の、続いた n 点の窓のうち1点も線を越えない数・窓の数、線を越える点の数・無音の点の数（録音ごと）"""
    rest = F["kind"] == 2; over = rest & (x > line); add = lambda m: np.cumsum(np.pad(m.astype(np.int32), ((0, 0), (1, 0))), 1)
    c, d = add(~rest), add(over); w = (c[:, n:] - c[:, :-n]) == 0; o = w & ((d[:, n:] - d[:, :-n]) == 0)
    return o.sum(1), w.sum(1), over.sum(1), rest.sum(1)


def both(F, x, line=OVER, n=20):
    o, w, v, r = windows(F, x, line, n)
    return {"over_pct": pc(ratio_band(v, r)), "none_over_pct": pc(ratio_band(o, w))}


def formula(gap=5., sd=3., n=20): p = beyond(gap, sd); return {"over_pct": 100 * p, "none_over_pct": 100 * (1 - p) ** n}


def main():
    out = checked(); F = make_field(); x = level(F); p = beyond(5, 3); ns = (1, 2, 5, 10, 15, 20, 30, 40, 50)
    out["formula"] = formula(); out["main"] = both(F, x); o, w, v, r = windows(F, x)
    out["main_counts"] = {"rest_points": int(r.sum()), "over_points": int(v.sum()), "windows": int(w.sum()), "windows_none_over": int(o.sum())}
    out["by_length"] = {"0": {str(n): {"formula": formula(n=n)["none_over_pct"], "counted": both(F, x, n=n)["none_over_pct"]} for n in ns}}
    out["by_tie"] = {}
    for t in (-.8, -.5, 0, .5, .8, .9, .95):
        G = F if t == 0 else make_field(noise_tie=t); y = x if t == 0 else level(G); a, b, c, d = windows(G, y); q = both(G, y)
        q["gap_from_no_tie"] = pc(gap_band(a, b, o, w)); q["times_of_no_tie"] = list(boot_band(lambda i, j, k, m: (i / j) / (k / m), a, b, o, w))
        q["same_as_free_points"] = log(a.sum() / b.sum()) / log(1 - c.sum() / d.sum()); out["by_tie"][str(t)] = q
        if t in (.9, .95): out["by_length"][str(t)] = {str(n): {"counted": both(G, y, n=n)["none_over_pct"]} for n in ns}
    out["by_noise_sd"] = {str(s): {"formula": formula(sd=s), "counted": both(F, level(F, noise_sd=s))} for s in (1, 2, 3, 4, 5)}
    out["by_gap"] = {str(g): {"formula": formula(gap=g), "counted": both(F, x, -55. + g)} for g in (3, 4, 5, 6, 8, 10)}
    out["remake"] = []
    for s in REMAKES:
        G, H = make_field(s), make_field(s, noise_tie=.9); a, b = both(G, level(G)), both(H, level(H))
        out["remake"].append({"seed": s, "over": a["over_pct"][0], "none_over": a["none_over_pct"][0], "over_tie09": b["over_pct"][0], "none_over_tie09": b["none_over_pct"][0]})
    out["remake_range"] = {k: span(out["remake"], k) for k in ("over", "none_over", "over_tie09", "none_over_tie09")}
    dump(out, "a3357_main.json")
    rows = [{"changed": "隣の点とのつながり", "value": k, "over_pct": q["over_pct"][0], "none_over_pct": q["none_over_pct"][0], "low": q["none_over_pct"][1], "high": q["none_over_pct"][2], "formula_none_over_pct": out["formula"]["none_over_pct"] if k == "0" else ""} for k, q in out["by_tie"].items()]
    for nm, key in (("ばらつき", "by_noise_sd"), ("線までの幅", "by_gap")):
        rows += [{"changed": nm, "value": k, "over_pct": q["counted"]["over_pct"][0], "none_over_pct": q["counted"]["none_over_pct"][0], "low": q["counted"]["none_over_pct"][1], "high": q["counted"]["none_over_pct"][2], "formula_none_over_pct": q["formula"]["none_over_pct"]} for k, q in out[key].items()]
    write(RES / "sweeps.csv", rows)
    write(DATA / "by_recording.csv", [{"recording": i + 1, "rest_points": int(r[i]), "over_points": int(v[i]), "windows": int(w[i]), "windows_none_over": int(o[i])} for i in range(RECS)])

    # 図1：つながりを変える。左は越える点、右は続けて越えない割合
    ks = ["0", "0.5", "0.8", "0.9", "0.95"]; z = out["by_tie"]; i = np.arange(5); fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for a, key, top, t in ((ax[0], "over_pct", 10, "線−50を越える点の割合（%）"), (ax[1], "none_over_pct", 100, "0.2秒続けて1点も越えない割合（%）")):
        b = [z[k][key] for k in ks]; bars(a, i, b, width=.6, color=BLUE, label="数えた値"); f = out["formula"][key]
        a.axhline(f, color=GRAY, lw=1.8, ls="--", label=f"式（隣と関係なく決まるとき）{num(f)}%"); a.set_xticks(i, ks); a.set(ylim=(0, top), xlabel="隣の点とのつながり（0＝関係なし）", title=t); a.legend(frameon=False, fontsize=9, loc="upper left")
        for j in i: label(a, j, b[j][2] + top * .012, num(b[j][0]))
    fig.suptitle("越える点の割合はほぼ同じでも、続けて越えない割合はつながりで変わる", y=1.02); fig.tight_layout(); save(fig, "a3357_by_tie.png", SRC + "。無音の音量は平均−55・ばらつき3。縦の細い線は95%の幅")

    # 図2：続く長さを変える
    fig, ax = plt.subplots(figsize=(8.2, 4.8)); n = np.arange(1, 51); ax.plot(n / 100, 100 * (1 - p) ** n, color=GRAY, lw=5, alpha=.6, label="式（隣と関係なし）")
    for k, ls, mk, nm in (("0", "-", "o", "数えた値：隣と関係なし"), ("0.9", "--", "s", "数えた値：つながり0.9"), ("0.95", ":", "^", "数えた値：つながり0.95")):
        y = [out["by_length"][k][str(m)]["counted"][0] for m in ns]; ax.plot(np.array(ns) / 100, y, color=BLUE, ls=ls, marker=mk, ms=5, label=nm)
        j = ns.index(20); ax.annotate(num(y[j]) + "%", (.2, y[j]), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.axvline(.2, color=INK, lw=.8, ls=":"); ax.set(xlabel="続く長さ（秒）", ylabel="1点も線−50を越えない割合（%）", ylim=(0, 100), xlim=(0, .52)); ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 1.02))
    ax.set_title("長く続けるほど下がる。下がり方は隣の点とのつながりでちがう"); save(fig, "a3357_by_length.png", SRC + "。無音の音量は平均−55・ばらつき3")

    # 図3：ばらつきと線までの幅
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    for a, key, t, xl in ((ax[0], "by_noise_sd", "ばらつきを変える（線までの幅5）", "無音の音量のばらつき（デシベル）"), (ax[1], "by_gap", "線までの幅を変える（ばらつき3）", "無音の平均から線までの幅（デシベル）")):
        z = out[key]; j = np.arange(len(z)); a.bar(j - .2, [q["formula"]["none_over_pct"] for q in z.values()], width=.38, color=GRAY, label="式")
        b = [q["counted"]["none_over_pct"] for q in z.values()]; bars(a, j + .2, b, width=.38, color=BLUE, label="数えた値"); a.set_xticks(j, list(z)); a.set(ylim=(0, 118), xlabel=xl, title=t); a.legend(frameon=False, fontsize=9, loc="upper right" if key == "by_noise_sd" else "upper left")
        for m in j: label(a, m, b[m][2] + 1.5, num(b[m][0]))
    ax[0].set_ylabel("0.2秒続けて1点も越えない割合（%）"); fig.tight_layout(); save(fig, "a3357_by_spread_and_gap.png", SRC + "。隣の点とは関係なく決まる置き方。数字は数えた値")


if __name__ == "__main__":
    main()
