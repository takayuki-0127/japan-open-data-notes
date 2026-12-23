"""3358 線を−50から−45、−40、−35へ上げると、切れる無音の割合と話を切る割合は、それぞれ何%から何%に動き、どこで無音の側が頭打ちになるのか？（無音の切り取り）

共通の場（場の種3357）の同じ録音で、線だけを動かして比べる。場面の乱数は使わない。
"""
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


def places(F):
    """確かめの置き方。名前・場・音量の置き方"""
    yield "主な場", F, {}
    for nm, kw in (("雑音が隣とつながる（0.9）", dict(noise_tie=.9)), ("無音が短い（真ん中の値0.3秒）", dict(rest_mid=.3)), ("無音が長い（真ん中の値1秒）", dict(rest_mid=1.)),
                   ("無音の長さがほぼ同じ（0.62秒）", dict(rest_mid=.62, rest_sig=.1)), ("話が短い（真ん中の値1秒）", dict(talk_mid=1.)),
                   ("話の波のつながり0.8", dict(wave_tie=.8)), ("話の波のつながり0.98", dict(wave_tie=.98))):
        yield nm, make_field(**kw), {}
    for nm, kw in (("終わり0.05秒・始め0.15秒", dict(fall=5, rise=15)), ("終わり0.3秒", dict(fall=30)), ("終わり0.05秒", dict(fall=5)), ("話の波の散らばり8", dict(wave_sd=8)),
                   ("雑音のばらつき1", dict(noise_sd=1)), ("雑音のばらつき5", dict(noise_sd=5)), ("雑音の平均−50", dict(noise=-50)), ("雑音の平均−60", dict(noise=-60))):
        yield nm, F, kw


LINES = (-50, -45, -40, -35)
FINE = (-54, -53, -52, -51, -50, -49, -48, -47, -46, -45, -44, -43, -42, -41, -40, -38, -35)


def shares(F, C):
    T = tally(F, C)
    return {"rest_pct": pc(ratio_band(T["rest_cut"], T["rest"])), "talk_pct": pc(ratio_band(T["talk_cut"], T["talk"])), "times": int(T["times"].sum())}


def step(F, C, D):
    """D から C へ動かしたときの差（ポイント）と、録音1本あたりの秒"""
    a, b = tally(F, C), tally(F, D); o = {}
    for k in ("rest", "talk"):
        o[k + "_points"] = pc(gap_band(a[k + "_cut"], a[k], b[k + "_cut"], b[k])); o[k + "_sec_per_rec"] = list(mean_band((a[k + "_cut"] - b[k + "_cut"]) / 100))
    return o


def pieces(F, C):
    """無音の区間ごとの、切れた所の数。1つも切れない・1つ・2つ・3つ以上の区間の数と、話の中だけで切れた数"""
    n0, n1 = F["no"][C["rec"], C["a"]], F["no"][C["rec"], C["b"] - 1]; inner = (n0 == n1) & (n0 % 2 == 0); s = np.where(n0 % 2 == 1, n0, n0 + 1)[~inner] // 2
    k = np.bincount(C["rec"][~inner] * (TALKS - 1) + s, minlength=RECS * (TALKS - 1))
    return {"none": int((k == 0).sum()), "one": int((k == 1).sum()), "two": int((k == 2).sum()), "three_or_more": int((k >= 3).sum()), "inside_talk_only": int(inner.sum())}


def main():
    out = checked(); F = make_field(); x = level(F); K = {ln: cut(F, x, ln) for ln in FINE}; H = {ln: cut(F, x, ln, 50) for ln in LINES}
    out["main"] = {str(ln): {**shares(F, K[ln]), "pieces": pieces(F, K[ln])} for ln in LINES}
    out["fine"] = {str(ln): shares(F, K[ln]) for ln in FINE}
    out["steps"] = {f"{a}_{b}": step(F, K[b], K[a]) for a, b in ((-50, -45), (-45, -40), (-40, -35), (-45, -35))}
    out["shortest_half_sec"] = {str(ln): shares(F, H[ln]) for ln in LINES}; out["shortest_half_sec_steps"] = {f"{a}_{b}": step(F, H[b], H[a]) for a, b in ((-50, -45), (-45, -40), (-40, -35))}
    mid = (F["from_begin"] >= RISE) & (F["to_stop"] >= FALL) & (F["kind"] == 1)
    out["talk_middle_part_pct"] = {str(ln): float(100 * (K[ln]["mask"] & mid).sum() / (K[ln]["mask"] & (F["kind"] == 1)).sum()) for ln in LINES}
    out["by_place"] = {}
    for nm, G, kw in places(F):
        y = level(G, **kw); C = {ln: cut(G, y, ln) for ln in LINES}; out["by_place"][nm] = {**{str(ln): shares(G, C[ln]) for ln in LINES}, "step_45_40": step(G, C[-40], C[-45])}
    out["remake"] = []
    for s in REMAKES:
        G = make_field(s); y = level(G); r = {"seed": s}
        for ln in LINES: q = shares(G, cut(G, y, ln)); r.update({f"rest{-ln}": q["rest_pct"][0], f"talk{-ln}": q["talk_pct"][0], f"times{-ln}": q["times"]})
        r["step_45_40_rest"], r["step_45_40_talk"] = r["rest40"] - r["rest45"], r["talk40"] - r["talk45"]
        out["remake"].append(r)
    out["remake_range"] = {k: span(out["remake"], k) for k in out["remake"][0] if k != "seed"}
    dump(out, "a3358_main.json")
    flat = lambda nm, sh, ln, q: {"place": nm, "shortest_sec": sh, "line": ln, "rest_pct": q["rest_pct"][0], "rest_low": q["rest_pct"][1], "rest_high": q["rest_pct"][2], "talk_pct": q["talk_pct"][0], "talk_low": q["talk_pct"][1], "talk_high": q["talk_pct"][2], "times": q["times"]}
    write(RES / "by_line.csv", [flat("主な場", .2, ln, out["fine"][str(ln)]) for ln in FINE] + [flat("主な場", .5, ln, out["shortest_half_sec"][str(ln)]) for ln in LINES] + [flat(nm, .2, ln, z[str(ln)]) for nm, z in out["by_place"].items() if nm != "主な場" for ln in LINES])
    T = {ln: tally(F, K[ln]) for ln in LINES}
    write(DATA / "by_recording.csv", [{"recording": i + 1, "rest_points": int(T[-45]["rest"][i]), "talk_points": int(T[-45]["talk"][i]), **{f"{k}_line{-ln}": int(T[ln][k][i]) for ln in LINES for k in ("rest_cut", "talk_cut", "times")}} for i in range(RECS)])

    # 図1：線を1ずつ動かす
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.5))
    for a, key, c, top, t in ((ax[0], "rest_pct", BLUE, 112, "切れる無音の割合（%）"), (ax[1], "talk_pct", ORANGE, 6, "話を切る割合（%）")):
        a.plot(FINE, [out["fine"][str(l)][key][0] for l in FINE], color=c, lw=1.8, marker=".", label="0.2秒以上続いたら切る")
        b = np.array([out["main"][str(l)][key] for l in LINES]); a.vlines(LINES, b[:, 1], b[:, 2], color=INK, lw=1.2); a.plot(LINES, b[:, 0], "o", color=c, ms=8)
        for l, v in zip(LINES, b[:, 0]): a.annotate(num(v, 2), (l, v), xytext=(4, 6) if key == "rest_pct" and l > -50 else (8, -13), textcoords="offset points", fontsize=9)
        a.set(xlabel="音量の線（デシベル）", ylim=(0, top), xlim=(-54.8, -33.4), xticks=LINES, title=t); a.legend(frameon=False, fontsize=8.5, loc="lower right" if key == "rest_pct" else "upper left")
    fig.suptitle("無音は−45のあたりで頭打ち、話を切る割合はその先も増える（主な場）", y=1.02); fig.tight_layout(); save(fig, "a3358_by_line.png", SRC + "。無音の音量は平均−55・ばらつき3。大きい印は4つの線")

    # 図2：頭打ちの場所が動く置き方
    S = [("主な場（ばらつき3・雑音−55）", out["by_place"]["主な場"]), ("雑音のばらつき1", out["by_place"]["雑音のばらつき1"]), ("雑音のばらつき5", out["by_place"]["雑音のばらつき5"]), ("雑音の平均−50", out["by_place"]["雑音の平均−50"]), ("切る最短を0.5秒に", out["shortest_half_sec"])]
    fig, ax = plt.subplots(1, 5, figsize=(13, 3.9), sharey=True); j = np.arange(4)
    for a, (nm, z) in zip(ax, S):
        b = [z[str(l)]["rest_pct"] for l in LINES]; bars(a, j, b, width=.7, color=BLUE, label="切れる無音"); a.set_xticks(j, [f"−{-l}" for l in LINES]); a.set_title(nm, fontsize=10.5); a.set(ylim=(0, 124), xlabel="音量の線")
        for i in j: label(a, i, b[i][2] + 1.5, num(b[i][0], 2), fontsize=8)
    ax[0].set_ylabel("切れる無音の割合（%）"); ax[0].legend(frameon=False, fontsize=9, loc="upper left"); fig.suptitle("頭打ちになる線は、雑音のばらつきと高さ、切る最短の長さで動く", y=1.03); fig.tight_layout(); save(fig, "a3358_where_it_stops.png", SRC + "。断りのない所は、切る最短0.2秒・雑音の平均−55・ばらつき3")

    # 図3：切る回数
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); v = [out["fine"][str(l)]["times"] for l in FINE]; ax.plot(FINE, v, color=GREEN, marker="o", ms=5, label="切る回数")
    ax.axhline(5000, color=INK, lw=1, ls=":", label="無音の区間の数（5,000）")
    for l in (-50, -49, -45, -40, -35): t = out["fine"][str(l)]["times"]; ax.annotate(f"{t:,}回", (l, t), xytext={-50: (-46, 3), -49: (4, 7)}.get(l, (-12, 9)), textcoords="offset points", fontsize=9)
    ax.set(xlabel="音量の線（デシベル）", ylabel="切る回数（200本の合計）", ylim=(0, 7600), xticks=LINES); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("回数は−50で多く、−45で減る：1つの無音が分かれて切れるため"); save(fig, "a3358_times.png", SRC + "。切る最短0.2秒")


if __name__ == "__main__":
    main()
