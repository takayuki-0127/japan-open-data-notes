"""3437 後半が前半のくり返しになっている手本から直前の3音を見て作ると、作った旋律の後半が前半と同じ音になる割合は何%で、手本の100%からどれだけ落ちるのか？（自動の旋律）

共通の場（場の種3429）を使う。場面の乱数は使わない。手本の17〜32音目を、1〜16音目と同じ音に替える。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の手本の曲（乱数の種 3429）"
REMAKES = (342901, 342902, 342903, 342904, 342905)
NAMES = {"weak": WEAK, "main": MAIN, "strong": STRONG}
JA = {"weak": "弱い偏り", "main": "主の偏り", "strong": "強い偏り"}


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


def t(v, nd=1): return f"{round_half_up(v, nd):,.{nd}f}"
def pct(b): return [100 * v for v in b]
def share(v): return pct(mean_band(np.asarray(v, float).reshape(len(v), -1).mean(1)))
def stopped(mel): return lengths(mel) < LEN
def same(hand, mel): return pct(share_of_same(hand, mel))


HALF = LEN // 2


def twice(h):
    """手本の曲を「頭の16音＋同じ16音」に替える"""
    return np.concatenate([h[..., :HALF], h[..., :HALF]], -1)


def match(m):
    """後半の音が前半の同じ所と同じ割合。偶然の目安は、同じ組の1つ前の旋律の前半と比べた割合"""
    a, b = m[..., :HALF], m[..., HALF:]; ok = b >= 0; hit = (a == b) & ok
    p = np.roll(a, 1, 1); ok2 = ok & (p >= 0); hit2 = (p == b) & ok2; s = lambda x: x.sum((1, 2))
    r = {"same": pct(ratio_band(s(hit), s(ok))), "chance": pct(ratio_band(s(hit2), s(ok2))), "gap": pct(gap_band(s(hit), s(ok), s(hit2), s(ok2))),
         "all16": share(hit.all(-1)), "stop": share(stopped(m))}
    return r, [[float(100 * x[..., j].sum() / n[..., j].sum()) for j in range(HALF)] for x, n in ((hit, ok), (hit2, ok2))]


def main():
    out = checked(); hand, other, u = make_field(); h, o = hand[:, :SONGS], other[:, :SONGS]; d = twice(h); by, place = {}, {}
    for nm, bi in NAMES.items():
        if nm == "main": g, v = d, u
        else: q, _, v = make_field(bias=bi); q = q[:, :SONGS]; g = twice(q)
        by[nm] = {}
        for k in (2, 3, 4, 5, 6):
            m = grow(g, v, k); by[nm][str(k)], pl = match(m)
            if nm == "main": place[k] = pl; keep = m if k == 3 else keep if k > 3 else None
            if nm == "main" and k == 4: four = m
        by[nm]["no_repeat_3"] = match(grow(h if nm == "main" else q, v, 3))[0]
    out["main"] = by["main"]["3"]; out["fall_from_100"] = 100 - out["main"]["same"][0]; out["by_bias"] = by
    out["hand_itself"] = match(d)[0]; out["new_songs"] = match(o)[0]
    out["by_songs"] = {str(n): match(grow(twice(hand[:, :n]), u, 3))[0] for n in (5, 100)}
    out["same8"] = {"hand": same(d, keep), "unseen": same(twice(o), keep)}
    out["remake"] = {}
    for sd in REMAKES:
        H, _, U = make_field(sd); H = H[:, :SONGS]
        out["remake"][str(sd)] = {"3": match(grow(twice(H), U, 3))[0], "4": match(grow(twice(H), U, 4))[0], "no_repeat_3": match(grow(H, U, 3))[0]}
    # 旋律の例：1組目から順に見て、3音は同じ所が2か所か3か所の最初の1本、4音は16か所とも同じ最初の1本
    n3 = (keep[..., :HALF] == keep[..., HALF:]).sum(-1); n4 = (four[..., :HALF] == four[..., HALF:]).sum(-1)
    ex = []
    for k, m, w, n in ((3, keep, (n3 == 2) | (n3 == 3), n3), (4, four, n4 == HALF, n4)):
        i, j = np.argwhere(w)[0]; ex.append({"look": k, "set": int(i) + 1, "melody": int(j) + 1, "same_places": int(n[i, j]), "notes": m[i, j].tolist()})
    out["examples"] = ex; dump(out, "a3437_main.json")
    write(RES / "by_look.csv", [{"bias": nm, "look": k, "same_pct": r["same"][0], "low": r["same"][1], "high": r["same"][2], "chance_pct": r["chance"][0], "gap_pt": r["gap"][0], "gap_low": r["gap"][1], "gap_high": r["gap"][2], "all16_pct": r["all16"][0]} for nm in NAMES for k, r in by[nm].items()])
    write(DATA / "by_place.csv", [{"note_at": HALF + 1 + j, **{f"look{k}_{z}": place[k][i][j] for k in (3, 4) for i, z in enumerate(("same", "chance"))}} for j in range(HALF)])
    write(DATA / "examples.csv", [{"look": e["look"], "note_at": j + 1, "note": x} for e in ex for j, x in enumerate(e["notes"])])

    # 図1：手本の100%と、作った旋律
    M = by["main"]; bars = [("手本\n（後半は前半の\nくり返し）", out["hand_itself"]["same"], dict(color=LIGHT, edgecolor=INK, lw=.8)), ("直前の3音で\n作った旋律", M["3"]["same"], dict(color=ORANGE)),
        ("偶然の目安\n（ほかの旋律の\n前半と比べる）", M["3"]["chance"], dict(color=GRAY)), ("くり返しのない手本\nから直前の3音で\n作った旋律", M["no_repeat_3"]["same"], dict(facecolor="white", edgecolor=ORANGE, lw=1.8))]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (_, v, st) in enumerate(bars):
        ax.bar(i, v[0], width=.58, **st); ax.text(i, v[0] + 2.2, t(v[0], 1) + "%", ha="center", fontsize=12)
        if i: ax.vlines(i, v[1], v[2], color=INK, lw=1.4)
    ax.set_xticks(range(4), [b[0] for b in bars]); ax.set(ylim=(0, 112), ylabel="後半の音が、16音前の音と同じ割合（%）"); ax.set_title("直前の3音では約15%。くり返しのない手本から作っても、ほぼ同じ割合になる")
    save(fig, "a3437_hand_and_made.png", SRC + "。手本20曲、主の偏り。旋律20,000本ずつ。95%の幅は線の太さほど")

    # 図2：見る音の数と偏り
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.6), sharey=True); col = {"3": ORANGE, "2": BLUE, "4": GREEN}
    for ax, nm in zip(axs, NAMES):
        for i, k in enumerate("23456"):
            r = by[nm][k]; ax.bar(i - .19, r["same"][0], width=.36, color=col.get(k, "white"), edgecolor=INK if k in "56" else col[k]); ax.bar(i + .19, r["chance"][0], width=.36, color=GRAY, label="偶然の目安（ほかの旋律の前半と比べる）" if i == 0 else None)
            ax.text(i - .19, r["same"][0] + 1.5, t(r["same"][0], 0), ha="center", fontsize=10)
        ax.set_xticks(range(5), [f"{k}音" for k in "23456"]); ax.set_title(JA[nm]); ax.set_xlabel("直前に見る音の数")
    axs[0].set(ylim=(0, 108), ylabel="後半の音が、16音前の音と同じ割合（%）")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="直前の2音"), Patch(color=ORANGE, label="3音"), Patch(color=GREEN, label="4音"), Patch(facecolor="white", edgecolor=INK, label="5音・6音"), Patch(color=GRAY, label="偶然の目安（ほかの旋律の前半と比べる）")], frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(.5, .94), fontsize=9.5)
    fig.suptitle("見る音を増やすとくり返しが戻る。戻り方は偏りで大きく違う", y=1.0); fig.tight_layout(rect=(0, 0, 1, .91)); save(fig, "a3437_by_look.png", SRC + "。くり返しのある手本20曲。旋律は20,000本ずつ")

    # 図3：旋律の例
    fig, axs = plt.subplots(2, 1, figsize=(9.5, 6), sharex=True); x = np.arange(1, HALF + 1)
    for ax, e, c in zip(axs, ex, (ORANGE, GREEN)):
        n = np.array(e["notes"]); a, b = n[:HALF], n[HALF:]; g = a == b; ax.plot(x, a, color=INK, lw=1, ls=":", label="前半（1〜16音目）"); ax.plot(x, b, color=INK, lw=1.3, label="後半（17〜32音目）")
        ax.scatter(x, b, s=58, facecolor="white", edgecolor=INK, zorder=3); ax.scatter(x[g], b[g], s=74, color=c, edgecolor=INK, zorder=4, label="後半が前半と同じ音")
        ax.set(ylim=(-.8, 14.2), yticks=(0, 4, 8, 11), ylabel="音の番号"); ax.set_title(f"直前の{e['look']}音で作った1本：16か所のうち{e['same_places']}か所が同じ", fontsize=11.5); ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
    axs[1].set_xticks(x); axs[1].set_xlabel("前半・後半の何音目か"); fig.tight_layout(); save(fig, "a3437_examples.png", SRC + "。3音は同じ所が2〜3か所の旋律、4音は16か所とも同じ旋律から、番号のいちばん小さい1本")


if __name__ == "__main__":
    main()
