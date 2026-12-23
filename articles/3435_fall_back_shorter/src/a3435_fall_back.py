"""3435 次が見つからないときに直前の2音、1音へ短く戻る決まりにすると、止まる旋律はなくなり、手本と同じ8音の続きは増えるのか、減るのか、何ポイントなのか？（自動の旋律）

共通の場（場の種3429）を使う。場面の乱数は使わない。3音で見つからない1音だけ短い続きで選び、次の音からはまた3音を見る。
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
def stopped(mel): return lengths(mel) < LEN


def compare(h, o, u, k=3, back=(2, 1)):
    """もとの決まりと短く戻る決まりの、止まる割合と、手本と同じ8音の続き。割り方は2通り（実際の続きの数・どの旋律も25か所）"""
    a, b = grow(h, u, k), grow(h, u, k, back=back); (ha, ka), (hb, kb) = same_run(h, a), same_run(h, b); x, y = per_set(ha, ka), per_set(hb, kb)
    n = np.full(len(h), MADE * (LEN - RUN + 1)); (ua, ja), (ub, jb) = same_run(o, a), same_run(o, b); ox, oy = per_set(ua, ja), per_set(ub, jb); fa, fb = ua.any(-1).mean(1), ub.any(-1).mean(1); sa, sb = stopped(a), stopped(b); ea, eb = ha.any(-1).mean(1), hb.any(-1).mean(1)
    return {"stop": mean_band(100 * sa.mean(1)), "stop_back": mean_band(100 * sb.mean(1)), "stopped_melodies": int(sa.sum()), "stopped_melodies_back": int(sb.sum()),
            "same": pct(ratio_band(*x)), "same_back": pct(ratio_band(*y)), "gap": pct(gap_band(*y, *x)), "unseen": pct(ratio_band(*ox)), "unseen_back": pct(ratio_band(*oy)), "unseen_gap": pct(gap_band(*oy, *ox)),
            "added_only": pct(ratio_band(y[0] - x[0], y[1] - x[1])), "added_only_unseen": pct(ratio_band(oy[0] - ox[0], oy[1] - ox[1])), "added_places": int((y[1] - x[1]).sum()), "places": int(x[1].sum()),
            "by25": pct(ratio_band(x[0], n)), "by25_back": pct(ratio_band(y[0], n)), "by25_gap": pct(gap_band(y[0], n, x[0], n)), "by25_unseen": pct(ratio_band(ox[0], n)), "by25_unseen_back": pct(ratio_band(oy[0], n)),
            "any": mean_band(100 * ea), "any_back": mean_band(100 * eb), "any_gap": mean_band(100 * (eb - ea)), "any_unseen": mean_band(100 * fa), "any_unseen_back": mean_band(100 * fb)}, (a, b, ha, hb)


def spans(hit, length=LEN):
    """同じ8音の続きに入っている音か［音の数］"""
    r = np.zeros(length, bool)
    for j in np.flatnonzero(hit): r[j:j + RUN] = True
    return r


def main():
    out = checked(); hand, other, u = make_field(); h, o = hand[:, :SONGS], other[:, :SONGS]
    out["main"], (a, b, ha, hb) = compare(h, o, u)
    out["stops_with_2_only"] = mean_band(100 * stopped(grow(h, u, 3, back=(2,))).mean(1))
    s = stopped(a)[..., None]; _, ok = same_run(h, a); out["same_in_stopped"] = pct(ratio_band(*per_set(ha & s, ok & s))); out["same_in_full"] = pct(ratio_band(*per_set(ha & ~s, ok & ~s)))
    out["by_bias"] = {}
    for nm, bi in NAMES.items():
        if nm == "main": out["by_bias"][nm] = out["main"]; continue
        H, O, U = make_field(bias=bi); out["by_bias"][nm] = compare(H[:, :SONGS], O[:, :SONGS], U)[0]
    out["other_ways"] = {nm: compare(hand[:, :n], other[:, :n], u, k, bk)[0] for nm, n, k, bk in (("songs_5", 5, 3, (2, 1)), ("songs_100", 100, 3, (2, 1)), ("look_4", 20, 4, (3, 2, 1)))}
    out["remake"] = {}
    for sd in REMAKES:
        H, O, U = make_field(sd); r = compare(H[:, :SONGS], O[:, :SONGS], U)[0]; out["remake"][str(sd)] = {z: r[z] for z in ("stop", "stop_back", "same", "same_back", "gap", "added_only", "by25_gap", "any_gap")}
    # 旋律の例：止まった旋律のうち、戻る決まりで先に足した続きに、手本と同じ8音の続きがあるものとないものを、番号の小さい順に1本ずつ
    L = lengths(a); ex = []
    for want in (True, False):
        for q in np.argwhere((L >= 14) & (L <= 20) & (lengths(b) == LEN) & ha.any(-1)):
            i, j = q; add = hb[i, j, max(L[i, j] - RUN + 1, 0):].any()
            if add == want: ex.append((int(i), int(j))); break
    out["examples"] = [{"set": i + 1, "melody": j + 1, "stopped_at": int(L[i, j]), "notes": b[i, j].tolist(), "same_before": spans(ha[i, j]).astype(int).tolist(), "same_after": spans(hb[i, j]).astype(int).tolist()} for i, j in ex]
    dump(out, "a3435_main.json")
    keys = ("stop", "stop_back", "same", "same_back", "gap", "unseen", "unseen_back", "by25", "by25_back", "by25_gap", "any", "any_back", "any_gap", "any_unseen", "any_unseen_back")
    write(RES / "by_way.csv", [{"way": nm, "value": z, "pct": r[z][0], "low": r[z][1], "high": r[z][2]} for nm, r in (*out["by_bias"].items(), *out["other_ways"].items()) for z in keys])
    write(DATA / "examples.csv", [{"example": i + 1, "note_at": j + 1, "note": n, "stopped_at": e["stopped_at"], "same_before": e["same_before"][j], "same_after": e["same_after"][j]} for i, e in enumerate(out["examples"]) for j, n in enumerate(e["notes"])])

    m = out["main"]
    # 図1：割り方で向きが変わる
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.9), sharey=True)
    for p, x, tl, g in ((ax[0], ("same", "same_back", "unseen", "unseen_back"), "実際にある続きの数で割る（主な数え方）", "gap"), (ax[1], ("by25", "by25_back", "by25_unseen", "by25_unseen_back"), "どの旋律も25か所で割る", "by25_gap")):
        for i, (z, c, w) in enumerate(((x[0], ORANGE, "直前の3音だけ"), (x[1], PURPLE, "短く戻る"))):
            q, r = m[z], m[x[2 + i]]; p.bar(i - .17, q[0], width=.32, color=c, label=w); p.vlines(i - .17, q[1], q[2], color=INK, lw=1.4); p.text(i - .17, q[2] + .25, t(q[0], 2) + "%", ha="center", fontsize=11)
            p.bar(i + .17, r[0], width=.32, color=GRAY, label="見ていない手本との割合（偶然の目安）" if i else None); p.text(i + .17, r[2] + .25, t(r[0], 2) + "%", ha="center", fontsize=10)
        v = m[g][0]; p.set_xticks((0, 1), ("直前の3音だけ", "短く戻る")); p.set_title(tl + f"\n差は{'＋' if v > 0 else '−'}{t(abs(v), 2)}ポイント", fontsize=11.5); p.set_ylim(0, 18)
    ax[0].set_ylabel("手本と同じ8音の続き（%）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left", ncol=1); fig.suptitle("同じ旋律でも、割り方で「減る」が「増える」に変わる", fontsize=13); fig.tight_layout()
    save(fig, "a3435_two_ways_to_divide.png", SRC + "。手本20曲、旋律20,000本。棒の先の細い線は95%の幅")

    # 図2：止まる割合
    rows = [(JA[z], out["by_bias"][z]) for z in NAMES] + [("主の偏り\n手本5曲", out["other_ways"]["songs_5"]), ("主の偏り\n手本100曲", out["other_ways"]["songs_100"])]; fig, ax = plt.subplots(figsize=(9.5, 4.9))
    for i, (nm, r) in enumerate(rows):
        for d, z, c, w in ((-.19, "stop", ORANGE, "直前の3音だけ"), (.19, "stop_back", PURPLE, "短く戻る")):
            q = r[z]; ax.bar(i + d, q[0], width=.34, color=c, label=w if i == 0 else None); ax.vlines(i + d, max(q[1], 0), q[2], color=INK, lw=1.4); n = r["stopped_melodies_back"]
            ax.text(i + d, q[2] + .7, t(q[0]) + "%" if z == "stop" else f"{t(q[0], 2)}%\n（{n:,}本）", ha="center", fontsize=10)
    ax.set_xticks(range(len(rows)), [r[0] + ("\n手本20曲" if "手本" not in r[0] else "") for r in rows]); ax.set(ylim=(0, 41), ylabel="32音に届かず止まる旋律（%）"); ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title("短く戻るとほとんど止まらない。ただし0本にならない場もある"); save(fig, "a3435_stops.png", SRC + "。旋律は20,000本ずつ。棒の先の細い線は95%の幅")

    # 図3：旋律の例
    fig, ax = plt.subplots(len(ex), 1, figsize=(10.5, 5.6), sharex=True)
    for p, e in zip(ax, out["examples"]):
        y = np.array(e["notes"]); x = np.arange(1, LEN + 1); k = e["stopped_at"]; bf, af = np.array(e["same_before"], bool), np.array(e["same_after"], bool); p.plot(x, y, color=INK, lw=.7, zorder=1)
        p.scatter(x, y, s=62, facecolor="white", edgecolor=INK, zorder=2, label="手本と同じ8音の続きに入らない音"); g = af & (x <= k); p.scatter(x[g], y[g], s=62, color=ORANGE, edgecolor=INK, zorder=3, label="入る音（直前の3音で作った所）"); g = af & (x > k)
        p.scatter(x[g], y[g], s=62, color=PURPLE, edgecolor=INK, zorder=3, label="入る音（短く戻ってから先）"); p.axvline(k + .5, color=INK, lw=1, ls=":"); p.text(k + .7, 13.2, f"直前の3音だけなら{k}音で止まる", fontsize=9.5, va="center")
        p.set(ylim=(-.8, 14), yticks=(0, 4, 8, 11), ylabel="音の番号")
    ax[-1].set_xlabel("何音目か"); ax[-1].set_xticks((1, 8, 16, 24, 32)); hd, lb = ax[0].get_legend_handles_labels(); fig.legend(hd, lb, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .945), fontsize=9.5)
    fig.suptitle("短く戻ると、止まった先にも手本と同じ続きが足されることがある", fontsize=13, y=.99); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "a3435_examples.png", SRC + "。14〜20音で止まった旋律から2本。多さを表す選び方ではない")


if __name__ == "__main__":
    main()
