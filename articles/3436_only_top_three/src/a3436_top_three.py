"""3436 次の音を、よく続いた上から3つの中だけで選ぶ決まりにすると、手本でいちばん多い音の割合は、作った旋律では何倍に強まるのか？（自動の旋律）

共通の場（場の種3429）を使う。場面の乱数は使わない。直前の2音を見る。3つの中では、手本に続いた回数に比例して選ぶ。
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
def note_pct(x): return (100 * np.bincount(x[x >= 0].astype(int), minlength=NOTES) / (x >= 0).sum()).tolist()


def top_note(h):
    """組ごとの、手本でいちばん多い音の番号・その数・音の全部の数"""
    f = np.array([np.bincount(x.ravel(), minlength=NOTES) for x in h]); return f.argmax(1), f.max(1), f.sum(1)


def count(h, o, mel):
    """手本でいちばん多い音の割合と、手本の割合の何倍か。手本と同じ8音の続きと、見ていない手本との割合"""
    n, base, al = top_note(h); c = ((mel == n[:, None, None]) & (mel >= 0)).sum((1, 2)); d = (mel >= 0).sum((1, 2)); s, q = per_set(*same_run(h, mel)), per_set(*same_run(o, mel)); r = (c / d) / (base / al)
    return {"share": pct(ratio_band(c, d)), "times": boot_band(lambda x, y, z, w: (x / y) / (z / w), c, d, base, al), "sets_up_pct": float(100 * (r > 1).mean()), "times_by_set_p10_50_90": [float(q_inv(r, z)) for z in (.1, .5, .9)],
            "same": pct(ratio_band(*s)), "unseen": pct(ratio_band(*q)), "same_minus_unseen": pct(gap_band(*s, *q)), "stop": mean_band(100 * (lengths(mel) < LEN).mean(1))}


def pair(seed=FIELD_SEED, bias=MAIN, songs=SONGS):
    H, O, u = make_field(seed, bias); h, o = H[:, :songs], O[:, :songs]; n, b, al = top_note(h); a, c = grow(h, u, 2), grow(h, u, 2, top=3)
    return {"hand": pct(ratio_band(b, al)), "free": count(h, o, a), "top3": count(h, o, c)}, (h, o, u, a, c)


def main():
    out = checked(); out["main"], (h, o, u, a, c) = pair(); out["sets_by_top_note"] = np.bincount(top_note(h)[0], minlength=NOTES).tolist()
    N = {"hand": note_pct(h), "free": note_pct(a), "top3": note_pct(c)}; out["note_share"] = N
    out["by_top"] = {str(z): count(h, o, grow(h, u, 2, top=z)) for z in (1, 2, 5)}
    out["by_look"] = {f"{k}_{z or 'free'}": count(h, o, grow(h, u, k, top=z)) for k in (1, 3) for z in (None, 3)}
    out["without_borrowed"] = count(h, o, c[..., 2:])["times"]; g = h[:, ::-1]; out["ties_other_way"] = count(g, o, grow(g, u, 2, top=3))["times"]
    T = next_table(h, 2); key, nx = T["key"], T["nxt"]; p = np.unique(key * 13 + nx) // 13; rows, cand = np.unique(p, return_counts=True); out["rows_with_over_3_kinds_pct"] = float(100 * (cand > 3).mean())
    out["songs_100"] = pair(songs=100)[0]; out["by_bias"] = {nm: out["main"] if nm == "main" else pair(bias=b)[0] for nm, b in NAMES.items()}
    out["remake"] = {str(s): {"hand": r["hand"], "top3": r["top3"]["share"], "times": r["top3"]["times"], "same": r["top3"]["same"], "unseen": r["top3"]["unseen"]} for s in REMAKES for r in [pair(s)[0]]}
    dump(out, "a3436_main.json")
    write(RES / "by_way.csv", [{"way": nm, "share_pct": r["share"][0], "times": r["times"][0], "times_low": r["times"][1], "times_high": r["times"][2], "same_pct": r["same"][0], "unseen_pct": r["unseen"][0], "stop_pct": r["stop"][0]}
                               for nm, r in (("2_free", out["main"]["free"]), ("2_top1", out["by_top"]["1"]), ("2_top2", out["by_top"]["2"]), ("2_top3", out["main"]["top3"]), ("2_top5", out["by_top"]["5"]), ("1_free", out["by_look"]["1_free"]), ("1_top3", out["by_look"]["1_3"]), ("3_free", out["by_look"]["3_free"]), ("3_top3", out["by_look"]["3_3"]), ("2_free_songs100", out["songs_100"]["free"]), ("2_top3_songs100", out["songs_100"]["top3"]))])
    write(DATA / "note_share.csv", [{"note": i, "hand_pct": N["hand"][i], "free_pct": N["free"][i], "top3_pct": N["top3"][i]} for i in range(NOTES)])

    KW = ((-.27, LIGHT, "手本"), (0, BLUE, "決まりなし（直前の2音）"), (.27, PURPLE, "上から3つだけ"))
    # 図1：いちばん多い音の割合
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    for i, nm in enumerate(NAMES):
        r = out["by_bias"][nm]
        for (d, col, w), q in zip(KW, (r["hand"], r["free"]["share"], r["top3"]["share"])):
            ax.bar(i + d, q[0], width=.25, color=col, edgecolor=INK if col == LIGHT else col, lw=.7, label=w if i == 0 else None); ax.vlines(i + d, q[1], q[2], color=INK, lw=1.4); ax.text(i + d, q[2] + .35, t(q[0]) + "%", ha="center", fontsize=10)
    ax.set_xticks(range(3), [f"{JA[z]}\n上から3つだけで{t(out['by_bias'][z]['top3']['times'][0], 2)}倍" for z in NAMES]); ax.set(ylim=(0, 33), ylabel="手本でいちばん多い音の割合（%）"); ax.legend(frameon=False, loc="upper left", ncol=3)
    ax.set_title("いちばん多い音の強まりは、この場では1割前後"); save(fig, "a3436_top_note.png", SRC + "。手本20曲。いちばん多い音は手本の組ごとに決める。棒の先の細い線は95%の幅")

    # 図2：音ごとの割合
    fig, ax = plt.subplots(figsize=(10, 4.9)); x = np.arange(NOTES)
    for (d, col, w), z in zip((KW[0], KW[2]), ("hand", "top3")): ax.bar(x + d * .72, N[z], width=.37, color=col, edgecolor=INK if col == LIGHT else col, lw=.7, label=w)
    for i in range(NOTES):
        for d, z in ((-.22, "hand"), (.22, "top3")): ax.text(i + d, N[z][i] + .3, t(N[z][i]), ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"音{i}" for i in x]); ax.set(ylim=(0, 26), ylabel="全部の音に占める割合（%）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("もとの割合に比べて大きく変わるのは、めったに出ない音の方"); save(fig, "a3436_each_note.png", SRC + "。主の偏り、手本20曲、直前の2音")

    # 図3：同じ8音の続きと偶然
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    for p, r, tl in ((ax[0], out["main"], "手本20曲"), (ax[1], out["songs_100"], "手本100曲")):
        for i, (z, col) in enumerate((("free", BLUE), ("top3", PURPLE))):
            for d, f, cc in ((-.18, "same", col), (.18, "unseen", GRAY)):
                q = r[z][f]; p.bar(i + d, q[0], width=.33, color=cc, label={"free": "手本と同じ（決まりなし）", "top3": "手本と同じ（上から3つだけ）"}[z] if f == "same" else ("見ていない手本との割合（偶然の目安）" if i else None)); p.vlines(i + d, q[1], q[2], color=INK, lw=1.4); p.text(i + d, q[2] + .2, t(q[0], 2) + "%", ha="center", fontsize=10.5)
        p.set_xticks((0, 1), ("決まりなし", "上から3つだけ")); p.set_title(tl, fontsize=11.5); p.set_ylim(0, 12)
    ax[0].set_ylabel("同じ8音の続き（%）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.suptitle("手本と同じ続きは増えるが、偶然に同じになる分も増える", fontsize=13); fig.tight_layout(); save(fig, "a3436_same_run.png", SRC + "。直前の2音、主の偏り。棒の先の細い線は95%の幅")


if __name__ == "__main__":
    main()
