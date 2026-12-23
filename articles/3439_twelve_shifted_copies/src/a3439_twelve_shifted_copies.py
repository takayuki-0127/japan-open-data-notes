"""3439 手本を12通りの高さにずらした写しを手本に足すと、直前の3音を見る決まりで途中で止まる旋律は何分の1になるのか？（自動の旋律）

共通の場（場の種3429）を使う。場面の乱数は使わない。音の番号に0〜11を足し、12以上になったら12を引いた曲を手本に足す。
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


RARE = (1, 3, 6, 8, 10)
WAYS = {"1": (0,), "2": (0, 7), "3": (0, 5, 7), "6": (0, 2, 4, 5, 7, 9), "12": tuple(range(12))}


def shifted(h, steps=range(12)):
    """高さを steps だけずらした曲を並べる（0 はもとの曲）"""
    return np.concatenate([(h + s) % NOTES for s in steps], 1).astype(np.int8)


def times(a, b): return boot_band(lambda p, q: p / q, stopped(a).mean(1), stopped(b).mean(1))
def notes(m): return (100 * np.bincount(m[m >= 0], minlength=NOTES) / (m >= 0).sum()).tolist()
def rare(m): return float(100 * np.isin(m, RARE).sum() / (m >= 0).sum())


def compare(h, w, u, k=3):
    a, b = grow(h, u, k), grow(w, u, k)
    return {"stop": share(stopped(a)), "stop_shift": share(stopped(b)), "one_over": times(a, b)}, a, b


def main():
    out = checked(); hand, other, u = make_field(); h, o = hand[:, :SONGS], other[:, :SONGS]; out["by_bias"] = {}
    for nm, bi in NAMES.items():
        if nm == "main": H, O, U = hand, other, u
        else: H, O, U = make_field(bias=bi)
        g, z = H[:, :SONGS], O[:, :SONGS]; w = shifted(g); r, a, b = compare(g, w, U)
        r.update(rare_hand=rare(g), rare=rare(a), rare_shift=rare(b), same_own=same(g, a), same_own_unseen=same(z, a), same_shift_own=same(g, b), same_shift_own_unseen=same(z, b), same_shift_all=same(w, b), same_shift_all_unseen=same(shifted(z), b), stop_100_songs=share(stopped(grow(H, U, 3))))
        out["by_bias"][nm] = r
        if nm == "main": A, B = a, b
        del H, O, U, g, z, w
    out["main"] = out["by_bias"]["main"]; out["note_share"] = {"hand": notes(h), "made": notes(A), "made_shift": notes(B)}
    out["by_ways"] = {n: share(stopped(grow(shifted(h, s), u, 3))) for n, s in WAYS.items()}
    out["by_look"] = {str(k): compare(h, shifted(h), u, k)[0] for k in (2, 4)}
    out["by_songs"] = {"5": compare(hand[:, :5], shifted(hand[:, :5]), u)[0], "100": {**compare(hand[:200], shifted(hand[:200]), u[:200])[0], "sets": 200}}
    del hand, other; out["remake"] = {}
    for sd in REMAKES:
        H, _, U = make_field(sd); H = H[:, :SONGS]; out["remake"][str(sd)] = compare(H, shifted(H), U)[0]
    dump(out, "a3439_main.json")
    rows = [(JA[n] + "・手本20曲・3音", out["by_bias"][n]) for n in NAMES] + [(f"主の偏り・手本20曲・{k}音", r) for k, r in out["by_look"].items()] + [(f"主の偏り・手本{k}曲・3音", r) for k, r in out["by_songs"].items()]
    write(RES / "by_way.csv", [{"way": n, "stop_pct": r["stop"][0], "stop_shift_pct": r["stop_shift"][0], "one_over": r["one_over"][0], "one_over_low": r["one_over"][1], "one_over_high": r["one_over"][2]} for n, r in rows])
    write(RES / "by_ways.csv", [{"heights": n, "songs": 20 * int(n), "stop_pct": r[0], "low": r[1], "high": r[2]} for n, r in out["by_ways"].items()])
    write(DATA / "note_share.csv", [{"note": i, **{z: out["note_share"][z][i] for z in out["note_share"]}} for i in range(NOTES)])

    # 図1：止まる割合（足す高さの数）
    fig, ax = plt.subplots(figsize=(9, 4.7))
    for i, (n, r) in enumerate(out["by_ways"].items()):
        ax.bar(i, r[0], width=.58, color=PURPLE if i else ORANGE, label={0: "もとの手本だけ", 1: "ずらした曲を足す"}.get(i)); ax.vlines(i, r[1], r[2], color=INK, lw=1.4); ax.text(i, r[2] + .4, t(r[0]) + "%", ha="center", fontsize=12)
    ax.set_xticks(range(5), ["もとの高さだけ\n（20曲）"] + [f"{n}通りの高さ\n（{20 * int(n)}曲）" for n in ("2", "3", "6", "12")]); ax.set(ylim=(0, 22), ylabel="32音に届かず止まる旋律（%）"); ax.legend(frameon=False)
    ax.set_title(f"12通りにすると、止まる旋律は{t(out['main']['one_over'][0])}分の1"); save(fig, "a3439_by_heights.png", SRC + "。直前の3音、主の偏り、旋律20,000本ずつ。縦の細い線は95%の幅")

    # 図2：偏り
    fig, ax = plt.subplots(figsize=(9, 4.7))
    for i, nm in enumerate(NAMES):
        r = out["by_bias"][nm]
        for d, z, c, l in ((-.19, "stop", ORANGE, "もとの手本20曲"), (.19, "stop_shift", PURPLE, "12通りにずらして足した240曲")):
            v = r[z]; ax.bar(i + d, v[0], width=.34, color=c, label=l if i == 0 else None); ax.vlines(i + d, v[1], v[2], color=INK, lw=1.4); ax.text(i + d, v[2] + .6, t(v[0]) + "%", ha="center", fontsize=11)
    ax.set_xticks(range(3), [f"{JA[n]}\n（{t(out['by_bias'][n]['one_over'][0])}分の1）" for n in NAMES]); ax.set(ylim=(0, 38), ylabel="32音に届かず止まる旋律（%）"); ax.legend(frameon=False)
    ax.set_title("足したあとはどれも4%弱。何分の1かの違いは、もとの割合の違い"); save(fig, "a3439_by_bias.png", SRC + "。直前の3音、旋律20,000本ずつ。縦の細い線は95%の幅")

    # 図3：音の出方
    fig, ax = plt.subplots(figsize=(10, 4.7)); x = np.arange(NOTES); q = out["note_share"]
    for d, z, st, l in ((-.27, "hand", dict(color=LIGHT, edgecolor=INK, lw=.7), "手本20曲"), (0, "made", dict(color=ORANGE), "もとの手本から作った旋律"), (.27, "made_shift", dict(color=PURPLE), "ずらして足した手本から作った旋律")): ax.bar(x + d, q[z], width=.26, label=l, **st)
    ax.axhline(100 / 12, color=INK, ls=":", lw=1.3, label="12の音が全部同じ割合（8.3%）"); ax.set_xticks(x, [f"音{i}" for i in x]); ax.set(ylim=(0, 25), ylabel="音の割合（%）"); ax.legend(frameon=False, ncol=2, fontsize=9.5, loc="upper right")
    ax.set_title("ずらした曲を足すと、手本にあった音の出方の違いが消える"); save(fig, "a3439_note_share.png", SRC + "。直前の3音、主の偏り、旋律20,000本ずつ")


if __name__ == "__main__":
    main()
