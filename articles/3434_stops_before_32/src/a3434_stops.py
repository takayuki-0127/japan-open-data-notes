"""3434 直前の3音を見て作った旋律のうち、32音に届く前に次の音が見つからず止まるのは、手本20曲と100曲とでそれぞれ何%なのか？（自動の旋律）

共通の場（場の種3429）を使う。64音まで作る確かめだけ、旋律の乱数を場面の種3434から引く。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の手本の曲（乱数の種 3429）"
REMAKES = (342901, 342902, 342903, 342904, 342905)
SONGS_AT = (5, 10, 20, 40, 100)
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
def stop_rate(mel, length=LEN): return 100 * (lengths(mel) < length).mean(1)          # 組ごとの、止まった旋律の割合（%）


def dead_ends(h, k):
    """終わりの k 音の並びが、その組の手本のどこにも次の音を持たない曲か［組×曲］"""
    T = next_table(h, k); q = codes(h, k)[..., -1] + np.arange(len(h))[:, None] * NOTES ** k
    i = np.minimum(np.searchsorted(T["key"], q), len(T["key"]) - 1); return T["key"][i] != q


def both(s20, s100):
    """20曲と100曲の止まる割合、その差、20曲は100曲の何倍か"""
    return {"stop_20": mean_band(s20), "stop_100": mean_band(s100), "gap": mean_band(s20 - s100), "times": boot_band(lambda a, b: a / b, s20, s100)}


def one_field(seed, bias):
    hand, _, u = make_field(seed, bias); return both(stop_rate(grow(hand[:, :20], u, 3)), stop_rate(grow(hand, u, 3)))


def main():
    out = checked(); hand, _, u = make_field(); S, D = {}, {}
    for k in (2, 3, 4):
        for n in SONGS_AT:
            mel = grow(hand[:, :n], u, k); S[k, n] = stop_rate(mel); d = dead_ends(hand[:, :n], k); D[k, n] = d
            if k == 3 and n in (20, 100):
                L = lengths(mel); z = L[L < LEN]; out[f"stopped_length_{n}"] = {"melodies": int(len(z)), "mean": float(z.mean()), "p10_50_90": [int(q_inv(z, q)) for q in (.1, .5, .9)]}
    out = {"field_check": out.pop("field_check"), "main": both(S[3, 20], S[3, 100]), **out}
    out["by_look_and_songs"] = {f"{k}_{n}": mean_band(v) for (k, n), v in S.items()}
    out["gap_4_notes_10_minus_5"] = mean_band(S[4, 10] - S[4, 5])
    out["dead_ends"] = {str(n): {"songs": mean_band(D[3, n].sum(1)), "share_pct": mean_band(100 * D[3, n].mean(1))} for n in SONGS_AT}
    out["by_bias"] = {nm: out["main"] if nm == "main" else one_field(FIELD_SEED, b) for nm, b in NAMES.items()}
    out["remake"] = {str(s): one_field(s, MAIN) for s in REMAKES}
    v = np.random.default_rng([3434, 0]).random((SETS, MADE, 64)); far = {n: lengths(grow(hand[:, :n], v, 3)) for n in (20, 100)}
    out["up_to_64"] = {str(n): {f"stop_before_{m}": mean_band(100 * (L < m).mean(1)) for m in (16, 32, 48, 64)} for n, L in far.items()}
    dump(out, "a3434_main.json")
    write(RES / "by_songs.csv", [{"look_back": k, "songs": n, "stop_pct": b[0], "stop_low": b[1], "stop_high": b[2], "dead_end_songs": float(D[k, n].sum(1).mean()), "dead_end_share_pct": float(100 * D[k, n].mean())} for (k, n), b in ((x, mean_band(y)) for x, y in S.items())])
    ms = np.arange(4, 65); cum = {n: np.array([100 * (L < m).mean() for m in ms]) for n, L in far.items()}
    write(DATA / "stopped_by_length.csv", [{"notes_wanted": int(m), "stop_pct_20_songs": float(cum[20][i]), "stop_pct_100_songs": float(cum[100][i])} for i, m in enumerate(ms)])

    # 図1：手本の数と止まる割合
    fig, ax = plt.subplots(figsize=(9, 5)); x = np.arange(len(SONGS_AT))
    for k, c, mk in ((4, GREEN, "^"), (3, ORANGE, "o"), (2, BLUE, "s")):
        b = np.array([mean_band(S[k, n]) for n in SONGS_AT]); ax.plot(x, b[:, 0], "-" + mk, color=c, lw=2, ms=7, label=f"直前の{k}音を見る"); ax.vlines(x, b[:, 1], b[:, 2], color=INK, lw=1.2, zorder=4)
        for i in range(len(x)): ax.text(i, b[i, 2] + 1, t(b[i, 0]) + "%", ha="center", fontsize=10)
    ax.set_xticks(x, [f"{n}曲" for n in SONGS_AT]); ax.set(ylim=(0, 52), xlabel="手本の曲の数（1曲32音。横の間隔は曲の数に比例していない）", ylabel="32音に届かず止まる旋律（%）"); ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_title("この場では、3音なら20曲で19%ほど、100曲で6%ほどが途中で止まる"); save(fig, "a3434_by_songs.png", SRC + "。印の上下の細い線は95%の幅")

    # 図2：何音まで作るかで変わる
    fig, ax = plt.subplots(figsize=(9, 4.8)); ax.plot(ms, cum[20], color=ORANGE, lw=2.6, label="手本20曲"); ax.plot(ms, cum[100], color=ORANGE, lw=2.2, ls=(0, (5, 2)), label="手本100曲")
    ax.axvline(32, color=INK, lw=1, ls=":"); ax.text(32.6, 37, "32音", fontsize=10.5)
    for n, dy in ((20, 1.4), (100, 1.4)):
        for m in (32, 64): ax.text(m - .5, cum[n][m - 4] + dy, t(cum[n][m - 4]) + "%", ha="right", fontsize=10.5)
    ax.set(xlim=(4, 65), ylim=(0, 41), xlabel="作りたい長さ（音の数）", ylabel="その長さに届かず止まる旋律（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("止まる割合は、何音まで作るかで変わる")
    save(fig, "a3434_by_length.png", SRC + "。直前の3音を見る。旋律は別の乱数（種 3434）で64音まで作ったので、種 3429 の旋律の32音（18.5%と6.2%）とは少し違う")

    # 図3：偏り
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, nm in enumerate(NAMES):
        for j, (key, w) in enumerate((("stop_20", "20曲"), ("stop_100", "100曲"))):
            q = out["by_bias"][nm][key]; xx = i + (j - .5) * .36; ax.bar(xx, q[0], width=.3, color=ORANGE); ax.vlines(xx, q[1], q[2], color=INK, lw=1.4); ax.text(xx, q[2] + .6, t(q[0]) + "%", ha="center", fontsize=11); ax.text(xx, -.7, w, ha="center", va="top", fontsize=10)
        ax.text(i, -3.2, JA[nm] + f"\n（{t(out['by_bias'][nm]['times'][0])}分の1）", ha="center", va="top", fontsize=11)
    ax.set_xticks([]); ax.set(ylim=(0, 36), ylabel="32音に届かず止まる旋律（%）"); ax.set_title("偏りで割合は変わるが、減り方はどれも3分の1ほど")
    save(fig, "a3434_by_bias.png", SRC + "。直前の3音を見る。棒の先の細い線は95%の幅", y=-.08)


if __name__ == "__main__":
    main()
