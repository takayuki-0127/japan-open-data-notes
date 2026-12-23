"""3438 曲の終わりの印も1つの音として数えると、32音の手本から直前の2音を見て作った旋律のうち、16音に届かず終わるのは何%で、64音を超えるのは何%なのか？（自動の旋律）

共通の場（場の種3429）の手本を使う。旋律の乱数は [3438, 場の種] から引く。印が出るまで作り、32音で切らない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の手本の曲（乱数の種 3429・3438）"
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


CAP = 3000


def grow_end(h, seed, k):
    """終わりの印が出るまで作った旋律の長さ［組×本］（印は数えない）。乱数は、始めに借りる曲を選ぶ分、そのあと1音ごとに残っている本数だけ引く"""
    T = next_table(h, k, end=True); S = len(h); sid = np.repeat(np.arange(S), MADE); g = np.random.default_rng([3438, seed]); N = S * MADE
    last = h[sid, (g.random(N) * h.shape[1]).astype(int), :k]; L = np.full(N, k); live = np.arange(N)
    for _ in range(CAP):
        y = look(T, last[live], sid[live], g.random(len(live))); go = y != END; live = live[go]
        if not len(live): return L.reshape(S, MADE)
        last[live] = np.c_[last[live][:, 1:], y[go]]; L[live] += 1
    raise RuntimeError("打ち切りに届いた")


def plain_end(h, seed, k):
    """同じ乱数で、表を辞書に、旋律を1本ずつの並びにして素朴に作り直した長さ（照らし合わせ用）"""
    S = len(h); g = np.random.default_rng([3438, seed]); v = g.random(S * MADE); tabs = []
    for s in range(S):
        d = {}
        for song in h[s].tolist():
            z = song + [END]
            for j in range(k, len(z)): d.setdefault(tuple(z[j - k:j]), []).append(z[j])
        tabs.append(d)
    mel = [h[i // MADE, int(v[i] * h.shape[1]), :k].tolist() for i in range(S * MADE)]; live = list(range(S * MADE))
    while live:
        w = g.random(len(live)); nxt = []
        for i, r in zip(live, w):
            c = tabs[i // MADE][tuple(mel[i][-k:])]; y = c[int(r * len(c))]
            if y != END: mel[i].append(y); nxt.append(i)
        live = nxt
    return np.array([len(m) for m in mel]).reshape(S, MADE)


def formula(k):
    """借りた k 音のあと、どの所でも（33−k）回に1回の割合で終わるとした値。32音の曲で、次の音か印がある所は33−kか所、そのうち印は1つ"""
    e = 1 / (LEN + 1 - k); q = 1 - e; n = np.arange(k, 5000); at = e * q ** (n - k); c = np.cumsum(at)
    return {"under16": float(100 * (1 - q ** (16 - k))), "over64": float(100 * q ** (65 - k)), "mean": float(k + q / e), "middle": int(n[np.searchsorted(c, .5)]), "q90": int(n[np.searchsorted(c, .9)]),
            "just32": float(100 * at[LEN - k]), "from24to40": float(100 * at[24 - k:41 - k].sum())}


def view(L):
    return {"under16": share(L < 16), "over64": share(L > 64), "mean": mean_band(L.mean(1)), "middle": int(q_inv(L, .5)), "q90": int(q_inv(L, .9)), "longest": int(L.max()), "just32": share(L == LEN), "from24to40": share((L >= 24) & (L <= 40))}


def main():
    out = checked(); hand = make_field()[0]; h = hand[:, :SONGS]; keep = {k: grow_end(h, FIELD_SEED, k) for k in (1, 2, 3, 4)}
    out["main"] = view(keep[2]); out["formula"] = {str(k): formula(k) for k in keep}; out["by_look"] = {str(k): view(L) for k, L in keep.items()}
    out["plain_check"] = {str(k): {"melodies": 20 * 20 * 10, "different": int((plain_end(h[:200], FIELD_SEED, k) != grow_end(h[:200], FIELD_SEED, k)).sum())} for k in (2, 4)}
    out["by_songs"] = {str(n): view(grow_end(hand[:, :n], FIELD_SEED, 2)) for n in (5, 100)}
    out["by_bias"] = {"main": {str(k): out["by_look"][str(k)] for k in (2, 4)}}
    for nm in ("weak", "strong"):
        H = make_field(bias=NAMES[nm])[0][:, :SONGS]; out["by_bias"][nm] = {str(k): view(grow_end(H, FIELD_SEED, k)) for k in (2, 4)}
    out["remake"] = {}
    for sd in REMAKES:
        H = make_field(sd)[0][:, :SONGS]; out["remake"][str(sd)] = {str(k): view(grow_end(H, sd, k)) for k in (2, 4)}
    # その長さまで続いた旋律のうち、そこで終わった割合（4音ずつまとめる）
    ends = []
    for lo in range(4, 64, 4):
        r = {"from": lo, "to": lo + 3}
        for k in (2, 4):
            L = keep[k]; n = sum((L >= j).sum(1) for j in range(lo, lo + 4)); b = ratio_band(((L >= lo) & (L < lo + 4)).sum(1), n); r.update({f"look{k}_pct": 100 * b[0], f"look{k}_low": 100 * b[1], f"look{k}_high": 100 * b[2]})
        ends.append(r)
    out["end_rate"] = ends; dump(out, "a3438_main.json")
    rows = [("main", 20, k, out["by_look"][str(k)]) for k in keep] + [("main", n, 2, out["by_songs"][str(n)]) for n in (5, 100)] + [(b, 20, k, out["by_bias"][b][str(k)]) for b in ("weak", "strong") for k in (2, 4)]
    write(RES / "by_way.csv", [{"bias": b, "songs": n, "look": k, "under16_pct": r["under16"][0], "over64_pct": r["over64"][0], "mean": r["mean"][0], "middle": r["middle"], "q90": r["q90"], "longest": r["longest"], "from24to40_pct": r["from24to40"][0]} for b, n, k, r in rows])
    write(DATA / "length_counts.csv", [{"length": n, **{f"look{k}": int((L == n).sum()) for k, L in keep.items()}} for n in range(1, max(L.max() for L in keep.values()) + 1)])
    write(DATA / "end_rate.csv", ends)

    # 図1：長さの分かれ方
    fig, ax = plt.subplots(figsize=(10, 4.9)); L = keep[2]; ed = np.arange(0, 132, 4); c = np.array([((L >= a) & (L < a + 4)).mean() * 100 for a in ed[:-1]]); e = 1 / 31
    f = [100 * sum(e * (1 - e) ** (n - 2) for n in range(max(a, 2), a + 4)) for a in ed[:-1]]
    ax.bar(ed[:-1] + 1.5, c, width=3.5, color=BLUE, label="直前の2音で作った旋律"); ax.plot(ed[:-1] + 1.5, f, color=INK, ls=":", lw=1.6, marker=".", label="式：どこでも31回に1回の割合で終わる")
    for x in (15.5, 63.5): ax.axvline(x, color=INK, ls=":", lw=1)
    m = out["main"]; ax.text(14.6, 12.6, f"16音に\n届かない\n{t(m['under16'][0])}%", ha="right", fontsize=10); ax.text(66, 9.0, f"64音を超える {t(m['over64'][0])}%\n（128音以上の{t(100 * (L >= 128).mean())}%は図の外）", fontsize=11)
    ax.text(18, 12.6, f"手本はどれも32音。\n作った旋律は平均{t(m['mean'][0])}音、真ん中{m['middle']}音", fontsize=11); ax.set(xlim=(-1.5, 129), ylim=(0, 14.6), xlabel="旋律の長さ（音、4音ずつ）", ylabel="旋律の割合（%）", xticks=(0, 16, 32, 48, 64, 80, 96, 112, 128)); ax.legend(frameon=False, loc="center right")
    ax.set_title("平均は手本の32音とほぼ同じでも、短い旋律と長い旋律に広く分かれる"); save(fig, "a3438_lengths.png", SRC + "。手本20曲、主の偏り、旋律20,000本")

    # 図2：見る音の数
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, z, tl, top in ((axs[0], "under16", "16音に届かない", 46), (axs[1], "over64", "64音を超える", 16.5)):
        for i, k in enumerate((1, 2, 3, 4)):
            r, q = out["by_look"][str(k)][z], out["formula"][str(k)][z]; ax.bar(i, r[0], width=.56, color={2: BLUE, 3: ORANGE, 4: GREEN}.get(k, "white"), edgecolor=INK if k == 1 else "none"); ax.vlines(i, r[1], r[2], color=INK, lw=1.4)
            ax.hlines(q, i - .36, i + .36, color=INK, ls=":", lw=2, label="式の値" if k == 1 else None); ax.text(i, max(r[2], q) + top * .02, t(r[0]) + "%", ha="center", fontsize=11)
        ax.set_xticks(range(4), [f"{k}音" for k in (1, 2, 3, 4)]); ax.set(ylim=(0, top), xlabel="直前に見る音の数", ylabel="旋律の割合（%）", title=tl); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("直前の4音を見ると、短い側も長い側も式より少ない"); fig.tight_layout(); save(fig, "a3438_by_look.png", SRC + "。手本20曲、主の偏り、旋律20,000本ずつ。縦の細い線は95%の幅")

    # 図3：続いた旋律のうち、そこで終わった割合
    fig, ax = plt.subplots(figsize=(9.5, 4.6)); x = [r["from"] + 1.5 for r in ends]
    for k, c, mk, d in ((2, BLUE, "o", -.25), (4, GREEN, "s", .25)):
        ax.vlines([a + d for a in x], [r[f"look{k}_low"] for r in ends], [r[f"look{k}_high"] for r in ends], color=INK, lw=1); ax.plot([a + d for a in x], [r[f"look{k}_pct"] for r in ends], color=c, marker=mk, lw=1.4, label=f"直前の{k}音"); ax.axhline(100 / (33 - k), color=INK, ls=":" if k == 2 else "-.", lw=1.1, label=f"直前の{k}音の式（{33 - k}回に1回）")
    ax.set(ylim=(0, 7), xticks=range(4, 65, 4), xlabel="旋律の長さ（音、4音ずつ）", ylabel="続いた旋律がそこで終わる割合（%）"); ax.legend(frameon=False, ncol=2, fontsize=9.5, loc="upper right"); ax.set_title("2音ではどの長さでもほぼ同じ割合で終わり、4音では長さで変わる"); save(fig, "a3438_end_rate.png", SRC + "。手本20曲、主の偏り。縦の細い線は95%の幅")


if __name__ == "__main__":
    main()
