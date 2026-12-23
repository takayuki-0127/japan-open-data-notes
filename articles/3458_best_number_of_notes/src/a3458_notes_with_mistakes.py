"""3458 音の幅の書き方で1音ごとに10%間違えるとき、続く音を6音から14音まで延ばすと、本当の1曲に決まる割合がいちばん高いのは何音で、何%なのか？（旋律の探し方）

共通の場（場の種3453）を使う。音の数を替えて、残る曲がちょうど本当の1曲になる回を数える。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の曲の目録（乱数の種 3453）"
BIAS = (("弱い", WEAK), ("主", MAIN), ("強い", STRONG))
REMAKES = tuple(345301 + i for i in range(5))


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


def pct(v):
    """印（回ごと）の割合（%）と幅。幅は0〜100%で止める"""
    m, lo, hi = mean_band(v)
    return [100 * m, max(100 * lo, 0.0), min(100 * hi, 100.0)]


def gap(a, b):
    """同じ回どうしの差 a−b（ポイント）と幅"""
    return [100 * x for x in mean_band(np.asarray(a, float) - np.asarray(b, float))]


def lab(x, nd):
    """図に書く数（四捨五入）。3桁のときは終わりの0を落とす"""
    t = f"{round_half_up(round(x, 9), nd):,.{nd}f}"
    return t.rstrip("0").rstrip(".") if nd == 3 else t


def edge(ax, x, t):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5)


def plain_check(songs, x, way, who, wrong, asks=60):
    """別の作り：始めの asks 回を、目録の全部の続きと1つずつ照らして数え直し、(残る曲の数, 本当の曲があるか) を返す"""
    m = moves(songs, way); q = moves(x[:asks], way); k = q.shape[1]; r = []
    for i in range(asks):
        d = sum((m[:, j:m.shape[1] - k + 1 + j] != q[i, j]).astype(np.int8) for j in range(k)); ok = d.min(1) <= wrong; r.append((int(ok.sum()), bool(ok[who[i]])))
    return r


def differ(plain, n, has):
    """数え直しとの食い違いの数"""
    return sum(int(a != int(n[i])) + int(b != bool(has[i])) for i, (a, b) in enumerate(plain))


N = tuple(range(6, 15)); FAR = tuple(range(6, 17))       # 問いの範囲と、いちばん高い所が端でないかを見る範囲


def curve(cat, songs, who, at, e, rate):
    """音の数ごとの、1曲に決まった印"""
    return {n: one(*find(cat, slip(sing(songs, who, at, n), e, rate), WIDTH, who)) for n in FAR}


def summary(H):
    """割合と、6〜14音でいちばん高い音の数、それとの差、回を選び直したときにいちばん高くなる音の数"""
    b = max(N, key=lambda n: H[n].mean()); i = np.random.default_rng(1).integers(0, ASKS, (1000, ASKS)); t = np.array([H[n][i].mean(1) for n in N]).argmax(0) + N[0]
    return {"pct": {str(n): pct(H[n]) for n in FAR}, "best": b, "best_minus": {str(n): gap(H[b], H[n]) for n in FAR if n != b}, "best_in_redraw": {str(n): int((t == n).sum()) for n in N}}


def table_formula(songs, who, at, bias, rate):
    """式：割合の表から出した、ほかの曲に同じ続きがない割合 ×（1音も間違えない割合）"""
    return {str(n): float(100 * ((1 - chance(sing(songs, who, at, n), WIDTH, bias)) ** ((LEN - n + 1) * (SONGS - 1))).mean() * (1 - rate) ** n) for n in FAR}


def main():
    out = checked(); out["by_bias"] = {}
    for nm, b in BIAS:
        s, w, a, e = make_field(bias=b); C = s[:SONGS]; H = curve(C, s, w, a, e, .1); Z = curve(C, s, w, a, e, 0.); g = summary(H)
        g["no_mistake_pct"] = {str(n): pct(Z[n]) for n in FAR}; g["product"] = {str(n): float(100 * Z[n].mean() * .9 ** n) for n in FAR}; g["table_formula"] = table_formula(s, w, a, b, .1)
        out["by_bias"][nm] = g
        if b == MAIN:
            out["eleven_minus_ten"] = gap(H[11], H[10]); out["no_wrong_pct"] = {str(n): pct((e[:, :n, 0] >= .1).all(1)) for n in FAR}; out["no_wrong_formula"] = {str(n): 100 * .9 ** n for n in FAR}
            y = slip(sing(s, w, a, 10), e, .1); out["plain_check"] = {"asks": 60, "compared": 120, "differ": differ(plain_check(C, y, WIDTH, w, 0), *find(C, y, WIDTH, w))}
            write(DATA / "per_ask.csv", [{"ask": i + 1, "song": int(w[i]) + 1, "start": int(a[i]) + 1, **{f"one_{n}": int(H[n][i]) for n in N}} for i in range(ASKS)])
            out["by_rate"] = {"0.1": {k: g[k] for k in ("pct", "best", "best_minus", "best_in_redraw")}}; out["by_catalog"] = {str(SONGS): out["by_rate"]["0.1"]}
            for p in (.05, .2): out["by_rate"][str(p)] = summary(curve(C, s, w, a, e, p))
            for z in (500, SONGS_MAX): out["by_catalog"][str(z)] = summary(curve(s[:z], s, w % z, a, e, .1))
    out["remake"] = []
    for z in REMAKES:
        s, w, a, e = make_field(z); H = curve(s[:SONGS], s, w, a, e, .1); out["remake"].append({"seed": z, "best": max(N, key=lambda n: H[n].mean()), "eleven_minus_ten": gap(H[11], H[10]), "pct": {str(n): float(100 * H[n].mean()) for n in FAR}})
    dump(out, "a3458_main.json"); rows = []
    for kind, S in (("偏り", out["by_bias"]), ("間違いの割合", {k: v for k, v in out["by_rate"].items() if k != "0.1"}), ("目録の曲の数", {k: v for k, v in out["by_catalog"].items() if k != str(SONGS)})):
        for key, g in S.items(): rows += [{"setting": kind, "value": key, "notes": n, "one_pct": g["pct"][str(n)][0], "lo": g["pct"][str(n)][1], "hi": g["pct"][str(n)][2]} for n in FAR]
    write(RES / "by_notes.csv", rows); write(RES / "remake.csv", [{"seed": r["seed"], "best": r["best"], "eleven_minus_ten": r["eleven_minus_ten"][0], **{f"n{n}": r["pct"][str(n)] for n in FAR}} for r in out["remake"]])
    M = out["by_bias"]["主"]; col = lambda d: [d[str(n)][0] if isinstance(d[str(n)], list) else d[str(n)] for n in N]

    fig, ax = plt.subplots(figsize=(8.8, 5))
    ax.plot(N, col(M["no_mistake_pct"]), "--o", color=ORANGE, mfc="white", ms=6, label="1音も間違えない人なら1曲に決まる割合"); ax.plot(N, col(out["no_wrong_formula"]), ":", color=INK, lw=1.6, label="1音も間違えずに済む割合（式：0.9の音の数乗）")
    ax.plot(N, col(M["pct"]), "-s", color=ORANGE, ms=6, label="1音ごとに10%間違える人が1曲に決まる割合")
    for n in N: edge(ax, n, M["pct"][str(n)])
    for n in (10, 11): ax.text(n, M["pct"][str(n)][1] - 6, lab(M["pct"][str(n)][0], 3) + "%", ha="center", fontsize=9.5)
    ax.set_xticks(N); ax.set(ylim=(0, 118), xlabel="続けて口ずさんだ音の数", ylabel="割合（%）"); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("絞れる分と間違える分の引きかえで、10音と11音のあたりが高い"); save(fig, "a3458_by_notes.png", SRC + "。主の偏り、音の幅の書き方、目録5,000曲、4,000回。細い縦線は95%の幅")

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.7)); ST = (":o", "-s", "--^")
    P = (("偏りの強さ（間違い10%）", [(nm + ("偏り" if nm != "主" else "の偏り"), out["by_bias"][nm]) for nm, _ in BIAS]), ("間違いの割合（主の偏り）", [("5%", out["by_rate"]["0.05"]), ("10%（主）", M), ("20%", out["by_rate"]["0.2"])]), ("目録の曲の数（主の偏り）", [("500曲", out["by_catalog"]["500"]), ("5,000曲（主）", M), ("20,000曲", out["by_catalog"]["20000"])]))
    for ax, (t, L) in zip(axs, P):
        for st, (l, g) in zip(ST, L): v = col(g["pct"]); ax.plot(N, v, st, color=ORANGE, ms=5, label=l); ax.plot(g["best"], v[g["best"] - N[0]], "o", ms=12, mfc="none", mec=INK, mew=1.2)
        ax.set_xticks(N); ax.set(ylim=(0, 72), title=t, xlabel="口ずさんだ音の数"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    axs[0].set_ylabel("1曲に決まる割合（%）"); fig.suptitle("いちばん高い音の数は、偏り・間違いの割合・目録の大きさで動く", fontsize=13); fig.tight_layout(); save(fig, "a3458_settings.png", SRC + "。音の幅の書き方、4,000回。黒い輪は、数えた値がいちばん高い音の数（となりと見分けられないものもある）")

    fig, ax = plt.subplots(figsize=(8.8, 4.5)); L = [("主", out["eleven_minus_ten"])] + [(f"作り直し{i + 1}", r["eleven_minus_ten"]) for i, r in enumerate(out["remake"])]; ax.axhline(0, color=INK, ls=":", lw=1.2)
    for i, (t, v) in enumerate(L): edge(ax, i, v); ax.plot(i, v[0], "s", color=ORANGE, ms=8, zorder=6); ax.text(i + .1, v[0], ("+" if v[0] > 0 else "−") + lab(abs(v[0]), 3), va="center", fontsize=9.5)
    ax.set_xticks(range(6), [t for t, _ in L]); ax.set(xlim=(-.5, 5.7), ylabel="11音の割合 − 10音の割合（ポイント）", title="10音と11音の順は、主の目録と作り直した目録とで逆になる"); save(fig, "a3458_ten_or_eleven.png", SRC + "。作り直しは種 345301〜345305。主の偏り、間違い10%。細い縦線は95%の幅、0より上なら11音の方が高い")


if __name__ == "__main__":
    main()
