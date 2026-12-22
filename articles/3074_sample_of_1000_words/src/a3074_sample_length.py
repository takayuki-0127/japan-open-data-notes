"""3074 書き手ごとの手本が1,000語しかないと、20,000語あるときより、500語の文の当たる割合は何ポイント低いか（書き手の見分け）

短い手本は20,000語の手本の頭。候補の全員が短いときと、1人だけ短いときの両方を数える。この場面で足す乱数はない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, write_text, write_sample, distance, pick, hit, mean_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED, BLOCK, WORDS, SAMPLE_STEPS,
                    DATA, RES, BLUE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3074）。"
LENS = (200, 500, 1000, 2000)
LONG = 20000
REMAKE = (306901, 306902, 306903, 306904, 306905)



def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3069）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def spread(rows, key):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = [r[key][0] if isinstance(r[key], list) else r[key] for r in rows]
    return [min(v), max(v)]


def grow(F, lengths):
    """文を100語ずつ書き足し、lengths の長さごとに（長さ, 文での割合）を返す"""
    x = 0
    for k in range(max(lengths) // BLOCK):
        x = x + write_text(F["rate"], BLOCK, F["seed"], start=k)
        if BLOCK * (k + 1) in lengths:
            yield BLOCK * (k + 1), x / (BLOCK * (k + 1))


def other(x, q, how):
    """ほかの測り方。plain：差の2乗をそのまま足す、spread：差の大きさ÷候補どうしの標準偏差、rare：手本の割合でその文が出る見込み"""
    x, q = x[:, :, :WORDS], q[:, :, :WORDS]
    if how == "plain":
        return (x * x).sum(2)[:, :, None] + (q * q).sum(2)[:, None] - 2 * x @ q.transpose(0, 2, 1)
    if how == "spread":
        s = q.std(1, ddof=1)[:, None]; s = np.where(s > 0, s, 1)
        return np.stack([(np.abs(x - q[:, [j]]) / s).sum(2) for j in range(q.shape[1])], 2)
    l = np.log(np.maximum(q, 1e-6))
    return -(x @ l.transpose(0, 2, 1) + (1 - x.sum(2))[:, :, None] * np.log(1 - q.sum(2))[:, None])


def band(v):
    return list(mean_band(v))


def one_differs(x, base, alone, who):
    """who 人目だけ手本を alone に替え、ほかは base のまま照らす。組ごとの（本人の文の当たり, ほかの9人の文の当たり, who が選ばれた文の割合, ほかの9人の文が who にされた割合）（%）"""
    q = base.copy(); q[:, who] = alone[:, who]; p = pick(distance(x, q)); me = np.arange(10); rest = me != who
    return (100. * (p[:, who] == who), 100. * (p == me)[:, rest].mean(1), 100. * (p == who).mean(1), 100. * (p[:, rest] == who).mean(1))


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    F = make_field(); q = {s: write_sample(F["rate"], s) for s in SAMPLE_STEPS}
    grid = []; alone = []
    for n, x in grow(F, LENS):
        h = {s: hit(distance(x, v)) for s, v in q.items()}; h["true"] = hit(distance(x, F["rate"]))
        grid += [{"text": n, "sample": s, "hit": band(v), "minus_20000": band(v - h[LONG])} for s, v in h.items()]
        for s in SAMPLE_STEPS[:3]:                                     # 1人目だけ短い
            a = one_differs(x, q[LONG], q[s], 0)
            alone.append({"text": n, "first_writer": s, "others": LONG, **{k: band(v) for k, v in zip(("own_hit", "others_hit", "chosen", "wrongly_given"), a)}})
        a = one_differs(x, q[1000], q[LONG], 0)                         # 逆に、1人目だけ長い
        alone.append({"text": n, "first_writer": LONG, "others": 1000, **{k: band(v) for k, v in zip(("own_hit", "others_hit", "chosen", "wrongly_given"), a)}})
        if n == 500:
            H = h; p = pick(distance(x, q[LONG]))
            out["same_length"] = {"own_hit": band(100. * (p[:, 0] == 0)), "others_hit": band(100. * (p[:, 1:] == np.arange(1, 10)).mean(1)), "chosen": band(100. * (p == 0).mean(1))}
            out["each_alone"] = []
            for w in range(10):
                a = one_differs(x, q[LONG], q[1000], w); out["each_alone"].append({"writer": w + 1, "own_hit": band(a[0]), "chosen": band(a[2])})
            out["measures"] = [{"measure": "main", "hit_1000": band(h[1000]), "hit_20000": band(h[LONG]), "minus": band(h[1000] - h[LONG]), **alone_row(x, q, None)}]
            for m in ("plain", "spread", "rare"):
                u, v = hit(other(x, q[1000], m)), hit(other(x, q[LONG], m))
                out["measures"].append({"measure": m, "hit_1000": band(u), "hit_20000": band(v), "minus": band(u - v), **alone_row(x, q, m)})
    get = lambda n, s: next(r for r in grid if r["text"] == n and r["sample"] == s)
    out["main"] = {"hit_1000": get(500, 1000)["hit"], "hit_20000": get(500, LONG)["hit"], "minus": get(500, 1000)["minus_20000"], "true_rate": get(500, "true")["hit"], "true_minus_20000": get(500, "true")["minus_20000"]}
    out["steps"] = [{"from": a, "to": b, "gain": band(H[b] - H[a])} for a, b in ((1000, 2000), (2000, 5000), (5000, 20000), (20000, "true"))]
    x = write_text(F["rate"], 2000) / 2000; out["main"]["text2000_sample1000_minus_text500_sample20000"] = band(hit(distance(x, q[1000])) - H[LONG])
    out["grid"] = grid; out["one_differs"] = alone
    write_csv(DATA / "by_set.csv", [{"set": i + 1, **{f"hit_{s}": int(round(H[s][i] / 10)) for s in SAMPLE_STEPS}, "hit_true_rate": int(round(H["true"][i] / 10))} for i in range(len(H[LONG]))])
    del F, x, q
    out["remake"] = []
    for j in REMAKE:
        G = make_field(j); x = write_text(G["rate"], 500, j) / 500; s = write_sample(G["rate"], 1000, j); a, b = hit(distance(x, s)), hit(distance(x, G["sample"]))
        o = one_differs(x, G["sample"], s, 0)
        out["remake"].append({"seed": j, "hit_1000": band(a), "hit_20000": band(b), "minus": band(a - b), "own_hit": band(o[0]), "chosen": band(o[2])}); del G, x, s
    out["remake_range"] = {k: spread(out["remake"], k) for k in ("hit_1000", "hit_20000", "minus", "own_hit", "chosen")}
    (RES / "a3074_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_sample_and_text.csv", [{"text": r["text"], "sample": r["sample"], **flat("hit", r["hit"]), **flat("minus_20000", r["minus_20000"])} for r in grid])
    write_csv(RES / "one_writer_differs.csv", [{"text": r["text"], "first_writer": r["first_writer"], "others": r["others"], **{a: b for k in ("own_hit", "others_hit", "chosen", "wrongly_given") for a, b in flat(k, r[k]).items()}} for r in alone])

    # ---- 図1：手本の長さと当たり（文500語） ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); ks = [1000, 2000, 5000, LONG]
    for i, s in enumerate(ks):
        r = get(500, s)["hit"]; ax.bar(i, r[0], color=BLUE, width=.6, label="当たる割合" if i == 0 else None); ax.plot([i, i], r[1:], color=INK, lw=1.4); ax.text(i, r[0] - 6, num(r[0]) + "%", ha="center", fontsize=10.5, color="white")
    t = get(500, "true")["hit"][0]; ax.axhline(t, color=GRAY, ls="--", lw=1.4, label=f"手本の代わりに本当の割合と照らす（{num(t)}%）")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{s:,}語" for s in ks]); ax.set_xlabel("候補10人の手本の長さ（全員同じ）"); ax.set_ylabel("500語の文の当たる割合（%）"); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("手本が短いと当たりは大きく下がる")
    save(fig, "a3074_hit_by_sample.png", SRC + "文20,000本。細い縦線は95%の幅")

    # ---- 図2：1人だけ短い ----
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.5)); al = [next(r for r in alone if r["text"] == 500 and r["first_writer"] == s and r["others"] == LONG) for s in (1000, 2000, 5000)]
    sets = [r for r in al] + [out["same_length"]]
    for a, k, tt, yl in ((ax[0], "own_hit", "1人目が書いた文で、1人目が選ばれる割合", 100), (ax[1], "chosen", "全部の文で、1人目が選ばれる割合", 14)):
        for i, r in enumerate(sets):
            a.bar(i, r[k][0], color=BLUE, width=.6); a.plot([i, i], r[k][1:], color=INK, lw=1.4); a.text(i, r[k][2] + yl * .012, num(r[k][0]) + "%", ha="center", fontsize=10)
        a.set_xticks(range(4)); a.set_xticklabels(["1,000語", "2,000語", "5,000語", "20,000語\n（全員同じ）"]); a.set_ylim(0, yl); a.set_title(tt, fontsize=11.5); a.set_xlabel("1人目の手本の長さ"); a.set_ylabel("割合（%）")
    ax[1].axhline(10, color=INK, ls=":", lw=1.4, label="1人目が書いた文の割合（10%）"); ax[1].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("1人だけ手本が短いと、その人は選ばれにくい（ほかの9人は20,000語）", y=1.0); fig.tight_layout()
    save(fig, "a3074_one_short_sample.png", SRC + "500語の文。細い縦線は95%の幅")

    # ---- 図3：文を長くしても ----
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for s, ls, mk, dy in ((LONG, "-", "o", 2.6), (5000, "-.", "^", None), (2000, "--", "s", None), (1000, ":", "D", -6.5)):
        v = [get(n, s)["hit"] for n in LENS]; ax.plot(range(4), [r[0] for r in v], color=BLUE, ls=ls, marker=mk, lw=1.8, label=f"手本 {s:,}語")
        for i, r in enumerate(v):
            ax.plot([i, i], r[1:], color=INK, lw=1)
            if dy:
                ax.text(i, r[0] + dy, num(r[0], 1), ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{n:,}語" for n in LENS]); ax.set_xlabel("調べる文の長さ"); ax.set_ylabel("当たる割合（%）"); ax.set_ylim(0, 108); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("手本1,000語では、文を2,000語にしても8割に届かない")
    save(fig, "a3074_text_length.png", SRC + "数字は手本20,000語と1,000語の線だけに付けた。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"], round(time.time() - t0, 1), "秒")


def alone_row(x, q, how):
    """1人目だけ手本1,000語のとき、測り方 how で1人目が選ばれる割合（%）"""
    m = q[LONG].copy(); m[:, 0] = q[1000][:, 0]; p = pick(distance(x, m) if how is None else other(x, m, how))
    return {"one_short_own_hit": band(100. * (p[:, 0] == 0)), "one_short_chosen": band(100. * (p == 0).mean(1))}


if __name__ == "__main__":
    main()
