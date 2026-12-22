"""3075 2人が半分ずつ書いた500語の文を1人の文として照らすと、2人のどちらも選ばれない割合は何%か（書き手の見分け）

前の半分を i 人目、後の半分を次の人（10人目の次は1人目）が書く。2人とも候補の中にいる。
足す乱数は、前の半分・後の半分・1人で書いた文の後の半分が [3075, 1〜3, 場の種]、後の人が書く量を変える確かめが [3075, 4〜5, 語数]。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, draw, distance, pick, mean_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED, WORDS, DATA, RES, BLUE, ORANGE, PURPLE, INK)

NO = 3075
SRC = "出典：作成者が置いた架空のデータ（記事3075）。"
LENS = (200, 500, 1000, 2000, 4000)
SECOND = (50, 100, 150, 200)                      # 500語のうち後の人が書く語数（確かめ）
REMAKE = (306901, 306902, 306903, 306904, 306905)
ME = np.arange(10); NEXT = (ME + 1) % 10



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


def share(m):
    """組ごとの割合（%）を平均し、幅を付ける"""
    return list(mean_band(100. * m.mean(1)))


def who(p):
    """選ばれたのが 前の人・後の人・どちらでもない の割合（%）"""
    a, b = p == ME, p == NEXT
    return {"first": share(a), "second": share(b), "neither": share(~(a | b))}


def halves(F, n):
    """前の半分・後の半分（次の人）・1人で書いた文の後の半分の、語ごとの回数"""
    r, s, h = F["rate"], F["seed"], n // 2
    return draw(r, h, [NO, 1, s]), draw(np.roll(r, -1, 1), h, [NO, 2, s]), draw(r, h, [NO, 3, s])


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    F = make_field(); r, q = F["rate"], F["sample"]; r2 = np.roll(r, -1, 1); rows = []
    pair = np.sort(np.stack([ME, NEXT], 1), 1)
    for n in LENS:
        A, B, A2 = halves(F, n); d = distance((A + B) / n, q); p = pick(d); one = pick(distance((A + A2) / n, q)); half = pick(distance(A / (n // 2), q))
        o = np.argsort(d, 2); rk = np.argsort(o, 2); rf, rs = rk[:, ME, ME], rk[:, ME, NEXT]              # 0 がいちばん近い
        w = who(p); a, b = p == ME, p == NEXT
        rows.append({"length": n, **w, "first_minus_second": list(mean_band(100. * a.mean(1) - 100. * b.mean(1))), "one_writer_miss": share(one != ME), "neither_minus_miss": list(mean_band(100. * (~(a | b)).mean(1) - 100. * (one != ME).mean(1))),
                     "first_half_only_miss": share(half != ME), "top2_is_pair": share((np.sort(o[:, :, :2], 2) == pair).all(2)), "both_in_top3": share((rf < 3) & (rs < 3)), "either_in_top2": share((rf < 2) | (rs < 2)), "none_in_top3": share((rf >= 3) & (rs >= 3))})
        if n == 500:
            out["measures"] = [{"measure": "main", **w}] + [{"measure": m, **who(pick(other((A + B) / n, q, m)))} for m in ("plain", "spread", "rare")]
            write_csv(DATA / "by_set.csv", [{"set": i + 1, "first": int(a[i].sum()), "second": int(b[i].sum()), "neither": int((~(a | b))[i].sum()), "one_writer_miss": int((one != ME)[i].sum())} for i in range(len(p))])
    out["by_length"] = rows; out["main"] = next(x for x in rows if x["length"] == 500); m = out["main"]
    out["main_ratio_neither_to_miss"] = m["neither"][0] / m["one_writer_miss"][0]
    out["main_either"] = 100 - m["neither"][0]
    out["endless_text"] = who(pick(distance((r + r2) / 2, q)))       # 文が限りなく長いとき：2人の本当の割合の真ん中を手本と照らす
    out["second_part"] = [{"second_words": 0, "first": [100 - m["one_writer_miss"][0], 100 - m["one_writer_miss"][2], 100 - m["one_writer_miss"][1]], "second": None, "neither": None}]
    for k in SECOND:
        x = (draw(r, 500 - k, [NO, 4, k]) + draw(r2, k, [NO, 5, k])) / 500; out["second_part"].append({"second_words": k, **who(pick(distance(x, q)))})
    out["second_part"].append({"second_words": 250, "first": m["first"], "second": m["second"], "neither": m["neither"]})
    del F, r, q, r2
    out["remake"] = []
    for j in REMAKE:
        G = make_field(j); rec = {"seed": j}
        for n in (500, 4000):
            A, B, A2 = halves(G, n); w = who(pick(distance((A + B) / n, G["sample"]))); rec[f"neither_{n}"] = w["neither"]
            if n == 500:
                rec["first"], rec["second"] = w["first"], w["second"]; rec["one_writer_miss"] = share(pick(distance((A + A2) / n, G["sample"])) != ME)
        out["remake"].append(rec); del G
    out["remake_range"] = {k: spread(out["remake"], k) for k in ("neither_500", "neither_4000", "first", "second", "one_writer_miss")}
    (RES / "a3075_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_length.csv", [{"length": x["length"], **{a: b for k in x if k != "length" for a, b in flat(k, x[k]).items()}} for x in rows])
    sp = out["second_part"][1:]
    write_csv(RES / "second_part.csv", [{"second_words": x["second_words"], **{a: b for k in ("first", "second", "neither") for a, b in flat(k, x[k]).items()}} for x in sp])

    # ---- 図1：だれが選ばれたか（文の長さごと） ----
    KINDS = (("first", BLUE, "", "前の人"), ("second", ORANGE, "", "後の人"), ("neither", PURPLE, "", "どちらでもない（ほかの8人）"))
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for c, (k, col, _, nm) in enumerate(KINDS):
        for i, x in enumerate(rows):
            v = x[k]; ax.bar(i + (c - 1) * .27, v[0], width=.25, color=col, label=nm if i == 0 else None); ax.plot([i + (c - 1) * .27] * 2, v[1:], color=INK, lw=1.2); ax.text(i + (c - 1) * .27, v[2] + .8, num(v[0], 1), ha="center", fontsize=8.8)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{n:,}語" for n in LENS]); ax.set_xlabel("文の長さ（2人が半分ずつ書く）"); ax.set_ylabel("選ばれた割合（%）"); ax.set_ylim(0, 62); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3)
    ax.set_title("半分ずつ書いた文では、書いていない人が選ばれることがある")
    save(fig, "a3075_who_is_picked.png", SRC + "長さごとに20,000本。細い縦線は95%の幅")

    # ---- 図2：1人の文の外れとくらべる ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(5), [x["neither"][0] for x in rows], color=PURPLE, marker="o", lw=1.9, label="2人が半分ずつ書いた文で、どちらも選ばれない")
    ax.plot(range(5), [x["one_writer_miss"][0] for x in rows], color=PURPLE, marker="s", mfc="white", ls="--", lw=1.6, label="1人で書いた文で、本人が選ばれない")
    e = out["endless_text"]["neither"][0]; ax.axhline(e, color=PURPLE, ls=":", lw=1.3, label=f"半分ずつの文が限りなく長いとき（{num(e, 1)}%）")
    for k, dy in (("neither", 2.2), ("one_writer_miss", 2.2)):
        for i, x in enumerate(rows):
            ax.plot([i, i], x[k][1:], color=INK, lw=1); ax.text(i + .04, x[k][0] + dy, num(x[k][0], 1 if x[k][0] > 1 else 2), ha="left", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{n:,}語" for n in LENS]); ax.set_xlabel("文の長さ"); ax.set_ylabel("割合（%）"); ax.set_ylim(-1.5, 68); ax.set_xlim(-.3, 4.5); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("1人の文の外れはほぼ消えるが、半分ずつの文では残る")
    save(fig, "a3075_not_going_to_zero.png", SRC + "細い縦線は95%の幅")

    # ---- 図3：後の人が書く量 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); b = np.zeros(5)
    for k, col, _, nm in KINDS:
        v = np.array([x[k][0] for x in sp]); ax.bar(range(5), v, bottom=b, color=col, width=.62, label=nm)
        for i in range(5):
            thin = v[i] < 5; ax.text(i + (.34 if thin else 0), b[i] + v[i] / 2, num(v[i], 1), ha="left" if thin else "center", va="center", color=INK if thin else "white", fontsize=10)
        b += v
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{x['second_words']}語\n（{x['second_words'] // 5}%）" for x in sp]); ax.set_xlabel("500語のうち、後の人が書いた量"); ax.set_ylabel("選ばれた割合（%）"); ax.set_ylim(0, 116); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=3)
    ax.set_title("後の人が書く量を増やすと、どちらでもない人も増える")
    save(fig, "a3075_second_writer_part.png", SRC + "500語の文。3つを足すと100%", y=-.06)
    print("all_equal", out["field_check"]["all_equal"], round(time.time() - t0, 1), "秒")


if __name__ == "__main__":
    main()
