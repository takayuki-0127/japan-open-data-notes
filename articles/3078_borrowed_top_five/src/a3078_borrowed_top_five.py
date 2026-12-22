"""3078 上位5語の割合だけを別の書き手からまねた文で、本人が選ばれる割合とまねた相手が選ばれる割合は何%になるか（書き手の見分け）

1〜5番の語の割合だけを次の人の割合に置きかえて500語の文を作り、近さで選ぶ。まねる語・相手・文の長さ・測り方を変えて数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, write_text, distance, pick, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, BLOCK, WORDS,
                    DATA, RES, BLUE, ORANGE, GREEN, PURPLE, INK)

NO = 3078
N = 500                                     # 文の長さ（語）
TOP = 5                                     # まねる語の数（上から）
COUNTS = (0, 1, 3, 5, 10, 15, 20, 30)       # まねる語の数を変える
ME = np.arange(10); YOU = (ME + 1) % 10     # 本人と、まねる相手（次の人。10人目の次は1人目）
REMAKE = (306901, 306902, 306903, 306904, 306905)      # 場を作り直すときの種
REMADE = ("near", "plain", "without_borrowed_words", "words10", "farthest")      # 作り直した場で数える置き方（主な置き方、差の2乗、まねた語を外す、10個まねる、遠い人）
SRC = "出典：作成者が置いた架空のデータ（記事3078）。"


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def share(m):
    """組ごとの、あてはまる文の割合（%）"""
    return 100.0 * m.mean(1)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3069）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def texts(rate, lengths, seed):
    """文を100語ずつ書き足し、lengths の長さごとに（長さ, 語の割合）を返す"""
    x = 0
    for k in range(max(lengths) // BLOCK):
        x = x + write_text(rate, BLOCK, seed, start=k)
        if BLOCK * (k + 1) in lengths:
            yield BLOCK * (k + 1), x / (BLOCK * (k + 1))


def other(x, q, how):
    """ほかの測り方。plain 差の2乗をそのまま足す、spread 差の大きさ÷候補どうしの標準偏差、rare 手本の割合でその文が出る見込み"""
    x, q = x[:, :, :WORDS], q[:, :, :WORDS]
    if how == "plain":
        return (x * x).sum(2)[:, :, None] + (q * q).sum(2)[:, None] - 2 * x @ q.transpose(0, 2, 1)
    if how == "spread":
        s = q.std(1, ddof=1)[:, None]; s = np.where(s > 0, s, 1)
        return np.stack([(np.abs(x - q[:, [j]]) / s).sum(2) for j in range(q.shape[1])], 2)
    l = np.log(np.maximum(q, 1e-6))
    return -(x @ l.transpose(0, 2, 1) + (1 - x.sum(2))[:, :, None] * np.log(1 - q.sum(2))[:, None])


def borrow(rate, given, a, b):
    """a+1〜b 番の語の割合だけを相手の割合 given に置きかえる"""
    w = rate.copy(); w[:, :, a:b] = given[:, :, a:b]
    return w


def who(p, you=YOU):
    """本人・相手・ほかの8人が選ばれる割合と、本人−相手の差"""
    m, y = share(p == ME), share(p == you)
    return {"self": band(m), "other": band(y), "rest": band(100 - m - y), "self_minus_other": band(m - y)}


def partners(rate, q):
    """本当の割合と手本の近さで、本人を除いていちばん近い人といちばん遠い人の番号"""
    D = distance(rate, q); D[:, ME, ME] = np.inf; near = D.argmin(2); D[:, ME, ME] = -1
    return near, D.argmax(2)


def main():
    out = {"field_check": check_field()}
    F = make_field(); r, q, seed = F["rate"], F["sample"], F["seed"]; t = np.roll(r, -1, 1)
    lengths = (200, 500, 1000, 2000); base = {}; kept = {}; out["by_length"] = []; out["by_count"] = []
    for n, x in texts(r, lengths, seed):                          # まねのない文
        base[n] = pick(distance(x, q)); kept[n] = {"none": who(base[n])}
    for n, x in texts(borrow(r, t, 0, TOP), lengths, seed):       # 上位5語をまねた文
        p, d = pick(distance(x, q)), pick(distance(x, q, slice(TOP, WORDS)))
        out["by_length"].append({"length": n, "none": kept[n]["none"], "borrowed": who(p), "without_borrowed_words": who(d), "drop": band(share(p == ME) - share(base[n] == ME)),
                                 "back": band(share(d == ME) - share(p == ME)), "still_short": band(share(d == ME) - share(base[n] == ME))})
        if n == N:
            out["main"] = who(p); main_x = x; out["main"]["texts_self_other_rest"] = [int((p == ME).sum()), int((p == YOU).sum()), int(((p != ME) & (p != YOU)).sum())]
    x0 = write_text(r, N, seed) / N; out["none_without_top5"] = who(pick(distance(x0, q, slice(TOP, WORDS))))
    for m in COUNTS:
        x = write_text(borrow(r, t, 0, m), N, seed) / N; e = {"words": m, **who(pick(distance(x, q)))}
        if m < WORDS:
            e["without_borrowed_words"] = who(pick(distance(x, q, slice(m, WORDS))))["self"]
        out["by_count"].append(e)
    out["place"] = {"1-5": out["main"], **{f"{a + 1}-{b}": who(pick(distance(write_text(borrow(r, t, a, b), N, seed) / N, q))) for a, b in ((5, 10), (25, 30))}}
    out["measure"] = {"near": out["main"], "words100": who(pick(distance(main_x, q, slice(0, 100)))), **{a: who(pick(other(main_x, q, a))) for a in ("plain", "spread", "rare")}}
    out["measure_none"] = {"near": kept[N]["none"], "words100": who(pick(distance(x0, q, slice(0, 100)))), **{a: who(pick(other(x0, q, a))) for a in ("plain", "spread", "rare")}}
    near, far = partners(r, q); out["partner"] = {"next": out["main"]}
    for nm, j in (("nearest", near), ("farthest", far)):
        x = write_text(borrow(r, np.take_along_axis(r, j[:, :, None], 1), 0, TOP), N, seed) / N; out["partner"][nm] = who(pick(distance(x, q)), j)
    out["remake"] = []
    for s in REMAKE:
        G = make_field(s); x = write_text(borrow(G["rate"], np.roll(G["rate"], -1, 1), 0, TOP), N, s) / N; g = G["sample"]
        x10 = write_text(borrow(G["rate"], np.roll(G["rate"], -1, 1), 0, 10), N, s) / N; j = partners(G["rate"], g)[1]
        xf = write_text(borrow(G["rate"], np.take_along_axis(G["rate"], j[:, :, None], 1), 0, TOP), N, s) / N
        out["remake"].append({"seed": s, "near": who(pick(distance(x, g))), "plain": who(pick(other(x, g, "plain"))), "without_borrowed_words": who(pick(distance(x, g, slice(TOP, WORDS)))),
                              "words10": who(pick(distance(x10, g))), "farthest": who(pick(distance(xf, g)), j)})
    out["remake_range"] = {a: {k: [min(e[a][k][0] for e in out["remake"]), max(e[a][k][0] for e in out["remake"])] for k in ("self", "other", "rest", "self_minus_other")} for a in REMADE}
    (RES / "a3078_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [(f"words_{e['words']}", e) for e in out["by_count"]] + [(f"place_{k}", e) for k, e in out["place"].items()] + [(f"partner_{k}", e) for k, e in out["partner"].items()] \
        + [(f"measure_{k}", e) for k, e in out["measure"].items()] + [(f"measure_{k}_not_borrowed", e) for k, e in out["measure_none"].items()] \
        + [(f"length_{e['length']}_{k}", e[k]) for e in out["by_length"] for k in ("none", "borrowed", "without_borrowed_words")] + [(f"remake_{e['seed']}_{k}", e[k]) for e in out["remake"] for k in REMADE]
    write_csv(RES / "cases.csv", [{"case": a, **flat("self", e["self"]), **flat("other", e["other"]), **flat("rest", e["rest"]), **flat("self_minus_other", e["self_minus_other"])} for a, e in cases])
    write_csv(DATA / "by_borrowed_words.csv", [{"borrowed_words": e["words"], "self": e["self"][0], "other": e["other"][0], "rest": e["rest"][0]} for e in out["by_count"]])

    three = (("self", BLUE, "o", "-", "本人"), ("other", ORANGE, "s", "--", "まねた相手"), ("rest", PURPLE, "^", ":", "ほかの8人のだれか"))
    # ---- 図1：まねる語の数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); C = out["by_count"]
    for k, col, mk, ls, nm in three:
        ax.plot(COUNTS, [e[k][0] for e in C], color=col, marker=mk, ls=ls, lw=2, ms=6, label=nm)
        for e in C:
            ax.plot([e["words"]] * 2, e[k][1:], color=INK, lw=1.2)
    ax.axvline(TOP, color=INK, lw=.8, ls=":")
    for k, dx, dy, ha in (("self", .4, 3.2, "left"), ("rest", -.3, 3, "right"), ("other", .4, -5.2, "left")):
        ax.text(TOP + dx, out["main"][k][0] + dy, show(out["main"][k][0]) + "%", fontsize=10.5, ha=ha)
    ax.set_xticks(COUNTS); ax.set_xlabel("割合をまねた語の数（よく使う順の上から）"); ax.set_ylim(0, 100); ax.set_ylabel("選ばれる割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper center")
    ax.set_title("上位5語だけまねると本人は約45%、10語まねると相手の方が多い")
    save(fig, "a3078_by_borrowed_words.png", SRC + "500語の文、30個の語で照らす。まねるのは次の番号の人。細い縦線は95%の幅", y=-.05)

    # ---- 図2：同じ5語まねでも置き方で変わる ----
    rows = [("上位5語・次の人\n（主な置き方）", out["main"]), ("6〜10番の5語", out["place"]["6-10"]), ("26〜30番の5語", out["place"]["26-30"]), ("上位5語\nいちばん近い人", out["partner"]["nearest"]),
            ("上位5語\nいちばん遠い人", out["partner"]["farthest"]), ("上位5語・差の2乗を\nそのまま足して照らす", out["measure"]["plain"])]
    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    for d, (k, col, _, _, nm) in zip((-.27, 0, .27), three):
        for i, (_, e) in enumerate(rows):
            b = e[k]; ax.bar(i + d, b[0], width=.25, color=col, label=nm if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.2); ax.text(i + d, b[2] + 1.2, show(b[0]), ha="center", fontsize=9)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([a for a, _ in rows], fontsize=9.5); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("選ばれる割合（%）"); ax.legend(frameon=False, fontsize=10, ncol=3, loc="upper right")
    ax.set_title("5語のまねの効き方は置き方で動き、相手の方が多くなる置き方もある")
    save(fig, "a3078_settings.png", SRC + "500語の文。細い縦線は95%の幅", y=-.06)

    # ---- 図3：文の長さと、まねた語を外す照らし方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); L = out["by_length"]
    for key, col, mk, ls, mf, nm, dy in (("none", BLUE, "o", ":", "white", "まねなし（30個の語で照らす）", 3), ("without_borrowed_words", GREEN, "D", "--", GREEN, "まねた文を、まねた5個を外して照らす", -6.5), ("borrowed", BLUE, "o", "-", BLUE, "まねた文（30個の語で照らす）", -6.5)):
        v = [e[key]["self"] for e in L]; ax.plot(range(4), [b[0] for b in v], color=col, marker=mk, ls=ls, mfc=mf, lw=2, label=nm)
        for i, b in enumerate(v):
            ax.plot([i, i], b[1:], color=INK, lw=1.2); ax.text(i, b[0] + dy, show(b[0]), ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{n:,}語" for n in lengths]); ax.set_xlim(-.3, 3.3); ax.set_xlabel("文の長さ"); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("本人が選ばれる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("上位5語をまねた文は、2,000語に延ばしても本人が選ばれるのは6割に届かない")
    save(fig, "a3078_by_length.png", SRC + "細い縦線は95%の幅", y=-.05)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
