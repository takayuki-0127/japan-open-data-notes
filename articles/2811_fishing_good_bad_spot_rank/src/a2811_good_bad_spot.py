"""2811 良い場所と悪い場所で釣れる速さが1.5倍違うと、場所の割り当てで順位は何位動き、腕前の差の何倍なのか？（釣り大会の重さ）

企画168の共通の場（場の種2805）で、奇数の番号を良い場所（1.2倍）・偶数の番号を悪い場所（0.8倍）に置いた割り当てと、
その逆の割り当てを、同じ乱数で流す。同じ人の順位が場所で動く分を、腕前の上半分と下半分の平均の順位の差で割る。
場面の乱数は使わない。場の作り直しは種 281101〜281103。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(x, n)
SE = lambda x: R(np.std(x, ddof=1) / np.sqrt(len(x)))     # 平均の標準誤差
KEYS = ("total", "max", "count", "top5")
JP = {"total": "合計", "max": "1匹の最大", "count": "匹数", "top5": "重い順5匹の合計"}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x.get(k) is None else str(x[k]) for k in ks) + "\n")


def start():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out, name):
    with open(c.RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


SRC = "出典：作成者が置いた架空のデータ（記事2811）"
ODD = np.arange(100) % 2 == 0      # A001・A003…（奇数の番号）


def two_ways(f, good, bad):
    """割り当て①（奇数が良い場所）と②（その逆）"""
    return (c.scores(c.catch(f, mult=np.where(ODD, good, bad))), c.scores(c.catch(f, mult=np.where(ODD, bad, good))))


def ranks(A, B, q):
    """良い場所のときの順位と、悪い場所のときの順位（大会, 選手）"""
    a, b = c.rank_avg(A[q]), c.rank_avg(B[q])
    return np.where(ODD, a, b), np.where(ODD, b, a)


def one(f, A, B, q, good, bad, name):
    sk = f["skill"]; o = np.argsort(-sk); up, lo = o[:50], o[50:]
    g, b = ranks(A, B, q); m = (g + b) / 2
    pl = (b - g).mean(1); hv = m[:, lo].mean(1) - m[:, up].mean(1)
    return {"variant": name, "place": R(pl.mean()), "place_se": SE(pl), "skill_halves": R(hv.mean()), "skill_se": SE(hv),
            "ratio": R(pl.mean() / hv.mean()), "log_ratio_guide": R(np.log(good / bad) / np.log(sk[up].mean() / sk[lo].mean()))}


def main():
    t0 = time.time(); out = start()
    f = c.make_field(); sk = f["skill"]; o = np.argsort(-sk)
    A, B = two_ways(f, 1.2, 0.8); g, b = ranks(A, B, "total"); mid = (g + b) / 2; d = b - g
    m = one(f, A, B, "total", 1.2, 0.8, ""); del m["variant"]
    ta, tb = c.top_k(A["total"]), c.top_k(B["total"])
    m.update({"rank_good": R(g.mean()), "rank_bad": R(b.mean()), "skill_mean_top_half": R(sk[o[:50]].mean()), "skill_mean_bottom_half": R(sk[o[50:]].mean()),
              "skill_ratio_halves": R(sk[o[:50]].mean() / sk[o[50:]].mean()), "median_move": R(np.median(d), 1), "q10_move": R(c.q_inv(d, .1), 1), "q90_move": R(c.q_inv(d, .9), 1), "worse_in_bad_pct": R((d > 0).mean() * 100),
              "good_place_in_top10": R(((ta[:, ODD].sum(1) + tb[:, ~ODD].sum(1)) / 2).mean()),
              "skill_top10_vs_bottom10": R(mid[:, o[90:]].mean() - mid[:, o[:10]].mean()), "skill_best_vs_worst": R(mid[:, o[99]].mean() - mid[:, o[0]].mean()),
              "agree_same_place_pct": R(c.agree_pct(c.scores(c.catch(f))["total"], sk).mean()),
              "agree_two_places_pct": R((c.agree_pct(A["total"], sk).mean() + c.agree_pct(B["total"], sk).mean()) / 2)})
    m["ratio_to_top10_vs_bottom10"] = R(d.mean() / (mid[:, o[90:]].mean() - mid[:, o[:10]].mean()))
    m["ratio_to_best_vs_worst"] = R(d.mean() / (mid[:, o[99]].mean() - mid[:, o[0]].mean()))
    out["main"] = m
    gr = [{"skill_group": i + 1, "skill_mean": R(sk[o[i * 10:i * 10 + 10]].mean()), "rank_good": R(g[:, o[i * 10:i * 10 + 10]].mean()), "rank_bad": R(b[:, o[i * 10:i * 10 + 10]].mean()),
           "move": R(d[:, o[i * 10:i * 10 + 10]].mean())} for i in range(10)]
    out["by_skill"] = gr
    meas = [one(f, A, B, q, 1.2, 0.8, f"{JP[q]}で並べる") for q in KEYS]
    out["by_measure"] = meas
    rob = [one(f, A, B, "total", 1.2, 0.8, "1.5倍（主な値）")]
    for good, bad, nm in ((12 / 11, 10 / 11, "1.2倍"), (4 / 3, 2 / 3, "2倍")):
        rob.append(one(f, *two_ways(f, good, bad), "total", good, bad, nm))
    for i in range(1, 4):
        h = c.make_field(seed=281100 + i); rob.append(one(h, *two_ways(h, 1.2, 0.8), "total", 1.2, 0.8, f"場を作り直す（種{281100 + i}）"))
    out["robust"] = rob
    dump(out, "a2811_main.json"); wcsv(c.RES / "by_measure.csv", meas); wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_skill.csv", gr)
    wcsv(c.DATA / "by_angler.csv", [{"angler": f"A{i + 1:03d}", "skill": R(sk[i]), "rank_good": R(g[:, i].mean()), "rank_bad": R(b[:, i].mean())} for i in range(100)])

    # 図1：腕前と、場所ごとの平均の順位
    fig, ax = plt.subplots(figsize=(8, 4.7))
    ax.plot(sk[o], g.mean(0)[o], "o", ms=4, color=c.BLUE, label="良い場所（1.2倍）のとき"); ax.plot(sk[o], b.mean(0)[o], "o", ms=4, color=c.ORANGE, label="悪い場所（0.8倍）のとき")
    ax.set_ylim(100, 1); ax.set_yticks([1, 20, 40, 60, 80, 100]); ax.set_xlabel("腕前（1.0が平均）"); ax.set_ylabel("合計で並べた順位の平均（上が1位）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title(f"同じ腕前でも、場所が違うと平均{m['place']:.4f}位離れる")
    c.save(fig, "a2811_rank_by_skill.png", SRC + "。点は1人ずつ、1,000大会の平均")

    # 図2：場所で動く分と、腕前の差
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3); rs = [rob[1], rob[0], rob[2]]
    ax.bar(x - 0.2, [r["place"] for r in rs], width=0.38, color=c.ORANGE, label="場所で動く順位"); ax.bar(x + 0.2, [r["skill_halves"] for r in rs], width=0.38, color=c.BLUE, label="腕前の上半分と下半分の順位の差")
    for i, r in enumerate(rs):
        ax.text(i - 0.2, r["place"] + 0.5, f"{r['place']:.4f}", ha="center", fontsize=9.5); ax.text(i + 0.2, r["skill_halves"] + 0.5, f"{r['skill_halves']:.4f}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"場所の差 {n}\n（腕前の差の{r['ratio']:.4f}倍）" for n, r in zip(("1.2倍", "1.5倍", "2倍"), rs)]); ax.set_ylabel("順位の差（位）"); ax.set_ylim(0, 38)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("場所の差が大きいほど、場所で動く順位は大きくなる"); c.save(fig, "a2811_place_vs_skill.png", SRC + f"。上位10人と下位10人の差と比べると、1.5倍の場所の分は{m['ratio_to_top10_vs_bottom10']:.4f}倍")

    # 図3：物差しごと
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(4)
    ax.bar(x - 0.2, [r["place"] for r in meas], width=0.38, color=c.ORANGE, label="場所で動く順位"); ax.bar(x + 0.2, [r["skill_halves"] for r in meas], width=0.38, color=c.BLUE, label="腕前の上半分と下半分の順位の差")
    for i, r in enumerate(meas):
        ax.text(i - 0.2, r["place"] + 0.4, f"{r['place']:.4f}", ha="center", fontsize=9); ax.text(i + 0.2, r["skill_halves"] + 0.4, f"{r['skill_halves']:.4f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{JP[q]}\n（{r['ratio']:.4f}倍）" for q, r in zip(KEYS, meas)]); ax.set_ylabel("順位の差（位）"); ax.set_ylim(0, 31)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2); ax.set_title("動く順位は物差しで変わるが、腕前の差との比はほぼ同じ"); c.save(fig, "a2811_by_measure.png", SRC)
    print(json.dumps({a: b for a, b in out.items() if a != "field_check"}, ensure_ascii=False)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
