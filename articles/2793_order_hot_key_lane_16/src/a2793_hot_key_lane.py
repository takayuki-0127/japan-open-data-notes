"""2793 相手が1,000で件数の2割が1つの相手に集まると、列を16にしても、その相手の列の待ちは平均の何倍なのか？（順番を守る処理）

共通の場（1秒600件・1時間・相手1,000・16列）で、いちばん多い相手の入る列（列14）の平均の待ちを、
全件の平均・ほかの15列の平均と比べ、列ごとの待ちの式とも比べる。同じ列に入った軽い相手の待ちも数える。
この場面は場面の乱数を使わない（279301〜279305 は場を作り直す種）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, LANES, save, make_field, fifo_lanes, lane_of, q_inv, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2793。場の乱数の種 2793）"
NO = 2793
ES2 = c.S_MEAN ** 2 * float(np.exp(c.S_SIG ** 2))        # 1件の時間の2乗の平均（式）67.957


def rr(d, nd=4):
    return {k: (c.round_half_up(v, nd) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, np.integer) else v)) for k, v in d.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def check():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def wait_formula(lam, es2=ES2):
    """来方がでたらめなときの待ちの式：λ×(2乗の平均)÷(2×(1−使われている割合))。lam は1msあたりの件数"""
    lam = np.asarray(lam, float)
    return lam * es2 / (2 * (1 - lam * c.S_MEAN))


def f2(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁"""
    return f"{c.round_half_up(v, nd):.{nd}f}"


def one(F, L=LANES):
    """いちばん多い相手の列・全件・ほかの列の平均の待ちと、式の値"""
    ln = lane_of(F["key"], L); hot = int(lane_of(F["ids"][0], L))
    w = fifo_lanes(F["t"], F["S"], ln)["wait"]
    m = ln == hot; light = m & (F["rank"] != 0)
    share = np.bincount(lane_of(F["ids"], L), weights=F["p"], minlength=L)
    lam = F["rate"] / 1000 * share
    W = wait_formula(lam)
    fa = float((share * W).sum())
    d = {"lanes": L, "hot_lane": hot, "keys_in_hot_lane": int((lane_of(F["ids"], L) == hot).sum()),
         "hot_lane_share_pct": 100 * m.mean(), "util_hot": F["S"][m].sum() / (F["seconds"] * 1000),
         "wait_hot_lane": w[m].mean(), "wait_all": w.mean(), "wait_other_lanes": w[~m].mean(),
         "ratio_vs_all": w[m].mean() / w.mean(), "ratio_vs_other": w[m].mean() / w[~m].mean(),
         "wait_hot_key": w[F["rank"] == 0].mean(), "wait_light_in_hot_lane": w[light].mean(), "n_light_in_hot_lane": int(light.sum()),
         "formula_hot_lane": float(W[hot]), "formula_all": fa, "formula_ratio": float(W[hot] / fa)}
    return d, w, ln, W, share


def main():
    t0 = time.time()
    out = {"field_check": check()}
    F = make_field()
    d, w, ln, W, share = one(F)
    hot = d["hot_lane"]; rank = F["rank"]; m = ln == hot
    d.update({"p99_hot_lane": q_inv(w[m], 0.99), "p99_other": q_inv(w[~m], 0.99), "median_hot_lane": q_inv(w[m], 0.5), "median_other": q_inv(w[~m], 0.5),
              "waited_hot_lane_pct": 100 * np.mean(w[m] > 0), "waited_other_pct": 100 * np.mean(w[~m] > 0),
              "light_hot_vs_other_ratio": d["wait_light_in_hot_lane"] / d["wait_other_lanes"]})
    out["main"] = rr(d)
    # 列ごと
    cnt = np.bincount(ln, minlength=LANES); sw = np.bincount(ln, weights=w, minlength=LANES); sS = np.bincount(ln, weights=F["S"], minlength=LANES)
    keys = np.bincount(lane_of(F["ids"]), minlength=LANES)
    lanes = [rr({"lane": i, "keys": keys[i], "messages": cnt[i], "share_pct": 100 * cnt[i] / cnt.sum(), "util": sS[i] / 3.6e6,
                 "wait_mean": sw[i] / cnt[i], "wait_formula": float(W[i])}) for i in range(LANES)]
    out["by_lane"] = lanes; wcsv(DATA / "by_lane.csv", lanes)
    # 相手ごとの平均の待ち
    n = F["n_keys"]; kc = np.bincount(rank, minlength=n); km = np.bincount(rank, weights=w, minlength=n) / kc
    kl = lane_of(F["ids"]); inhot = (kl == hot) & (np.arange(n) > 0); oth = kl != hot
    out["by_key"] = rr({"light_keys_in_hot_lane": int(inhot.sum()), "light_hot_key_mean_min": km[inhot].min(), "light_hot_key_mean_max": km[inhot].max(),
                        "light_hot_key_count_min": int(kc[inhot].min()), "light_hot_key_count_max": int(kc[inhot].max()),
                        "keys_other_lanes": int(oth.sum()), "other_key_mean_min": km[oth].min(), "other_key_mean_max": km[oth].max(),
                        "other_keys_over_light_min": int((km[oth] >= km[inhot].min()).sum())})
    wcsv(DATA / "by_key.csv", [rr({"rank": r, "lane": int(kl[r]), "messages": int(kc[r]), "wait_mean": km[r]}) for r in range(n)])
    # 確かめ
    rob = [{"variant": "16列・2割（主な値）", **out["main"]}]
    keep = ["lanes", "hot_lane", "keys_in_hot_lane", "hot_lane_share_pct", "util_hot", "wait_hot_lane", "wait_all",
            "wait_other_lanes", "ratio_vs_all", "ratio_vs_other", "wait_light_in_hot_lane", "formula_hot_lane", "formula_all", "formula_ratio"]
    for L in (8, 32):
        rob.append({"variant": f"{L}列・2割", **rr(one(F, L)[0])})
    for top in (0.1, 0.3):
        rob.append({"variant": f"16列・{int(top * 10)}割", **rr(one(make_field(top=top))[0])})
    rob = [{"variant": x["variant"], **{k: x[k] for k in keep}} for x in rob]
    re = []
    for k in range(1, 6):
        x = rr(one(make_field(seed=NO * 100 + k))[0]); re.append({"variant": f"作り直し{k}", **{q: x[q] for q in keep}})
    out["robust"] = rob; out["refield"] = re
    wcsv(RES / "robust.csv", rob + re)
    with open(RES / "a2793_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1 列ごとの待ち
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(LANES); v = [a["wait_mean"] for a in lanes]
    ax.bar(x, v, color=[ORANGE if i == hot else LIGHT for i in x], width=0.65, label="数えた平均の待ち")
    ax.plot(x, [a["wait_formula"] for a in lanes], "o", color=INK, ms=4.5, label="来方がでたらめなときの待ちの式")
    for i in x:
        ax.text(i, max(v[i], lanes[i]["wait_formula"]) + 0.35, f2(v[i]), ha="center", fontsize=8.5)
    ax.axhline(out["main"]["wait_all"], color=GRAY, ls="--", lw=1)
    ax.text(0.0, out["main"]["wait_all"] + 0.3, f"全件の平均 {f2(out['main']['wait_all'])}ms", fontsize=9, color=GRAY)
    ax.set_xticks(x); ax.set_xlabel("列の番号（相手の印を16で割った余り）"); ax.set_ylabel("平均の待ち（ms）"); ax.set_ylim(0, max(v) * 1.15)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.95)); ax.set_title("いちばん多い相手の入った列14だけ、待ちが突き出る")
    save(fig, "a2793_by_lane.png", SRC)
    # 図2 相手ごと
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(kc[oth], km[oth], "o", ms=3.5, color=BLUE, alpha=0.5, label=f"ほかの15列の相手（{oth.sum()}）")
    ax.plot(kc[inhot], km[inhot], "o", ms=5, color=ORANGE, label=f"列14に入った軽い相手（{inhot.sum()}）")
    ax.plot(kc[0], km[0], "D", ms=8, color=INK, label="いちばん多い相手")
    ax.set_xscale("log"); ax.set_ylim(0, None); ax.set_xlabel("その相手の1時間の件数（目盛りは10倍ごと）"); ax.set_ylabel("その相手の平均の待ち（ms）")
    ax.legend(frameon=False, fontsize=9, loc="center right"); ax.set_title("列14の軽い相手は、件数が少なくても長く待つ")
    save(fig, "a2793_by_key.png", SRC)
    # 図3 確かめ
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    al = rob + re; y = np.arange(len(al))[::-1]
    ax.barh(y, [a["ratio_vs_all"] for a in al], color=[ORANGE] + [LIGHT] * (len(al) - 1), height=0.6, label="数えた倍率")
    ax.plot([a["formula_ratio"] for a in al], y, "o", color=INK, ms=4.5, label="式の倍率")
    for yy, a in zip(y, al):
        ax.text(max(a["ratio_vs_all"], a["formula_ratio"]) + 0.08, yy, f"{f2(a['ratio_vs_all'], 3)}倍（全件 {f2(a['wait_all'])}ms）", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([a["variant"] for a in al], fontsize=9); ax.set_xlim(0, max(a["ratio_vs_all"] for a in al) * 1.45)
    ax.set_xlabel("いちばん多い相手の列の平均の待ち ÷ 全件の平均の待ち"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("置き方を変えたときの倍率")
    save(fig, "a2793_robust.png", "出典：作成者が置いた架空のデータ（記事2793。場の乱数の種 2793、作り直しは 279301〜279305）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
