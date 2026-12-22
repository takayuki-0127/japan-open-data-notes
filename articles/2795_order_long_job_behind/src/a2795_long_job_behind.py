"""2795 1件の時間が平均5msで右に長いと、同じ相手の後ろに並ぶ件は、前の1件の長い処理で平均何ms待たされるのか？（順番を守る処理）

相手ごとに1列（同じ相手の前の件だけを待つ）で共通の場を流し、来たとき同じ相手の件が処理中だった件について、
その処理中の件が済むまでの残りを数える。あわせて、そういう件がどれだけあり、どの相手に集まり、
相手の偏りを変えると残り・当たる件の割合・待ちのどれが動くかを数える。
この場面は場面の乱数を使わない（279501〜279505 は場を作り直す種）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, LANES, save, make_field, fifo_lanes, lane_of, q_inv, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2795。場の乱数の種 2793）"
NO = 2795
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


GROUPS = (("いちばん多い相手", 0, 1), ("2〜10番目", 1, 10), ("11〜100番目", 10, 100), ("101〜1,000番目", 100, 1000))
SKEWS = (("偏りなし", None, 0.0), ("1割", 0.10, c.TAIL_S), ("2割（既定）", 0.20, c.TAIL_S), ("3割", 0.30, c.TAIL_S))


def in_service(t, key, start, end):
    """来たとき、同じ相手で処理中の件の番号（始めが来た時刻以前の最後の件で、まだ済んでいないもの）。なければ −1"""
    n = len(t); o = np.lexsort((np.arange(n), key)); ks = key[o]
    cut = np.flatnonzero(ks[1:] != ks[:-1]) + 1
    who = np.full(n, -1, dtype=np.int64)
    for g in np.split(o, cut):
        j = np.searchsorted(start[g], t[g], side="right") - 1
        ok = j >= 0; j2 = np.where(ok, j, 0)
        busy = ok & (end[g[j2]] > t[g]) & (g[j2] != g)
        who[g[busy]] = g[j2[busy]]
    return who


def measure(t, S, key):
    P = fifo_lanes(t, S, key)
    who = in_service(t, key, P["start"], P["end"])
    b = who >= 0
    resid = P["end"][who[b]] - t[b]
    return P["wait"], b, resid, S[who[b]]


def expected(F, es2=ES2):
    """式：当たる割合＝Σ p×使われている割合、全件の平均の待ち＝Σ p×待ちの式"""
    lam = F["rate"] / 1000 * F["p"]
    return 100 * float((F["p"] * lam * c.S_MEAN).sum()), float((F["p"] * wait_formula(lam, es2)).sum())


def summary(F, S=None, es2=ES2):
    S = F["S"] if S is None else S
    w, b, r, s = measure(F["t"], S, F["key"])
    hot = F["rank"] == 0
    fb, fw = expected(F, es2)
    return {"n_busy": int(b.sum()), "busy_pct": 100 * b.mean(), "busy_formula_pct": fb, "resid_mean": r.mean(), "resid_formula": es2 / (2 * c.S_MEAN),
            "inservice_len_mean": s.mean(), "queue_ahead_mean": (w[b] - r).mean(), "wait_busy_mean": w[b].mean(), "wait_all": w.mean(), "wait_formula": fw,
            "hot_key_of_busy_pct": 100 * hot[b].mean()}


def main():
    t0 = time.time()
    out = {"field_check": check()}
    F = make_field(); t, S, key, rank = F["t"], F["S"], F["key"], F["rank"]
    w, b, r, s = measure(t, S, key)
    assert np.array_equal(b, w > 0)
    n = len(t); rb = rank[b]; q = w[b] - r
    d = {"messages": n, **summary(F)}
    d.update({"naive_half_mean": c.S_MEAN / 2, "resid_over_naive": r.mean() / (c.S_MEAN / 2), "inservice_formula": ES2 / c.S_MEAN,
              "resid_p50": q_inv(r, 0.5), "resid_p90": q_inv(r, 0.9), "resid_p99": q_inv(r, 0.99), "resid_over5_pct": 100 * np.mean(r > 5),
              "no_queue_ahead_pct": 100 * np.mean(q < 1e-6)})
    out["main"] = rr(d)
    # 当たった処理中の件の長さ
    edges = [0, 2.5, 5, 10, 20, 50, np.inf]; names = ["2.5ms未満", "2.5〜5ms", "5〜10ms", "10〜20ms", "20〜50ms", "50ms以上"]
    a0 = np.histogram(S, edges)[0]; a1 = np.histogram(s, edges)[0]; a2 = np.histogram(s, edges, weights=r)[0]
    out["by_length"] = [rr({"length": names[i], "all_messages_pct": 100 * a0[i] / n, "inservice_pct": 100 * a1[i] / len(s), "resid_total_pct": 100 * a2[i] / r.sum(), "resid_mean": a2[i] / a1[i]}) for i in range(6)]
    out["ge10ms"] = rr({"all_messages_pct": 100 * np.mean(S >= 10), "inservice_pct": 100 * np.mean(s >= 10), "resid_total_pct": 100 * r[s >= 10].sum() / r.sum()})
    wcsv(DATA / "by_length.csv", out["by_length"])
    # 相手の多い順の組ごと
    rows = []
    for name, lo, hi in GROUPS:
        m = (rank >= lo) & (rank < hi); mb = (rb >= lo) & (rb < hi); p = F["p"][lo:hi]
        rows.append(rr({"group": name, "keys": hi - lo, "messages_pct": 100 * m.mean(), "n_busy": int(mb.sum()), "busy_pct": 100 * mb.sum() / m.sum(),
                        "busy_formula_pct": 100 * float((p * p * 0.6 * c.S_MEAN).sum() / p.sum()), "of_busy_pct": 100 * mb.mean(), "resid_mean": r[mb].mean(),
                        "queue_ahead_mean": q[mb].mean(), "wait_busy_mean": w[b][mb].mean(), "wait_all": w[m].mean(), "wait_total_pct": 100 * w[m].sum() / w.sum()}))
    out["by_group"] = rows; wcsv(RES / "by_group.csv", rows)
    # 相手の偏り
    sk = []
    for name, top, tail in SKEWS:
        G = F if top == 0.20 else make_field(top=top, s=tail)
        sk.append(rr({"variant": name, "top_share_pct": 100 * float(G["p"][0]), **summary(G)}))
    x0, x1, x3 = sk[0], sk[1], sk[3]
    out["by_skew"] = sk; wcsv(RES / "by_skew.csv", sk)
    out["skew_range"] = rr({"resid_min": min(x["resid_mean"] for x in sk), "resid_max": max(x["resid_mean"] for x in sk),
                            "busy_ratio_30_vs_10": x3["busy_pct"] / x1["busy_pct"], "wait_all_ratio_30_vs_10": x3["wait_all"] / x1["wait_all"],
                            "wait_busy_ratio_30_vs_10": x3["wait_busy_mean"] / x1["wait_busy_mean"], "n_busy_no_skew": x0["n_busy"]})
    # 山の幅・そろえた時間
    sg = []
    z = (np.log(S) - c.S_MU) / c.S_SIG
    for sig in (0.0, 0.5, 1.0, 1.5):
        S2 = S if sig == 1.0 else (np.full_like(S, c.S_MEAN) if sig == 0 else c.S_draw(z, sig=sig))
        sg.append(rr({"width": sig, "S_mean": S2.mean(), **summary(F, S2, c.S_MEAN ** 2 * float(np.exp(sig ** 2)))}))
    out["by_width"] = sg; wcsv(RES / "by_width.csv", sg)
    re = [rr({"variant": f"作り直し{k}", **summary(make_field(seed=NO * 100 + k))}) for k in range(1, 6)]
    out["refield"] = re; wcsv(RES / "refield.csv", re)
    with open(RES / "a2795_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1 どの相手に集まるか
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = np.arange(4)
    for k, (key_, lab, col) in enumerate((("messages_pct", "全件に占める割合", LIGHT), ("of_busy_pct", "処理中に来た件に占める割合", ORANGE), ("wait_total_pct", "待ちの合計に占める割合", BLUE))):
        v = [a[key_] for a in rows]; ax.bar(x + (k - 1) * 0.27, v, 0.27, color=col, label=lab)
        for i in x:
            ax.text(i + (k - 1) * 0.27, v[i] + 1.2, f2(v[i], 1), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([a["group"] for a in rows]); ax.set_xlabel("相手（件数の多い順）"); ax.set_ylabel("割合（%）"); ax.set_ylim(0, 112); ax.legend(frameon=False, fontsize=9)
    ax.set_title("処理中に来る件は、いちばん多い相手に集まる")
    save(fig, "a2795_by_group.png", SRC)
    # 図2 相手の偏り
    fig, axes = plt.subplots(1, 3, figsize=(11, 4)); lab = [a["variant"] for a in sk]
    for ax, key_, tt, col in zip(axes, ("resid_mean", "busy_pct", "wait_all"), ("処理中の件の残りの平均（ms）", "処理中に来た件の割合（%）", "全件の平均の待ち（ms）"), (GRAY, ORANGE, BLUE)):
        v = [a[key_] for a in sk]; ax.bar(x, v, color=col, width=0.6)
        for i in x:
            ax.text(i, v[i] + max(v) * 0.02, f2(v[i]), ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(["なし", "1割", "2割", "3割"]); ax.set_ylim(0, max(v) * 1.15); ax.set_title(tt, fontsize=11); ax.set_xlabel("いちばん多い相手の件の割合")
    fig.suptitle("偏りを変えても残りはほぼ同じ、動くのは当たる件の割合と待ち", fontsize=13); fig.tight_layout()
    save(fig, "a2795_by_skew.png", SRC + "。「なし」は1,000の相手が同じ割合")
    # 図3 長さ
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); y = np.arange(6)
    for k, (key_, lb, col) in enumerate((("all_messages_pct", "全件", LIGHT), ("inservice_pct", "来たとき処理中だった件", ORANGE), ("resid_total_pct", "残りの合計", BLUE))):
        v = [a[key_] for a in out["by_length"]]; ax.bar(y + (k - 1) * 0.27, v, 0.27, color=col, label=lb)
        for i in y:
            ax.text(i + (k - 1) * 0.27, v[i] + 0.7, f2(v[i], 1), ha="center", fontsize=8)
    ax.set_xticks(y); ax.set_xticklabels(names); ax.set_xlabel("1件の時間"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9); ax.set_ylim(0, 60)
    ax.set_title("長い件は数が少なくても、処理中に来られやすい")
    save(fig, "a2795_by_length.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
