"""2802 相手ごとでなく件ごとに空いた列へ回すと、同じ相手の2件（受付と取り消し）が逆の順で終わる割合は、2件の間隔が10msのとき何%なのか？（順番を守る処理）

企画167の共通の場（場の種2793）の件に、同じ相手の2件の組を間隔5通り×20,000組足し、16本の流し手が
空いたらすぐ来た順に取る形（相手の順番は守らない）で1回流す。組の乱数は種2802。
確かめの作り直しは、場も組も種 280201〜280205。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(x, n)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x[k] is None else str(x[k]) for k in ks) + "\n")


def start():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out, name):
    with open(c.RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2802）"
GAPS = (1.0, 5.0, 10.0, 20.0, 50.0)
NP = 20_000


def add_pairs(F, seed):
    """場に組を足して来た順に並べる。tag は 場の件＝-1、組の件＝(間隔の番号×2＋0/1)×NP＋組の番号"""
    rng = np.random.default_rng(seed)
    T1 = rng.uniform(60_000, 3_540_000, (len(GAPS), NP))
    Z = rng.standard_normal((len(GAPS), NP, 2))
    tt, SS, tag = [F["t"]], [F["S"]], [np.full(len(F["t"]), -1, dtype=np.int64)]
    for a, d in enumerate(GAPS):
        for b in (0, 1):
            tt.append(T1[a] + b * d); SS.append(c.S_draw(Z[a, :, b])); tag.append((a * 2 + b) * NP + np.arange(NP))
    tt, SS, tag = np.concatenate(tt), np.concatenate(SS), np.concatenate(tag)
    od = np.argsort(tt, kind="stable")
    return tt[od], SS[od], tag[od], Z


def pair_view(x, tag):
    """(間隔, 1件目/2件目, 組) の形に並べ直す"""
    y = np.empty(len(GAPS) * 2 * NP); m = tag >= 0
    y[tag[m]] = x[m]
    return y.reshape(len(GAPS), 2, NP)


def reversed_pct(P, tag):
    e = pair_view(P["end"], tag)
    return [R(100 * np.mean(e[a, 1] < e[a, 0])) for a in range(len(GAPS))]


def row(name, P, tag):
    r = {"variant": name}
    r.update({f"rev_pct_gap{int(d)}": v for d, v in zip(GAPS, reversed_pct(P, tag))})
    r["field_wait_mean_ms"] = R(P["wait"][tag < 0].mean()); r["field_waited_pct"] = R(100 * np.mean(P["wait"][tag < 0] > 0))
    return r


def main():
    t0 = time.time()
    out = start()
    F = c.make_field()
    tt, SS, tag, Z = add_pairs(F, 2802)
    P = c.sim_pool(tt, SS, 16)
    e = pair_view(P["end"], tag); w = pair_view(P["wait"], tag)
    zz = np.random.default_rng(2802).standard_normal((2, 1_000_000))
    dif = c.S_draw(zz[0]) - c.S_draw(zz[1]); del zz
    by = []
    for a, d in enumerate(GAPS):
        rev = e[a, 1] < e[a, 0]
        s1, s2 = c.S_draw(Z[a, :, 0]), c.S_draw(Z[a, :, 1])
        p = rev.mean()
        by.append({"gap_ms": int(d), "n_pairs": NP, "n_reversed": int(rev.sum()), "reversed_pct": R(100 * p),
                   "se_pct_point": R(100 * np.sqrt(p * (1 - p) / NP)),
                   "nowait_1M_pct": R(100 * np.mean(dif > d)),
                   "S1_minus_S2_gt_gap_pct": R(100 * np.mean(s1 - s2 > d)),
                   "pairs_waited_msgs": int((w[a] > 0).sum()),
                   "S1_mean_in_reversed_ms": R(s1[rev].mean()), "S2_mean_in_reversed_ms": R(s2[rev].mean()),
                   "S1_gt_gap_pct": R(100 * np.mean(s1 > d))})
    fm = tag < 0
    out["main"] = {"workers": 16, "n_field": int(fm.sum()), "n_pair_msgs": int((~fm).sum()), "by_gap": by,
                   "field_waited_n": int((P["wait"][fm] > 0).sum()), "utilization": R(SS.sum() / (16 * c.T_SEC * 1000))}
    e10 = e[2].copy()
    rob = [row("流し手16本（主な値）", P, tag)]
    del P, e, w
    for C in (8, 4):
        P = c.sim_pool(tt, SS, C); rob.append(row(f"流し手{C}本", P, tag)); del P
    P = c.sim_pool(tt, np.full_like(SS, c.S_MEAN), 16); rob.append(row("1件の時間を5msにそろえる（16本）", P, tag)); del P
    # 相手ごとの順番を守る：組の2件は場にない相手（組ごとに別の印）とする
    key = np.empty(len(tt), dtype=np.int64); key[fm] = F["key"]
    g = tag[~fm]; key[~fm] = c.ID_SPACE + (g // (2 * NP)) * NP + g % NP
    P = c.sim_pool(tt, SS, 16, key); rob.append(row("相手ごとの順番を守る（16本）", P, tag)); del P, key, F, tt, SS, tag, fm, g
    for k in range(1, 6):
        G = c.make_field(seed=280200 + k)
        a, b, tg, _ = add_pairs(G, 280200 + k); del G
        P = c.sim_pool(a, b, 16); rob.append(row(f"場と組を作り直す（種{280200 + k}）", P, tg)); del P, a, b, tg
    out["robust"] = rob
    dump(out, "a2802_main.json"); wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_gap.csv", by)
    s1, s2 = c.S_draw(Z[2, :, 0]), c.S_draw(Z[2, :, 1])
    rev = s1 - s2 > 10
    with open(c.DATA / "pairs_gap10.csv", "w", encoding="utf-8") as f:
        f.write("pair,S1_ms,S2_ms,end2_minus_end1_ms\n")
        for i in range(NP):
            f.write(f"{i + 1},{s1[i]:.4f},{s2[i]:.4f},{e10[1, i] - e10[0, i]:.4f}\n")

    # 図1：間隔ごとの割合
    fig, ax = plt.subplots(figsize=(8, 4.3)); x = np.arange(len(GAPS))
    v = [b["reversed_pct"] for b in by]
    ax.bar(x, v, color=[c.ORANGE if d == 10 else c.LIGHT for d in GAPS], width=0.6, label="数えた値（2万組ずつ）")
    ax.plot(x, [b["nowait_1M_pct"] for b in by], "o", color=c.INK, ms=5, label="待ちがないとしたときの値（時間の差だけ、100万組）")
    for i, a in enumerate(v):
        ax.text(i, max(a, by[i]["nowait_1M_pct"]) + 0.9, f"{a:.3f}%", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(d)}ms" for d in GAPS]); ax.set_xlabel("2件の来る間隔")
    ax.set_ylabel("逆の順で終わった組の割合（%）"); ax.set_ylim(0, max(v) * 1.15); ax.legend(frameon=False, fontsize=9)
    ax.set_title("間隔が短いほど、取り消しが受付より先に終わる組が多い")
    c.save(fig, "a2802_reversed_by_gap.png", SRC)

    # 図2：10msの組の2件の時間
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.scatter(s1[~rev], s2[~rev], s=3, color=c.LIGHT, lw=0, label="来た順で終わった組", rasterized=True)
    ax.scatter(s1[rev], s2[rev], s=4, color=c.ORANGE, lw=0, label="逆の順で終わった組", rasterized=True)
    lim = 60; ax.plot([10, lim], [0, lim - 10], color=c.INK, lw=1)
    ax.text(45, 36.5, "1件目の時間−\n2件目の時間＝10ms", fontsize=9, ha="right", va="bottom")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xlabel("1件目（受付）の時間（ms）"); ax.set_ylabel("2件目（取り消し）の時間（ms）")
    ax.legend(frameon=False, fontsize=9, markerscale=4, loc="upper right"); ax.set_title("間隔10ms：1件目が10msを超えて長い組だけが逆になる")
    nout = int(((s1 > lim) | (s2 > lim)).sum())
    c.save(fig, "a2802_pair_times_gap10.png", SRC + f"。60msを超える{nout}組は図の外")
    out["main"]["fig2_outside_n"] = nout; dump(out, "a2802_main.json")

    # 図3：流し手の数
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for r, col, mk in zip(rob[:3], (c.ORANGE, c.GREEN, c.BLUE), "os^"):
        y = [r[f"rev_pct_gap{int(d)}"] for d in GAPS]
        ax.plot(x, y, marker=mk, color=col, label=r["variant"].replace("（主な値）", "") + f"（場の件の平均の待ち {r['field_wait_mean_ms']:g}ms）")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(d)}ms" for d in GAPS]); ax.set_xlabel("2件の来る間隔"); ax.set_ylim(0, None)
    ax.set_ylabel("逆の順で終わった組の割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("流し手を4本に減らすと、逆の順は少し減る")
    c.save(fig, "a2802_workers.png", SRC)
    print(json.dumps({k: out[k] for k in ("main", "robust")}, ensure_ascii=False, indent=0)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
