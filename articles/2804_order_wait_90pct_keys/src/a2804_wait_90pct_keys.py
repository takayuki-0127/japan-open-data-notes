"""2804 待ちの合計が同じでも列を相手ごとにすると待ちが一部の相手に集まるのはなぜで、待ちの合計の9割を負う相手は全体の何%なのか？（順番を守る処理）

企画167の共通の場（場の種2793）を、相手の印で列を決める16列で流し、相手ごとの待ちの合計を大きい順に足して
9割に届くまでの相手を数える。同じ待ちの合計を件数の割合どおりに配ったときと比べる。
場面の乱数は使わない。確かめの場の作り直しは種 280401〜280405。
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

SRC = "出典：作成者が置いた架空のデータ（記事2804）"


def n_for(x, q=0.9):
    """大きい順に足して合計の q に初めて届くまでの相手の数"""
    y = np.sort(np.asarray(x, float))[::-1]
    return int(np.searchsorted(np.cumsum(y) / y.sum(), q, side="left")) + 1


def one(F, lane, name):
    n = F["n_keys"]
    w = c.fifo_lanes(F["t"], F["S"], lane)["wait"]
    cnt = np.bincount(F["rank"], minlength=n); s = np.bincount(F["rank"], weights=w, minlength=n)
    k, kc = n_for(s), n_for(cnt)
    r = {"variant": name, "keys90_wait": k, "keys90_wait_pct": R(100 * k / n), "keys90_count": kc,
         "keys90_count_pct": R(100 * kc / n), "top_key_count_pct": R(100 * cnt[0] / cnt.sum()),
         "top_key_wait_pct": R(100 * s[0] / s.sum()), "wait_total_s": R(s.sum() / 1000), "wait_mean_ms": R(w.mean())}
    return r, w, cnt, s


def main():
    t0 = time.time()
    out = start()
    F = c.make_field(); n = F["n_keys"]
    ln = c.lane_of(F["key"]); lk = c.lane_of(F["ids"]); hot = int(lk[0]); hk = lk == hot
    m, w, cnt, s = one(F, ln, "16列（主な値）"); rob = [dict(m)]
    del m["variant"]
    o = np.argsort(-s, kind="stable"); top = o[:m["keys90_wait"]]
    ot = np.ones(n, bool); ot[0] = False
    light = hk & ot
    sh = lambda x, mask: R(100 * x[mask].sum() / x.sum())
    m.update({"hot_lane": hot, "n_keys_hot_lane": int(hk.sum()), "keys90_in_hot_lane": int(hk[top].sum()),
              "hot_lane_count_pct": sh(cnt, hk), "hot_lane_wait_pct": sh(s, hk),
              "light_in_hot_n": int(light.sum()), "light_in_hot_count_pct": sh(cnt, light), "light_in_hot_wait_pct": sh(s, light),
              "other_lanes_count_pct": sh(cnt, ~hk), "other_lanes_wait_pct": sh(s, ~hk),
              "top_key_wait_mean_ms": R(s[0] / cnt[0]), "light_in_hot_wait_mean_ms": R(s[light].sum() / cnt[light].sum()),
              "other_lanes_wait_mean_ms": R(s[~hk].sum() / cnt[~hk].sum()),
              "light_in_hot_keymean_min_ms": R((s / cnt)[light].min()), "light_in_hot_keymean_max_ms": R((s / cnt)[light].max()),
              "other_lanes_keymean_max_ms": R((s / cnt)[~hk].max()),
              "keys50_wait": n_for(s, 0.5), "keys80_wait": n_for(s, 0.8)})
    # いちばん多い相手を除いて数える
    k2, kc2 = n_for(s[1:]), n_for(cnt[1:])
    m.update({"without_top_keys90_wait": k2, "without_top_keys90_wait_pct": R(100 * k2 / (n - 1)),
              "without_top_keys90_count": kc2, "without_top_keys90_count_pct": R(100 * kc2 / (n - 1))})
    out["main"] = m
    lanes = [{"lane": j, "n_keys": int((lk == j).sum()), "count_pct": sh(cnt, lk == j), "wait_pct": sh(s, lk == j),
              "wait_mean_ms": R(s[lk == j].sum() / cnt[lk == j].sum()), "keys_in_90": int((lk[top] == j).sum())} for j in range(c.LANES)]
    out["by_lane"] = lanes
    with open(c.DATA / "key_wait_total.csv", "w", encoding="utf-8") as f:
        f.write("rank_by_count,lane,n_msgs,wait_total_ms\n")
        for r in range(n):
            f.write(f"{r + 1},{lk[r]},{cnt[r]},{R(s[r])}\n")

    pk, _, _, s1 = one(F, F["key"], "相手ごとに1列"); rob.append(pk)
    for L in (8, 32):
        rob.append(one(F, c.lane_of(F["key"], L), f"{L}列")[0])
    del F, w
    G = c.make_field(n_keys=100_000); rob.append(one(G, c.lane_of(G["key"]), "相手100,000")[0])
    G = c.make_field(top=None, s=0.0); rob.append(one(G, c.lane_of(G["key"]), "件数の偏りなし（どの相手も同じ割合）")[0])
    for k in range(1, 6):
        G = c.make_field(seed=280400 + k)
        r, _, _, sx = one(G, c.lane_of(G["key"]), f"場を作り直す（種{280400 + k}）")
        rob.append(r); l2 = c.lane_of(G["ids"]); tp = np.argsort(-sx, kind="stable")[:r["keys90_wait"]]
        out.setdefault("reseed_hot_lane", []).append({"seed": 280400 + k, "n_keys_hot_lane": int((l2 == l2[0]).sum()),
                                                     "keys90_in_hot_lane": int((l2[tp] == l2[0]).sum()),
                                                     "hot_lane_count_pct": R(100 * np.mean(c.lane_of(G["key"]) == l2[0])), "hot_lane_wait_pct": R(100 * sx[l2 == l2[0]].sum() / sx.sum())})
        del G
    out["robust"] = rob
    dump(out, "a2804_main.json"); wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_lane.csv", lanes)

    # 図1：大きい順に足した割合
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(0, n + 1)
    cum = lambda v: np.r_[0, 100 * np.cumsum(np.sort(v.astype(float))[::-1]) / v.sum()]
    ax.plot(x, cum(s), color=c.ORANGE, lw=2, label="数えた待ちの合計（相手の印で決めた16列）")
    ax.plot(x, cum(cnt), color=c.BLUE, lw=2, label="同じ待ちの合計を件数の割合どおりに配ったとき")
    ax.axhline(90, color=c.GRAY, lw=1, ls="--")
    for k, col in ((m["keys90_wait"], c.ORANGE), (m["keys90_count"], c.BLUE)):
        ax.plot([k, k], [0, 90], color=col, lw=1, ls=":"); ax.plot(k, 90, "o", color=col, ms=6)
        ax.text(k + 8, 30, f"{k}の相手\n（{100 * k / n:.1f}%）", color=c.INK, fontsize=10)
    ax.set_xlim(0, n); ax.set_ylim(0, 103); ax.set_xlabel("負う待ちの多い順に足した相手の数（1,000のうち）"); ax.set_ylabel("待ちの合計に占める割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2); ax.set_title("待ちの合計の9割に届くまでの相手の数")
    c.save(fig, "a2804_cumulative.png", SRC, y=-0.07)

    # 図2：件数と待ちの合計
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(cnt[~hk], s[~hk] / 1000, s=8, color=c.BLUE, lw=0, label="ほかの15列の相手")
    ax.scatter(cnt[light], s[light] / 1000, s=14, color=c.ORANGE, lw=0, label=f"列{hot}のほかの{m['light_in_hot_n']}の相手")
    ax.scatter(cnt[:1], s[:1] / 1000, s=60, color=c.INK, marker="*", label="いちばん多い相手（列" + str(hot) + "）")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("その相手の件数（1時間、目盛りは10倍ごと）"); ax.set_ylabel("その相手の待ちの合計（秒、目盛りは10倍ごと）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("件数が同じくらいでも、混む列に入った相手は待ちを多く負う")
    c.save(fig, "a2804_count_vs_wait.png", SRC)

    # 図3：件数の割合と待ちの割合
    fig, ax = plt.subplots(figsize=(8, 3.8))
    a = [[m["top_key_count_pct"], m["light_in_hot_count_pct"], m["other_lanes_count_pct"]], [m["top_key_wait_pct"], m["light_in_hot_wait_pct"], m["other_lanes_wait_pct"]]]
    labs = ["いちばん多い相手", f"列{hot}のほかの{m['light_in_hot_n']}の相手", "ほかの15列の相手"]
    left = np.zeros(2)
    for i, col in enumerate((c.GRAY, c.ORANGE, c.LIGHT)):
        v = np.array([a[0][i], a[1][i]]); ax.barh([1, 0], v, left=left, color=col, height=0.5, label=labs[i])
        for y, q, l in zip([1, 0], v, left):
            ax.text(l + q / 2, y if q > 6 else y + 0.33, f"{q:.4f}%", ha="center", va="center", fontsize=9)
        left += v
    ax.set_yticks([1, 0]); ax.set_yticklabels(["件数", "待ちの合計"]); ax.set_xlim(0, 100.5); ax.set_ylim(-0.4, 1.5); ax.set_xlabel("割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    ax.set_title(f"件数2.9%の{m['light_in_hot_n']}の相手が、待ちの9.6%を負う")
    c.save(fig, "a2804_share.png", SRC, y=-0.12)
    print(json.dumps({k: out[k] for k in ("main", "robust", "by_lane", "reseed_hot_lane")}, ensure_ascii=False, indent=0)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
