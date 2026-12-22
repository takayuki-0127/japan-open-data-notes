"""2794 相手の数が20しかないとき、列を16から64に増やしても使われる列はいくつで、待ちはどれだけ縮むのか？（順番を守る処理）

共通の場の相手の数を20にして、列を16・20・32・64 と変え、件の入る列の数と全件の平均の待ちを数える。
相手ごとに1列のときの待ちとも比べる。印の選び方で使われる列の数がどれだけ振れるかは、印だけを10,000回選び直して数える（種2794）。
279401〜279405 は場を作り直す種。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, LANES, save, make_field, fifo_lanes, lane_of, q_inv, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2794。場の乱数の種 2793）"
NO = 2794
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


SIZES = (16, 20, 32, 64)


def used_formula(L, n):
    return L * (1 - (1 - 1 / L) ** n)


def one(F, L):
    rank = F["rank"]; n = F["n_keys"]
    ln = lane_of(F["key"], L)
    w = fifo_lanes(F["t"], F["S"], ln)["wait"]
    kl = lane_of(F["ids"], L); per = np.bincount(kl, minlength=L)
    alone = per[kl] == 1                              # 1人で1列を使う相手
    share = np.bincount(kl, weights=F["p"], minlength=L)
    W = wait_formula(F["rate"] / 1000 * share)
    return {"n_keys": n, "lanes": L, "used": len(np.unique(ln)), "used_formula": used_formula(L, n), "empty": L - len(np.unique(ln)),
            "lanes_with_2plus": int((per >= 2).sum()), "keys_alone": int(alone.sum()), "keys_sharing": int((~alone).sum()),
            "keys_with_hot": int(per[kl[0]] - 1), "max_lane_share_pct": 100 * np.bincount(ln).max() / len(ln),
            "wait_all": w.mean(), "wait_formula": float((share * W).sum()), "wait_hot_key": w[rank == 0].mean(), "wait_other_keys": w[rank != 0].mean(),
            "wait_msgs_sharing": w[~alone[rank]].mean() if (~alone).any() else 0.0, "wait_msgs_alone": w[alone[rank]].mean() if alone.any() else 0.0}, w


def main():
    t0 = time.time()
    out = {"field_check": check()}
    F = make_field(n_keys=20); rank = F["rank"]
    cnt = np.bincount(rank, minlength=20)
    rows, kw = [], {}
    for L in SIZES:
        d, w = one(F, L); rows.append(rr(d)); kw[L] = np.bincount(rank, weights=w, minlength=20) / cnt
    pk = fifo_lanes(F["t"], F["S"], F["key"])["wait"]
    kw["key"] = np.bincount(rank, weights=pk, minlength=20) / cnt
    a, b = rows[0], rows[-1]
    raw16, raw64 = (float((kw[L] * cnt).sum() / cnt.sum()) for L in (16, 64))
    oth = rank != 0
    out["by_lanes"] = rows
    out["main"] = rr({"messages": len(rank), "used_16": a["used"], "used_64": b["used"], "wait_16": raw16, "wait_64": raw64,
                      "shrink_pct": 100 * (1 - raw64 / raw16), "perkey_wait_all": pk.mean(), "perkey_wait_hot_key": pk[~oth].mean(), "perkey_wait_other_keys": pk[oth].mean(),
                      "shrink_16_to_perkey_pct": 100 * (1 - pk.mean() / raw16),
                      "shrink_other_keys_pct": 100 * (1 - (kw[64][1:] * cnt[1:]).sum() / (kw[16][1:] * cnt[1:]).sum()),
                      "hot_key_wait_total_share_16_pct": 100 * kw[16][0] * cnt[0] / (kw[16] * cnt).sum(), "hot_key_wait_total_share_64_pct": 100 * kw[64][0] * cnt[0] / (kw[64] * cnt).sum()})
    wcsv(RES / "by_lanes.csv", rows)
    keys = [rr({"rank": r, "id": int(F["ids"][r]), "messages": int(cnt[r]), **{f"lane_{L}": int(F["ids"][r] % L) for L in SIZES},
                **{f"wait_{L}": kw[L][r] for L in SIZES}, "wait_perkey": kw["key"][r]}) for r in range(20)]
    wcsv(DATA / "by_key.csv", keys); out["by_key"] = keys
    print("main", round(time.time() - t0, 1))
    # 印の選び方の振れ（印だけを選び直す）
    rng = np.random.default_rng(NO); N = 10000
    U = {L: np.empty(N, int) for L in SIZES}
    for i in range(N):
        ids = rng.choice(c.ID_SPACE, 20, replace=False)
        for L in SIZES:
            U[L][i] = len(np.unique(ids % L))
    out["id_draws"] = {"n": N, **{str(L): rr({"mean": U[L].mean(), "formula": used_formula(L, 20), "q10": int(q_inv(U[L], 0.1)), "q50": int(q_inv(U[L], 0.5)), "q90": int(q_inv(U[L], 0.9)),
                                              "min": int(U[L].min()), "max": int(U[L].max()), "all20_pct": 100 * np.mean(U[L] == 20)}) for L in SIZES}}
    wcsv(DATA / "used_lanes_hist.csv", [{"used": u, **{f"n_{L}": int((U[L] == u).sum()) for L in SIZES}} for u in range(1, 21)])
    # 続き番号の印（0〜19）
    G = dict(F); G["ids"] = np.arange(20); G["key"] = rank.astype(np.int64)
    out["serial_ids"] = [rr(one(G, L)[0]) for L in SIZES]
    # 相手100
    H = make_field(n_keys=100); h = [one(H, L)[0] for L in SIZES]; out["keys100"] = [rr(x) for x in h]
    out["keys100_shrink_pct"] = c.round_half_up(100 * (1 - h[-1]["wait_all"] / h[0]["wait_all"]), 4)
    re = []
    for k in range(1, 6):
        H = make_field(n_keys=20, seed=NO * 100 + k); x, y = one(H, 16)[0], one(H, 64)[0]
        re.append(rr({"variant": f"作り直し{k}", "used_16": x["used"], "used_64": y["used"], "wait_16": x["wait_all"], "wait_64": y["wait_all"], "shrink_pct": 100 * (1 - y["wait_all"] / x["wait_all"]),
                      "keys_with_hot_16": x["keys_with_hot"], "keys_with_hot_64": y["keys_with_hot"], "wait_hot_key_16": x["wait_hot_key"], "wait_hot_key_64": y["wait_hot_key"],
                      "max_lane_share_16_pct": x["max_lane_share_pct"]}))
    out["refield"] = re; wcsv(RES / "refield.csv", re)
    wcsv(RES / "variants.csv", [{"variant": "相手100", **x} for x in out["keys100"]] + [{"variant": "相手20・印が0〜19の続き番号", **x} for x in out["serial_ids"]])
    with open(RES / "a2794_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1 列の数と使われる列・待ち
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4)); x = np.arange(4)
    ax = axes[0]
    ax.bar(x, SIZES, color="#eeeeea", width=0.62, label="用意した列"); ax.bar(x, [r["used"] for r in rows], color=BLUE, width=0.62, label="使われる列")
    ax.plot(x, [r["used_formula"] for r in rows], "o", color=INK, ms=5, label="印がでたらめなときの見込み（式）")
    for i, r in enumerate(rows):
        ax.text(i, r["used"] / 2, str(r["used"]), ha="center", va="center", color="white", fontsize=11)
    ax.axhline(20, color=GRAY, ls="--", lw=1); ax.text(-0.42, 21, "相手の数20", fontsize=8.5, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels([f"{L}列" for L in SIZES]); ax.set_ylabel("列の数"); ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.set_ylim(0, 70)
    ax.set_title("使われる列は20を超えない", fontsize=12)
    ax = axes[1]
    for key, col, lab in (("wait_hot_key", ORANGE, "いちばん多い相手の件"), ("wait_all", INK, "全件"), ("wait_other_keys", BLUE, "ほかの19の相手の件")):
        v = [r[key] for r in rows]; ax.plot(x, v, "o-", color=col, label=lab)
        for i in x:
            if i == 0:                                   # 左端は線と重ならないように点の左に置く
                ax.text(-0.1, v[i], f2(v[i]), ha="right", va="center", fontsize=8.5, color=col)
            else:
                below = key == "wait_other_keys" or (key == "wait_hot_key" and i >= 2)
                ax.text(i, v[i] + (-0.95 if below else 0.45), f2(v[i]), ha="center", fontsize=8.5, color=col)
    ax.axhline(out["main"]["perkey_wait_all"], color=GRAY, ls="--", lw=1); ax.text(-0.45, 0.35, f"点線：相手ごとに1列のときの全件 {f2(out['main']['perkey_wait_all'])}ms", fontsize=8.5, color=GRAY)
    ax.set_xlim(-0.55, 3.35); ax.set_ylim(0, 18); ax.set_xticks(x); ax.set_xticklabels([f"{L}列" for L in SIZES]); ax.set_ylabel("平均の待ち（ms）"); ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax.set_title("いちばん多い相手の件は10.18msより下がらない", fontsize=12)
    save(fig, "a2794_used_and_wait.png", SRC + "。相手20")
    # 図2 相手ごとの待ち
    fig, ax = plt.subplots(figsize=(9.5, 4.4)); y = np.arange(20)
    ax.bar(y - 0.27, kw[16], 0.27, color=LIGHT, label="16列"); ax.bar(y, kw[64], 0.27, color=BLUE, label="64列"); ax.bar(y + 0.27, kw["key"], 0.27, color=GRAY, label="相手ごとに1列")
    ax.set_xticks(y); ax.set_xticklabels(y + 1); ax.set_xlabel("相手（件数の多い順）"); ax.set_ylabel("その相手の平均の待ち（ms）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("縮むのは、16列でほかの相手と同じ列だった相手の待ち")
    save(fig, "a2794_by_key.png", SRC + "。相手20")
    # 図3 使われる列の数の振れ
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); u = np.arange(5, 21)
    ax.bar(u - 0.2, [100 * np.mean(U[16] == k) for k in u], 0.4, color=LIGHT, label="16列"); ax.bar(u + 0.2, [100 * np.mean(U[64] == k) for k in u], 0.4, color=BLUE, label="64列")
    ax.set_xticks(u); ax.set_xlabel("使われる列の数（相手20）"); ax.set_ylabel("回の割合（%、10,000回）"); ax.legend(frameon=False, fontsize=9); ax.set_title("印を選び直すと、使われる列の数は振れる")
    save(fig, "a2794_id_draws.png", "出典：作成者が置いた架空のデータ（記事2794。印を選び直す乱数の種 2794）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
