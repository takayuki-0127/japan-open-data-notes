"""2800 1件が失敗して3回やり直す間、同じ相手の後ろの件を止めておくと、その相手の待ちは何ms延び、止めずに後ろへ回すと順番の入れかわりは何件出るのか？（順番を守る処理）

企画167の共通の場（場の種2793、16列）。失敗する件＝失敗のもとの乱数が0.01未満の件。1回目と1・2回目のやり直しで失敗し、3回目で済む。
止めておく＝済むまで列を止める。後ろへ回す＝失敗した回の10ms 後に同じ列の後ろへ入れ直す。
延びた待ちの内わけを1件ごとに分けて、式の45ms との違いの理由を数える。確かめの場の作り直しは 280001〜280005。
"""
import json
import time
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lane_of, fifo_lanes, sim_retry_requeue, inversions, field_check, FIELD_EXPECTED, q_inv, round_half_up,
                    S_MEAN, FAIL_P, RES, DATA, save, BLUE, ORANGE, GRAY, LIGHT)

NO = 2800
SRC = "出典：作成者が置いた架空のデータ（記事2800）。場の乱数の種 2793"


def R(x, nd=4):
    return round_half_up(x, nd)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def requeue(t, S, lane, fail, n_retry=3, gap=10.0):
    """common.sim_retry_requeue と同じ決まりを速く流す作り（主な置き方で、値が全部同じことを確かめる）。
    失敗した回は終わった順に gap ms 後に入れ直すので、入れ直しの列は入れた時刻の順に並ぶ。新しく来た件と入れ直した件の、早い方を次に流す"""
    first = np.empty(len(t)); end = np.empty(len(t))
    o = np.argsort(lane, kind="stable"); ls = lane[o]
    for idx in np.split(o, np.flatnonzero(ls[1:] != ls[:-1]) + 1):
        a, s, fl = t[idx].tolist(), S[idx].tolist(), fail[idx].tolist()
        st = [0.0] * len(a); en = [0.0] * len(a); back = deque(); f = 0.0; i = 0; m = len(a)
        while i < m or back:
            if back and (i == m or back[0][0] < a[i]):
                r, j, k = back.popleft(); f = (r if r > f else f) + s[j]
            else:
                j, k = i, 0; i += 1
                st[j] = a[j] if a[j] > f else f; f = st[j] + s[j]
            if fl[j] and k < n_retry:
                back.append((f + gap, j, k + 1))
            else:
                en[j] = f
        first[idx] = st; end[idx] = en
    return {"wait": first - t, "end": end}


def overtaken(t, end, key, fail):
    """失敗した件ごとの「自分より後に来た同じ相手の件に、先に済まされた数」。失敗しない件は列の中で追い越されないので、
    合計は common.inversions と同じ（主な置き方で確かめる）"""
    o = np.argsort(key, kind="stable"); ks = key[o]
    cnt = np.zeros(len(end), dtype=np.int64)
    for g in np.split(o, np.flatnonzero(ks[1:] != ks[:-1]) + 1):
        tg, e = t[g], end[g]
        for a in np.flatnonzero(fail[g]).tolist():
            b = np.searchsorted(tg, e[a], side="left")
            cnt[g[a]] = np.count_nonzero(e[a + 1:b] < e[a])
    return cnt


def last_failed_before(t, key, fail, endb):
    """件ごとに、同じ相手の失敗した件のうち、まだ済んでいない（止めておく決まりで）いちばん新しい件の番号（なければ−1）"""
    o = np.argsort(key, kind="stable"); ks = key[o]
    f = np.full(len(t), -1, dtype=np.int64)
    for g in np.split(o, np.flatnonzero(ks[1:] != ks[:-1]) + 1):
        tg = t[g]
        for a in np.flatnonzero(fail[g]).tolist():
            b = np.searchsorted(tg, endb[g[a]], side="left")
            f[g[a + 1:b]] = g[a]                         # 後の失敗で上書きする＝いちばん新しい失敗が残る
    return f


def run(F, p=FAIL_P, n_retry=3, gap=10.0, detail=False):
    t, S, key, rank = F["t"], F["S"], F["key"], F["rank"]
    ln = lane_of(key); fail = F["u"] < p
    w0 = fifo_lanes(t, S, ln)["wait"]
    extra = n_retry * (S + gap)                          # 失敗した件が列を余分に占める時間
    blk = fifo_lanes(t, np.where(fail, S + extra, S), ln)
    lf = last_failed_before(t, key, fail, blk["end"]); beh = lf >= 0
    rq = requeue(t, S, ln, fail, n_retry=n_retry, gap=gap)
    ot = overtaken(t, rq["end"], key, fail)
    d = {"n_fail": int(fail.sum()), "n_behind": int(beh.sum()),
         "behind_wait_base_ms": R(w0[beh].mean()), "behind_wait_block_ms": R(blk["wait"][beh].mean()),
         "behind_extra_ms": R((blk["wait"] - w0)[beh].mean()), "formula_extra_ms": R(n_retry * (gap + S_MEAN)),
         "behind_wait_requeue_ms": R(rq["wait"][beh].mean()),
         "all_wait_base_ms": R(w0.mean()), "all_wait_block_ms": R(blk["wait"].mean()), "all_wait_requeue_ms": R(rq["wait"].mean()),
         "inversions_requeue": int(ot.sum()), "inversions_per_fail": R(ot.sum() / fail.sum())}
    return (d, dict(t=t, S=S, key=key, rank=rank, ln=ln, fail=fail, w0=w0, extra=extra, blk=blk, lf=lf, beh=beh, rq=rq, ot=ot)) if detail else d


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    d, V = run(F, detail=True)
    t, S, key, rank, ln, fail, w0, extra, blk, lf, beh, rq, ot = (V[k] for k in "t S key rank ln fail w0 extra blk lf beh rq ot".split())
    dw = blk["wait"] - w0; top = rank == 0
    chk = sim_retry_requeue(t, S, ln, fail); assert np.array_equal(chk["wait"], rq["wait"]) and np.array_equal(chk["end"], rq["end"]); del chk
    inv = inversions(t, rq["end"], key); assert inv == d["inversions_requeue"]
    e0 = t + w0 + S
    d.update({
        "behind_extra_top_customer_ms": R(dw[beh & top].mean()), "behind_top_customer_pct": R(100 * np.mean(top[beh])),
        "behind_extra_p50_ms": R(q_inv(dw[beh], 0.5)), "behind_extra_p90_ms": R(q_inv(dw[beh], 0.9)),
        "inversions_block": inversions(t, blk["end"], key),
        "fail_overtaken_n": int((ot[fail] > 0).sum()), "fail_overtaken_pct": R(100 * np.mean(ot[fail] > 0)),
        "inversions_first_is_failed": int(ot[fail].sum()), "inversions_top_customer_pct": R(100 * ot[top].sum() / ot.sum()),
        "fail_top_customer_pct": R(100 * np.mean(top[fail])),
        "inversions_per_fail_top_customer": R(ot[fail & top].mean()), "inversions_per_fail_others": R(ot[fail & ~top].mean()),
        "fail_response_base_ms": R((e0 - t)[fail].mean()), "fail_response_block_ms": R((blk["end"] - t)[fail].mean()), "fail_response_requeue_ms": R((rq["end"] - t)[fail].mean()),
        "extra_total_share_behind_pct": R(100 * dw[beh].sum() / dw.sum()),
        "extra_total_share_other_customers_than_top_pct": R(100 * dw[~top].sum() / dw.sum()),
        "extra_total_share_lane14_pct": R(100 * dw[ln == 14].sum() / dw.sum()),
        "all_wait_block_vs_base": R(blk["wait"].mean() / w0.mean()), "all_wait_requeue_vs_base": R(rq["wait"].mean() / w0.mean())})
    out["main"] = d
    print("main", round(time.time() - t0, 1), json.dumps(d, ensure_ascii=False))

    # ---- 理由を数える：後ろに来た件ごとに、延びた待ち＝
    #  ①すぐ前の同じ相手の失敗が列を余分に占める時間 ＋②その失敗した件が始まるまでにすでに延びていた分
    #  ＋③その失敗と自分の間に同じ列で失敗したほかの相手の件の分 −④もともと列が空いていた時間に吸われた分
    ib = np.flatnonzero(beh); fb = lf[ib]
    o = np.lexsort((np.arange(len(t)), ln)); pos = np.empty(len(t), dtype=np.int64); pos[o] = np.arange(len(t))
    cs = np.cumsum(np.where(fail, extra, 0.0)[o])
    p1 = extra[fb]; p2 = dw[fb]
    p3 = cs[pos[ib] - 1] - cs[pos[fb]]
    p4 = p1 + p2 + p3 - dw[ib]
    assert p4.min() > -1e-3 and np.abs(p3).min() >= 0
    out["why"] = {"extra_own_fail_ms": R(p1.mean()), "extra_before_fail_ms": R(p2.mean()), "extra_other_fails_between_ms": R(p3.mean()),
                  "absorbed_idle_ms": R(p4.mean()), "sum_ms": R((p1 + p2 + p3 - p4).mean()),
                  "fail_extra_plain_mean_ms": R(extra[fail].mean()), "fail_S_mean_ms": R(S[fail].mean()), "fail_S_weighted_by_behind_ms": R(S[fb].mean()),
                  "behind_with_delay_before_pct": R(100 * np.mean(p2 > 1e-6)), "behind_with_other_fail_between_pct": R(100 * np.mean(p3 > 1e-6))}
    q = [q_inv(S[fail], k / 4) for k in (1, 2, 3)]; cls = np.digitize(S, q, right=True)
    byS = []
    for k in range(4):
        m = fail & (cls == k); mb = cls[fb] == k
        byS.append({"quarter": ["短い1/4", "2番目", "3番目", "長い1/4"][k], "n_fail": int(m.sum()), "S_mean_ms": R(S[m].mean()), "lane_extra_mean_ms": R(extra[m].mean()),
                    "behind": int(mb.sum()), "behind_per_fail": R(mb.sum() / m.sum()), "behind_extra_ms": R(dw[ib][mb].mean()), "inversions_per_fail": R(ot[m].mean())})
    out["by_length"] = byS
    print("why", out["why"]); print(*byS, sep="\n")
    hist_block, hist_ot = dw[beh].copy(), ot[fail].copy()
    del V, w0, blk, lf, rq, ot, dw, o, pos, cs

    # ---- 確かめ ----
    rob = [{"variant": "主な置き方", **{k: d[k] for k in ROB}}]
    for nm, kw in [("失敗0.5%", dict(p=0.005)), ("失敗2%", dict(p=0.02)), ("間隔0ms", dict(gap=0.0)), ("間隔30ms", dict(gap=30.0)),
                   ("やり直し1回", dict(n_retry=1)), ("やり直し5回", dict(n_retry=5))]:
        r = run(F, **kw); rob.append({"variant": nm, **{k: r[k] for k in ROB}}); print(rob[-1], round(time.time() - t0, 1))
    del F
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k); r = run(G); rob.append({"variant": f"場を作り直す {k}", **{c: r[c] for c in ROB}}); del G
        print(rob[-1], round(time.time() - t0, 1))
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob); wcsv(RES / "by_length.csv", byS)
    u, c = np.unique(hist_ot, return_counts=True)
    wcsv(DATA / "overtaken_per_fail.csv", [{"overtaken": int(a), "fails": int(b)} for a, b in zip(u, c)])
    ed = np.arange(0, np.ceil(hist_block.max() / 10) * 10 + 10, 10); h, _ = np.histogram(hist_block, bins=ed)
    wcsv(DATA / "behind_extra_hist.csv", [{"from_ms": int(a), "to_ms": int(a) + 10, "items": int(b)} for a, b in zip(ed[:-1], h)])

    # ---- 図1：待ちの比べ ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3)); lab = ["失敗なし", "止めておく", "後ろへ回す"]; col = [GRAY, ORANGE, BLUE]
    for ax, pre, tt in ((axes[0], "behind", "失敗した件の後ろに同じ相手で来た件"), (axes[1], "all", "全部の件")):
        v = [d[f"{pre}_wait_{k}_ms"] for k in ("base", "block", "requeue")]
        ax.bar(range(3), v, color=col, width=0.6)
        for i, x in enumerate(v):
            ax.text(i, x + max(v) * 0.015, f"{R(x, 2):.2f}ms", ha="center", fontsize=9.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_ylim(0, max(v) * 1.13); ax.set_ylabel("平均の待ち（ms）"); ax.set_title(tt, fontsize=12)
    fig.tight_layout(); save(fig, f"a{NO}_wait.png", SRC)

    # ---- 図2：延びた待ちの内わけ ----
    W = out["why"]; fig, ax = plt.subplots(figsize=(9, 4.4))
    st = [("失敗1件が列を\n余分に占める時間", W["fail_extra_plain_mean_ms"], 0, GRAY),
          ("すぐ前の\n自分の相手の失敗", W["extra_own_fail_ms"], 0, ORANGE),
          ("その失敗の前から\n延びていた分", W["extra_before_fail_ms"], W["extra_own_fail_ms"], ORANGE),
          ("間に入ったほかの\n相手の失敗", W["extra_other_fails_between_ms"], W["extra_own_fail_ms"] + W["extra_before_fail_ms"], ORANGE),
          ("もともと空いていた\n時間に吸われた分", -W["absorbed_idle_ms"], W["sum_ms"] + W["absorbed_idle_ms"], LIGHT),
          ("延びた待ち", W["sum_ms"], 0, BLUE)]
    for i, (nm, v, b, c) in enumerate(st):
        ax.bar(i, v, bottom=b, color=c, width=0.6)
        ax.text(i, max(b, b + v) + 1.2, f"{'−' if v < 0 else ('+' if b else '')}{R(abs(v), 2):.2f}", ha="center", fontsize=10)
    ax.axvline(0.5, color=GRAY, lw=0.8, ls=":")
    ax.set_xticks(range(6)); ax.set_xticklabels([s[0] for s in st], fontsize=8.8); ax.set_ylabel("ms（後ろに来た件の平均）")
    ax.set_ylim(0, (W["sum_ms"] + W["absorbed_idle_ms"]) * 1.15); ax.set_title("延びた待ちの内わけ（左端だけは失敗した件の平均）")
    save(fig, f"a{NO}_why.png", SRC)

    # ---- 図3：後ろへ回したときに追い越される数 ----
    fig, ax = plt.subplots(figsize=(8, 4.3)); K = 15
    v = [int((hist_ot == k).sum()) for k in range(K)] + [int((hist_ot >= K).sum())]
    ax.bar(range(K + 1), v, color=[GRAY] + [BLUE] * K, width=0.75)
    ax.text(0, v[0] + max(v) * 0.015, f"{v[0]:,}件", ha="center", fontsize=9)
    ax.set_xticks(range(K + 1)); ax.set_xticklabels([str(k) for k in range(K)] + [f"{K}以上"], fontsize=9)
    ax.set_xlabel("後から来た同じ相手の件に先に済まされた数"); ax.set_ylabel("失敗した件の数"); ax.set_ylim(0, max(v) * 1.1)
    ax.set_title("後ろへ回すと、失敗した件は何件に追い越されるか")
    save(fig, f"a{NO}_overtaken.png", SRC)
    print("sec", round(time.time() - t0, 1))


ROB = ["n_fail", "n_behind", "behind_extra_ms", "formula_extra_ms", "all_wait_base_ms", "all_wait_block_ms", "all_wait_requeue_ms", "inversions_requeue", "inversions_per_fail"]

if __name__ == "__main__":
    main()
