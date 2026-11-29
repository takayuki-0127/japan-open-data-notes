"""1442 返品の理由の選択肢を細かく分けるかまとめるかで、「いちばん多い理由」はどれだけ入れかわるのか？（架空のデータ）

作成者が置いた架空の通販の服の40商品の返品と、返品のときに客が選ぶ理由。
本当の理由は12（5つのまとまりに分かれる）：
  大きさ：大きすぎた・小さすぎた・丈が合わない・幅が合わない
  見た目：色が写真と違う・形が思っていたのと違う
  品質：傷や汚れがあった・ほつれやこわれがあった・生地が思ったより薄い
  届き方：違う品が届いた・届くのが遅かった
  気持ち：気が変わった
まとまりの割合の基本（店全体）：大きさ 0.36・見た目 0.22・品質 0.14・届き方 0.10・気持ち 0.18。まとまりの中は等しい。
商品ごとに、まとまりの割合を基本のまわりに散らし（散らし方の強さ c、基本 20。小さいほど商品どうしが違う）、まとまりの中の割合も散らす（強さ 10）。
商品ごとの返品の数は 100〜1,000 件（対数で一様）。
選択肢は3通り（どれも「その他」を足す）：
  ①細かい：12の理由
  ②まとめた：5つのまとまり
  ③まぜた：大きさだけ4つに分け、ほかはまとまり（8つ）
客の答え方：本当の理由に当たる選択肢を選ぶ。確率 0.08 でほかの選択肢をでたらめに、確率 0.05 で「その他」を選ぶ（どの選択肢でも同じ）。
同じ返品を、3通りの選択肢でそれぞれ答えたとして比べる。
数えるもの：商品ごとの「いちばん多い理由」（同じ数はくじ）を、まとまりに直して3通りで比べた食い違いの割合。
くらべる目安：同じまとめた選択肢で、同じ商品の別の返品（同じ件数）を数え直したときの食い違い。
基本は40商品を200回作り直す。確かめ：大きさの分け方（2・4・6つ）× c（5・20・80）× 1商品の返品の数（50・200・1,000件）の27通りを各20回、
答えのまちがい（0・0.08・0.2）の3通り。seed 1442
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1442
SRC = "架空の通販の服の返品の理由（作成者が置いた理由の割合・選択肢・答え方からの乱数、seed 1442）"
GROUPS = ["大きさ", "見た目", "品質", "届き方", "気持ち"]
G_BASE = np.array([0.36, 0.22, 0.14, 0.10, 0.18])
SUBS = {2: ["大きすぎた", "小さすぎた"],
        4: ["大きすぎた", "小さすぎた", "丈が合わない", "幅が合わない"],
        6: ["大きすぎた", "小さすぎた", "丈が合わない", "幅が合わない", "袖が合わない", "肩が合わない"]}
OTHER_SUBS = [["色が写真と違う", "形が思っていたのと違う"],
              ["傷や汚れがあった", "ほつれやこわれがあった", "生地が思ったより薄い"],
              ["違う品が届いた", "届くのが遅かった"],
              ["気が変わった"]]
NP, REPS, GREPS = 40, 200, 20
ERR, OTH = 0.08, 0.05
LISTS = ["fine", "coarse", "mixed"]
JP = {"fine": "①細かい", "coarse": "②まとめた", "mixed": "③まぜた"}


def r(x, d=4):
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), d) + 0.0


def structure(n_size):
    subs = [SUBS[n_size]] + OTHER_SUBS
    names, grp = [], []
    for g, ss in enumerate(subs):
        names += ss
        grp += [g] * len(ss)
    grp = np.array(grp)
    # 選択肢：sub → option の番号。最後の番号が「その他」
    opt = {"fine": np.arange(len(names)), "coarse": grp.copy(),
           "mixed": np.where(grp == 0, np.arange(len(names)), len(SUBS[n_size]) + grp - 1)}
    labels = {"fine": names, "coarse": GROUPS,
              "mixed": SUBS[n_size] + GROUPS[1:]}
    opt_group = {k: np.array([grp[np.where(opt[k] == o)[0][0]] for o in range(len(labels[k]))]) for k in LISTS}
    return names, grp, opt, labels, opt_group


def products(rng, n_size, c, n_fixed=None, np_=NP):
    names, grp, *_ = structure(n_size)
    gs = rng.dirichlet(c * G_BASE, np_)
    sub = np.zeros((np_, len(names)))
    for g in range(len(GROUPS)):
        idx = np.where(grp == g)[0]
        w = rng.dirichlet(np.full(len(idx), 10.0), np_) if len(idx) > 1 else np.ones((np_, 1))
        sub[:, idx] = gs[:, [g]] * w
    if n_fixed is None:
        n = np.exp(rng.uniform(np.log(100), np.log(1000), np_)).astype(int)
    else:
        n = np.full(np_, n_fixed)
    return gs, sub, n


def draw_true(rng, sub, n):
    return [rng.choice(sub.shape[1], k, p=s / s.sum()) for s, k in zip(sub, n)]


def answer(rng, true, opt, n_opt, err=ERR, oth=OTH):
    o = opt[true]
    u = rng.random(len(true))
    wrong = rng.integers(0, n_opt - 1, len(true))
    wrong = np.where(wrong >= o, wrong + 1, wrong)          # 正しい選択肢以外から
    return np.where(u < oth, n_opt, np.where(u < oth + err, wrong, o))   # n_opt は「その他」


def top_option(rng, ans, n_opt):
    cnt = np.bincount(ans, minlength=n_opt + 1)[:n_opt]
    best = np.flatnonzero(cnt == cnt.max())
    return best[rng.integers(len(best))], cnt


def run(rng, n_size=4, c=20.0, n_fixed=None, err=ERR, keep=False):
    names, grp, opt, labels, opt_group = structure(n_size)
    gs, sub, n = products(rng, n_size, c, n_fixed)
    trues = draw_true(rng, sub, n)
    redraw = draw_true(rng, sub, n)
    rows, store = [], {k: np.zeros(len(labels[k]) + 1) for k in LISTS}
    for j in range(NP):
        row = dict(product=j, n=n[j], true_top_group=int(np.argmax(gs[j])), true_top_reason=int(np.argmax(sub[j])))
        for k in LISTS:
            a = answer(rng, trues[j], opt[k], len(labels[k]), err)
            t, cnt = top_option(rng, a, len(labels[k]))
            store[k] += np.bincount(a, minlength=len(labels[k]) + 1)
            row[f"top_{k}"] = int(t)
            row[f"top_{k}_group"] = int(opt_group[k][t])
        a2 = answer(rng, redraw[j], opt["coarse"], len(GROUPS), err)
        t2, _ = top_option(rng, a2, len(GROUPS))
        row["top_coarse_redraw"] = int(t2)
        rows.append(row)
    d = pd.DataFrame(rows)
    single = grp.tolist().index(4)                      # 「気が変わった」（分けていない理由）の番号
    out = dict(
        fine_vs_coarse=(d.top_fine_group != d.top_coarse_group).mean(),
        mixed_vs_coarse=(d.top_mixed_group != d.top_coarse_group).mean(),
        fine_vs_mixed=(d.top_fine_group != d.top_mixed_group).mean(),
        any_of_three=((d.top_fine_group != d.top_coarse_group) | (d.top_mixed_group != d.top_coarse_group)).mean(),
        redraw_coarse=(d.top_coarse_redraw != d.top_coarse).mean(),
        coarse_vs_true_group=(d.top_coarse_group != d.true_top_group).mean(),
        fine_vs_true_reason=(d.top_fine != d.true_top_reason).mean(),
        fine_top_is_changed_mind=(d.top_fine == single).mean(),
        true_group_is_feeling=(d.true_top_group == 4).mean(),
        coarse_top_is_feeling=(d.top_coarse == 4).mean(),
        fine_top_is_size=(d.top_fine_group == 0).mean(),
        coarse_top_is_size=(d.top_coarse == 0).mean(),
        true_group_is_size=(d.true_top_group == 0).mean(),
        mixed_top_is_size=(d.top_mixed_group == 0).mean(),
    )
    extra = dict(d=d, store=store, labels=labels, names=names, gs=gs, sub=sub, n=n) if keep else None
    return out, extra


def main():
    rng = np.random.default_rng(SEED)
    res = {"base": dict(products=NP, reps=REPS, size_split=4, spread_c=20, returns_per_product="100-1000",
                        answer_error=ERR, answer_other=OTH, group_base=dict(zip(GROUPS, G_BASE.tolist())))}
    rows, one = [], None
    store_sum = {k: None for k in LISTS}
    for i in range(REPS):
        o, ex = run(rng, keep=True)
        rows.append(o)
        for k in LISTS:
            store_sum[k] = ex["store"][k] if store_sum[k] is None else store_sum[k] + ex["store"][k]
        if i == 0:
            one = ex
    D = pd.DataFrame(rows)
    res["reps200"] = {c: r(D[c].mean()) for c in D.columns}
    for c in ["fine_vs_coarse", "mixed_vs_coarse", "redraw_coarse"]:
        res["reps200"][c + "_p5"] = r(D[c].quantile(0.05))
        res["reps200"][c + "_p95"] = r(D[c].quantile(0.95))

    # 店全体（200回分の返品を合わせた選択肢ごとの割合）
    labels = one["labels"]
    st_rows = []
    for k in LISTS:
        tot = store_sum[k].sum()
        for i, lab in enumerate(labels[k] + ["その他"]):
            st_rows.append(dict(option_list=JP[k], option=lab, share=r(store_sum[k][i] / tot)))
    st = pd.DataFrame(st_rows)
    st.to_csv(RES / "store_shares.csv", index=False)
    res["store_top"] = {JP[k]: st[st.option_list == JP[k]].sort_values("share", ascending=False).head(3).to_dict("records") for k in LISTS}

    # 1回目の商品ごと
    d, names = one["d"], one["names"]
    _, grp, opt, labels, opt_group = structure(4)
    tab = pd.DataFrame({"product": [f"商品{j + 1:02d}" for j in range(NP)], "returns": one["n"],
                        "true_top_group": [GROUPS[g] for g in d.true_top_group],
                        "top_fine": [labels["fine"][t] for t in d.top_fine],
                        "top_mixed": [labels["mixed"][t] for t in d.top_mixed],
                        "top_coarse": [labels["coarse"][t] for t in d.top_coarse],
                        "top_coarse_redraw": [GROUPS[t] for t in d.top_coarse_redraw]})
    for g, gname in enumerate(GROUPS):
        tab[f"true_share_{gname}"] = np.round(one["gs"][:, g], 4)
    tab.to_csv(RES / "products_one_run.csv", index=False)
    pd.DataFrame(np.round(one["sub"], 5), columns=names).assign(product=tab["product"], returns=one["n"]).to_csv(
        DATA / "products_true_reason_shares_one_run.csv", index=False)
    res["one_run"] = dict(fine_vs_coarse=r((d.top_fine_group != d.top_coarse_group).mean()),
                          mixed_vs_coarse=r((d.top_mixed_group != d.top_coarse_group).mean()),
                          n_fine_changed_mind=int((d.top_fine == names.index("気が変わった")).sum()),
                          n_coarse_size=int((d.top_coarse == 0).sum()),
                          n_true_size=int((d.true_top_group == 0).sum()))

    # 確かめ1：27通り
    grid = []
    for ns in [2, 4, 6]:
        for c in [5.0, 20.0, 80.0]:
            for nf in [50, 200, 1000]:
                rr = pd.DataFrame([run(rng, ns, c, nf)[0] for _ in range(GREPS)]).mean()
                grid.append(dict(size_split=ns, spread_c=c, returns_per_product=nf,
                                 **{k: r(rr[k]) for k in ["fine_vs_coarse", "mixed_vs_coarse", "redraw_coarse",
                                                          "coarse_vs_true_group", "fine_top_is_changed_mind",
                                                          "fine_top_is_size", "coarse_top_is_size", "true_group_is_size"]}))
    G = pd.DataFrame(grid)
    G.to_csv(RES / "grid27.csv", index=False)
    res["grid27"] = dict(fine_vs_coarse_min=r(G.fine_vs_coarse.min()), fine_vs_coarse_max=r(G.fine_vs_coarse.max()),
                         mixed_vs_coarse_min=r(G.mixed_vs_coarse.min()), mixed_vs_coarse_max=r(G.mixed_vs_coarse.max()),
                         redraw_min=r(G.redraw_coarse.min()), redraw_max=r(G.redraw_coarse.max()),
                         n_fine_above_redraw=int((G.fine_vs_coarse > G.redraw_coarse).sum()))
    for ns in [2, 4, 6]:
        h = G[G.size_split == ns]
        res["grid27"][f"split{ns}"] = dict(fine_vs_coarse_min=r(h.fine_vs_coarse.min()), fine_vs_coarse_max=r(h.fine_vs_coarse.max()),
                                           mixed_vs_coarse_min=r(h.mixed_vs_coarse.min()), mixed_vs_coarse_max=r(h.mixed_vs_coarse.max()))
    for nf in [50, 200, 1000]:
        h = G[G.returns_per_product == nf]
        res["grid27"][f"n{nf}"] = dict(redraw_min=r(h.redraw_coarse.min()), redraw_max=r(h.redraw_coarse.max()),
                                       fine_vs_coarse_min=r(h.fine_vs_coarse.min()), fine_vs_coarse_max=r(h.fine_vs_coarse.max()))

    # 確かめ2：答えのまちがい
    errs = []
    for e in [0.0, 0.08, 0.2]:
        rr = pd.DataFrame([run(rng, 4, 20.0, None, err=e)[0] for _ in range(GREPS * 2)]).mean()
        errs.append(dict(answer_error=e, **{k: r(rr[k]) for k in ["fine_vs_coarse", "mixed_vs_coarse", "redraw_coarse"]}))
    pd.DataFrame(errs).to_csv(RES / "by_answer_error.csv", index=False)
    res["by_answer_error"] = errs

    with open(RES / "a1442_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)

    # 図1：店全体の選択肢ごとの割合
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[13, 6, 9]))
    for ax, k in zip(axes, ["fine", "coarse", "mixed"]):
        h = st[st.option_list == JP[k]].reset_index(drop=True)
        cols = [ORANGE if v == h.share.max() else (GRAY if o == "その他" else BLUE) for v, o in zip(h.share, h.option)]
        ax.barh(np.arange(len(h)), h.share * 100, color=cols)
        ax.set_yticks(np.arange(len(h)), h.option, fontsize=8.5)
        ax.invert_yaxis()
        for i, v in enumerate(h.share):
            ax.text(v * 100 + 0.5, i, f"{v * 100:.1f}", va="center", fontsize=8)
        ax.set_xlim(0, 45)
        ax.set_xlabel("返品のうちの割合（%）")
        ax.set_title(f"{JP[k]}（選択肢{len(h) - 1}＋その他）", fontsize=11)
    fig.suptitle("店全体で選ばれた理由（200回分の返品を合わせた割合。橙がいちばん多い選択肢）", fontsize=12, y=1.02)
    fig.tight_layout()
    save(fig, "a1442_store_shares.png", SRC)

    # 図2：商品ごとの食い違い（基本）
    vals = [res["reps200"]["fine_vs_coarse"], res["reps200"]["mixed_vs_coarse"], res["reps200"]["redraw_coarse"]]
    labs = ["①細かい と ②まとめた", "③まぜた と ②まとめた", "②まとめた を別の返品で\n数え直したとき（目安）"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(np.arange(3), np.array(vals) * 100, color=[ORANGE, BLUE, GRAY], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1, f"{v * 100:.2f}%", ha="center", fontsize=10)
    ax.set_xticks(np.arange(3), labs, fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("食い違った商品の割合（%）")
    ax.set_title("いちばん多い理由のまとまりが食い違った商品（40商品×200回）", fontsize=12)
    save(fig, "a1442_disagree.png", SRC)

    # 図3：27通り
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, ns in zip(axes, [2, 4, 6]):
        h = G[G.size_split == ns].reset_index(drop=True)
        xx = np.arange(len(h))
        ax.bar(xx - 0.27, h.fine_vs_coarse * 100, 0.27, color=ORANGE, label="①と②")
        ax.bar(xx, h.mixed_vs_coarse * 100, 0.27, color=BLUE, label="③と②")
        ax.bar(xx + 0.27, h.redraw_coarse * 100, 0.27, color=GRAY, label="②の数え直し（目安）")
        ax.set_xticks(xx, [f"{int(c)}\n{n}" for c, n in zip(h.spread_c, h.returns_per_product)], fontsize=8)
        ax.set_xlabel("上：散らし方の強さ c　下：1商品の返品の数", fontsize=9)
        ax.set_title(f"大きさを{ns}つに分ける", fontsize=11)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("食い違った商品（%）")
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.suptitle("置き方を変えた27通り（各20回の平均）", fontsize=12, y=1.02)
    save(fig, "a1442_grid.png", SRC)
    print(json.dumps({k: res[k] for k in ["reps200", "store_top", "one_run", "grid27", "by_answer_error"]}, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
