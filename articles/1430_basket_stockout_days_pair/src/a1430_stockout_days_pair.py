"""1430 片方の商品が売り切れていた日をまぜて数えると、本当は強く結びついた組の強さはどれだけ弱く見えるのか？（架空のデータ）

作成者が置いた架空のスーパーの1年（52週・364日）のかご（レシート）。平日1日300件・土日1日500件、合計130,000件。
店は9時〜21時（1時間ずつ12の時間帯）。かごの時刻は16〜19時を1.6倍の重みにして選ぶ。商品は60品。
・商品 k は、かごごとに 0.3÷k^0.6 の確からしさで、ほかの品と関係なく入る（k は作成者が決めた売れやすさの順）
・見る組：焼き肉のたれ（A）→ 牛肉（B）。A は 0.03、B は 0.05 を元にする。
  A は土日に wA 倍、16時からの時間帯に hA 倍よく売れる（基本 wA＝2・hA＝1.5）。A があって B がないかごに、50%で B を足す
・ほかに本当に結びついた組を5組置く（35%で足す）
・B の売り切れ（棚に B がない時間のかごからは、B を取る。A の客は B がなくても A を買う、を基本にする）
  ①でたらめな日：364日のうち でたらめな20%の日に、1日じゅう売り切れ
  ②客の多い日の午後から：土日は90%、平日は10%の日に、13〜18時のどこか（等しい確からしさ）から閉店まで売り切れ
数え方：（い）全部のかご（う）売り切れのあった日をまるごと除く（え）B が棚にあった時間のかごだけ
「本当の強さ」は、同じ乱数で売り切れがなかったときの値（作成者が置いた、売り切れの前のかご）。
確かめ：売り切れの重さ3通り × A の土日・夕方への寄り方3通り × B がないと A もやめる客の割合（0・50%）＝18通り、各8回
（A と B だけを作り直す）。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1430
SRC = "架空のスーパーの1年分のかご（作成者が置いた売れやすさ・結びつき・売り切れからの乱数、seed 1430）"
ITEMS = ["牛乳", "卵", "食パン", "お茶", "豆腐", "納豆", "バナナ", "おにぎり", "玉ねぎ", "にんじん",
         "キャベツ", "弁当", "ヨーグルト", "鶏肉", "豚肉", "じゃがいも", "コーヒー", "ねぎ", "トマト", "菓子パン",
         "ひき肉", "きゅうり", "炭酸飲料", "ハム", "チーズ", "サンドイッチ", "ほうれん草", "もやし", "しょうゆ", "みそ",
         "ポテトチップス", "アイス", "りんご", "鮭", "うどん", "ソーセージ", "バター", "ジャム", "カレールー", "焼きそば麺",
         "マヨネーズ", "ケチャップ", "米", "パスタ", "パスタソース", "しめじ", "大根", "白菜", "ちくわ", "こんにゃく",
         "ごま油", "小麦粉", "砂糖", "塩", "わかめ", "かまぼこ", "焼き肉のたれ", "牛肉", "ラップ", "洗剤"]
V = len(ITEMS)
IDX = {n: i for i, n in enumerate(ITEMS)}
A, B = IDX["焼き肉のたれ"], IDX["牛肉"]
OTHER_PAIRS = [("食パン", "バター"), ("豆腐", "ねぎ"), ("カレールー", "じゃがいも"), ("焼きそば麺", "キャベツ"), ("パスタ", "パスタソース")]
OP = [(IDX[a], IDX[b]) for a, b in OTHER_PAIRS]
P_ADD_AB, P_ADD_OTHER = 0.5, 0.35
PA, PB = 0.03, 0.05
WA_BASE, HA_BASE = 2.0, 1.5
DAYS = 364
WEEKDAY_N, WEEKEND_N = 300, 500
HOURS = np.arange(9, 21)
HW = np.where((HOURS >= 16) & (HOURS <= 19), 1.6, 1.0); HW = HW / HW.sum()
P_BASE = 0.3 / np.arange(1, V + 1) ** 0.6
P_BASE[A], P_BASE[B] = PA, PB
MINC = 30
RANDOM_DAY_SHARE = 0.2
SOLD = {"軽い": (0.5, 0.05), "基本": (0.9, 0.10), "重い": (1.0, 0.30)}  # 土日・平日に午後から売り切れる日の割合
CONC = {"寄りなし": (1.0, 1.0), "基本": (WA_BASE, HA_BASE), "強い": (3.0, 2.0)}  # A の土日・夕方の倍率
SKIPS = [0.0, 0.5]
REPS = 8


def r(x, d=3):
    return round(float(x), d) + 0.0


def calendar(rng):
    day = np.concatenate([np.full(WEEKEND_N if d % 7 in (5, 6) else WEEKDAY_N, d) for d in range(DAYS)])
    weekend = (day % 7 >= 5)
    hour = rng.choice(HOURS, len(day), p=HW)
    return day, weekend, hour


def stock_out(rng, day, hour, pattern, sold=SOLD["基本"]):
    """かごごとに、B が棚になかったか。日ごとの売り切れの始まりの時刻も返す（売り切れのない日は 99）"""
    start = np.full(DAYS, 99)
    if pattern == "random":
        start[rng.random(DAYS) < RANDOM_DAY_SHARE] = 0
    elif pattern == "busy":
        we = (np.arange(DAYS) % 7 >= 5)
        p = np.where(we, sold[0], sold[1])
        hit = rng.random(DAYS) < p
        start[hit] = rng.integers(13, 19, hit.sum())
    return hour >= start[day], start


def focal(rng, weekend, hour, wa, ha):
    """A と B だけを作る（売り切れの前）"""
    n = len(weekend)
    pa = PA * np.where(weekend, wa, 1.0) * np.where(hour >= 16, ha, 1.0)
    xa = rng.random(n) < pa
    xb = rng.random(n) < PB
    xb |= xa & ~xb & (rng.random(n) < P_ADD_AB)
    return xa, xb


def apply_out(rng, xa, xb, out, skip):
    """棚に B がない時間のかごから B を取る。B も買うつもりだった A の客のうち skip の割合は A もやめる"""
    xa2, xb2 = xa.copy(), xb.copy()
    lost = out & xb
    xb2[lost] = False
    drop = lost & xa & (rng.random(len(xa)) < skip)
    xa2[drop] = False
    return xa2, xb2


def ab_stats(xa, xb, keep=None):
    if keep is not None:
        xa, xb = xa[keep], xb[keep]
    n, na, nb, nab = len(xa), xa.sum(), xb.sum(), (xa & xb).sum()
    return dict(baskets=int(n), A=int(na), B=int(nb), both=int(nab), given_A_to_B=nab / na, given_B_to_A=nab / nb, boost=nab * n / (na * nb))


def all_pairs(X, keep=None):
    Y = (X if keep is None else X[keep]).astype(np.float64)
    n = len(Y); c = Y.sum(0); co = Y.T @ Y
    return co, co / c[:, None], co * n / np.outer(c, c)


def main():
    rng = np.random.default_rng(SEED)
    day, weekend, hour = calendar(rng)
    n = len(day)
    X = rng.random((n, V)) < P_BASE[None, :]
    X[:, A] = rng.random(n) < PA * np.where(weekend, WA_BASE, 1.0) * np.where(hour >= 16, HA_BASE, 1.0)
    for a, b in OP:
        X[:, b] |= X[:, a] & ~X[:, b] & (rng.random(n) < P_ADD_OTHER)
    X[:, B] |= X[:, A] & ~X[:, B] & (rng.random(n) < P_ADD_AB)
    true = ab_stats(X[:, A], X[:, B])
    co0, given0, boost0 = all_pairs(X)
    rows, ranks = [], []
    outs = {}
    for pat, lab in [("random", "①でたらめな日に1日じゅう"), ("busy", "②客の多い日の午後から")]:
        out, start = stock_out(rng, day, hour, pat)
        outs[pat] = (out, start)
        xa2, xb2 = apply_out(rng, X[:, A], X[:, B], out, 0.0)
        Xs = X.copy(); Xs[:, A], Xs[:, B] = xa2, xb2
        outday = np.isin(day, np.where(start < 99)[0])
        for cnt, keep in [("（い）全部のかご", None), ("（う）売り切れのあった日を除く", ~outday), ("（え）棚にあった時間だけ", ~out)]:
            s = ab_stats(xa2, xb2, keep)
            rows.append(dict(pattern=lab, counting=cnt, **{k: (r(v) if isinstance(v, float) else v) for k, v in s.items()},
                             given_ratio_to_true=r(s["given_A_to_B"] / true["given_A_to_B"]), boost_ratio_to_true=r(s["boost"] / true["boost"])))
        co, given, boost = all_pairs(Xs)
        el = np.triu(co >= MINC, 1)
        lv = np.where(el, boost, -1).ravel()
        rank_boost = int((lv > boost[min(A, B), max(A, B)]).sum()) + 1
        rank_given = int((np.delete(given[A], A) > given[A, B]).sum()) + 1
        ranks.append(dict(pattern=lab, out_basket_share=r(out.mean()), out_basket_share_weekend=r(out[weekend].mean()),
                          out_basket_share_weekday=r(out[~weekend].mean()), out_basket_share_among_A=r(out[X[:, A]].mean()),
                          out_days=int((start < 99).sum()), rank_boost_all_pairs=rank_boost, rank_given_from_A=rank_given))
    el0 = np.triu(co0 >= MINC, 1); lv0 = np.where(el0, boost0, -1).ravel()
    ranks.insert(0, dict(pattern="売り切れなし（本当）", out_basket_share=0.0, out_basket_share_weekend=0.0, out_basket_share_weekday=0.0,
                         out_basket_share_among_A=0.0, out_days=0,
                         rank_boost_all_pairs=int((lv0 > boost0[min(A, B), max(A, B)]).sum()) + 1,
                         rank_given_from_A=int((np.delete(given0[A], A) > given0[A, B]).sum()) + 1))
    rows.insert(0, dict(pattern="売り切れなし（本当）", counting="（い）全部のかご", **{k: (r(v) if isinstance(v, float) else v) for k, v in true.items()},
                        given_ratio_to_true=1.0, boost_ratio_to_true=1.0))
    main_t = pd.DataFrame(rows); main_t.to_csv(RES / "focal_pair.csv", index=False)
    ranks = pd.DataFrame(ranks); ranks.to_csv(RES / "rank_and_exposure.csv", index=False)
    # 棚に B があったかごの割合（全部のかご・A があるかご）
    out_r = outs["random"][0]; out_b = outs["busy"][0]
    e_all_r, e_A_r = 1 - out_r.mean(), 1 - out_r[X[:, A]].mean()
    e_all_b, e_A_b = 1 - out_b.mean(), 1 - out_b[X[:, A]].mean()
    # 日ごとの記録（data）
    st = outs["busy"][1]
    daily = pd.DataFrame({"day": np.arange(1, DAYS + 1), "weekend": (np.arange(DAYS) % 7 >= 5),
                          "busy_pattern_soldout_from": np.where(st < 99, st, -1),
                          "random_pattern_soldout_all_day": outs["random"][1] < 99,
                          "baskets": np.bincount(day, minlength=DAYS),
                          "A_baskets_before": np.bincount(day, weights=X[:, A], minlength=DAYS).astype(int),
                          "both_before": np.bincount(day, weights=X[:, A] & X[:, B], minlength=DAYS).astype(int)})
    daily.to_csv(DATA / "days.csv", index=False)
    # 時間帯ごと（②）
    xa2, xb2 = apply_out(np.random.default_rng(SEED + 1), X[:, A], X[:, B], out_b, 0.0)
    hrows = []
    for we in [False, True]:
        for h in HOURS:
            k = (weekend == we) & (hour == h)
            hrows.append(dict(weekend=we, hour=int(h), baskets=int(k.sum()), A_share=r(X[k, A].mean()), B_shelf_share=r(1 - out_b[k].mean()),
                              given_before=r((X[k, A] & X[k, B]).sum() / X[k, A].sum()), given_after=r((xa2[k] & xb2[k]).sum() / xa2[k].sum())))
    hours_t = pd.DataFrame(hrows); hours_t.to_csv(RES / "by_hour_busy.csv", index=False)

    # 確かめ：18通り×8回（A と B だけ）
    grid = []
    for sk, sold in SOLD.items():
        for ck, (wa, ha) in CONC.items():
            for skip in SKIPS:
                acc = []
                for rep in range(REPS):
                    xa, xb = focal(rng, weekend, hour, wa, ha)
                    t = ab_stats(xa, xb)
                    out, start = stock_out(rng, day, hour, "busy", sold)
                    a2, b2 = apply_out(rng, xa, xb, out, skip)
                    s = ab_stats(a2, b2); s3 = ab_stats(a2, b2, ~out)
                    acc.append(dict(out_share=out.mean(), given_ratio_all=s["given_A_to_B"] / t["given_A_to_B"], boost_ratio_all=s["boost"] / t["boost"],
                                    given_ratio_shelf=s3["given_A_to_B"] / t["given_A_to_B"], boost_ratio_shelf=s3["boost"] / t["boost"]))
                a = pd.DataFrame(acc).mean()
                grid.append(dict(soldout=sk, weekend_soldout_share=sold[0], weekday_soldout_share=sold[1], A_concentration=ck, A_weekend_mult=wa,
                                 A_evening_mult=ha, skip_A_share=skip, **{k: r(v) for k, v in a.items()}))
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)

    mt = main_t.set_index(["pattern", "counting"])
    out = dict(baskets=int(n), true=dict(given_A_to_B=r(true["given_A_to_B"]), given_B_to_A=r(true["given_B_to_A"]), boost=r(true["boost"]), both=true["both"]),
               random_shelf_share_all=r(e_all_r), random_shelf_share_A=r(e_A_r),
               busy_shelf_share_all=r(e_all_b), busy_shelf_share_A=r(e_A_b),
               grid_boost_ratio_all_range=[r(grid.boost_ratio_all.min()), r(grid.boost_ratio_all.max())],
               grid_given_ratio_all_range=[r(grid.given_ratio_all.min()), r(grid.given_ratio_all.max())],
               grid_boost_ratio_shelf_range=[r(grid.boost_ratio_shelf.min()), r(grid.boost_ratio_shelf.max())],
               grid_given_ratio_shelf_range=[r(grid.given_ratio_shelf.min()), r(grid.given_ratio_shelf.max())],
               grid_out_share_range=[r(grid.out_share.min()), r(grid.out_share.max())],
               grid_no_concentration_skip0_boost_ratio_range=[r(grid[(grid.A_concentration == "寄りなし") & (grid.skip_A_share == 0)].boost_ratio_all.min()),
                                                             r(grid[(grid.A_concentration == "寄りなし") & (grid.skip_A_share == 0)].boost_ratio_all.max())],
               minc=MINC)
    with open(RES / "a1430_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：本当の強さとの比（2つの売り切れ方 × 3つの数え方）
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for k, (pat, ttl) in enumerate([("①でたらめな日に1日じゅう", "①でたらめな日に1日じゅう売り切れ"), ("②客の多い日の午後から", "②客の多い日の午後から売り切れ")]):
        d = main_t[main_t.pattern == pat]
        x = np.arange(len(d))
        ax[k].bar(x - 0.2, d.given_ratio_to_true, 0.38, color=ORANGE, label="「Aを買ったかごのうちBも」の割合")
        ax[k].bar(x + 0.2, d.boost_ratio_to_true, 0.38, color=BLUE, label="持ち上げの度合い")
        for xx, a, b in zip(x, d.given_ratio_to_true, d.boost_ratio_to_true):
            ax[k].text(xx - 0.2, a + 0.015, f"{a:.3f}", ha="center", fontsize=7.5)
            ax[k].text(xx + 0.2, b + 0.015, f"{b:.3f}", ha="center", fontsize=7.5)
        ax[k].axhline(1, color=INK, lw=0.8, ls=":")
        ax[k].set_xticks(x); ax[k].set_xticklabels(["（い）\n全部の\nかご", "（う）\n売り切れの\nあった日を除く", "（え）\n棚にあった\n時間だけ"], fontsize=8)
        ax[k].set_title(ttl, fontsize=10.5)
        ax[k].set_ylim(0, 1.2)
    ax[0].set_ylabel("売り切れがなかったときとの比")
    ax[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("焼き肉のたれ→牛肉：売り切れの入れ方と数え方で、弱く見える分が違う", fontsize=12)
    save(fig, "a1430_ratio.png", SRC)

    # 図2：②の時間帯ごとの棚にあった割合と A の割合（土日）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for we, col, lab in [(False, GRAY, "平日"), (True, ORANGE, "土日")]:
        d = hours_t[hours_t.weekend == we]
        ax.plot(d.hour, d.B_shelf_share * 100, color=col, marker="o", label=f"{lab}：牛肉が棚にあったかごの割合")
    ax.set_ylim(0, 105); ax.set_ylabel("%"); ax.set_xticks(HOURS); ax.set_xticklabels([f"{h}時" for h in HOURS], fontsize=8)
    ax2 = ax.twinx()
    for we, col, lab in [(False, GRAY, "平日"), (True, ORANGE, "土日")]:
        d = hours_t[hours_t.weekend == we]
        ax2.bar(d.hour + (0.2 if we else -0.2), d.A_share * 100, 0.38, color=col, alpha=0.35, label=f"{lab}：焼き肉のたれがあるかごの割合")
    ax2.set_ylim(0, hours_t.A_share.max() * 100 * 2.2); ax2.set_ylabel("焼き肉のたれがあるかごの割合（%、棒）")
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title("②：たれがよく売れる土日の夕方ほど、牛肉が棚にない")
    save(fig, "a1430_by_hour.png", SRC, y=-0.13)

    # 図3：18通りの持ち上げの度合いの比（全部のかご）
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.3), sharey=True)
    for k, sk in enumerate(SOLD):
        g = grid[grid.soldout == sk]
        x = np.arange(len(CONC))
        for dx, skip, col, lab in [(-0.2, 0.0, BLUE, "Bがなくても Aは買う"), (0.2, 0.5, ORANGE, "Bも買うつもりだった Aの客の50%は Aもやめる")]:
            v = [g[(g.A_concentration == c) & (g.skip_A_share == skip)].boost_ratio_all.iloc[0] for c in CONC]
            axs[k].bar(x + dx, v, 0.38, color=col, label=lab)
            for xx, vv in zip(x, v):
                axs[k].text(xx + dx, vv + 0.01, f"{vv:.3f}", ha="center", fontsize=7.5)
        axs[k].axhline(1, color=INK, lw=0.8, ls=":")
        axs[k].set_xticks(x); axs[k].set_xticklabels(list(CONC), fontsize=8.5); axs[k].set_xlabel("たれの土日・夕方への寄り", fontsize=8.5)
        axs[k].set_title(f"売り切れ：{sk}（土日{int(SOLD[sk][0]*100)}%・平日{int(SOLD[sk][1]*100)}%の日）", fontsize=9.5)
        axs[k].set_ylim(0, 1.2)
    axs[0].set_ylabel("持ち上げの度合い（全部のかご）÷本当")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    fig.suptitle("18通り（各8回の平均）：たれが土日・夕方に寄るほど、全部のかごの持ち上げの度合いは小さく出た", fontsize=11)
    save(fig, "a1430_grid.png", SRC, y=-0.07)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print(main_t.to_string()); print(ranks.to_string()); print(grid.to_string())


if __name__ == "__main__":
    main()
