"""1480 課題の文に画面のボタンの言葉をそのまま書くと、言葉の分かりにくさから来る問題は、何割見つからなくなるのか？（架空のデータ）

作成者が置いた架空の店の予約のアプリ（席の予約。名前・電話番号などの個人の情報は架空の値を入れる決まり）。
・課題は4つ（席を取る・日を変える・取り消す・人数を変える）。課題ごとに使いにくい所（問題）が6つ、合わせて24
・そのうち8つ（課題ごとに2つ）は「言葉の問題」：ボタンや見出しの言葉が分かりにくい（例：「仮押さえ」と「確定」の違いが分からない）
  残りの16は配置・入力・手順の問題
・問題ごとに、1人が出会う確率 p（右に長い分布から引いた。平均0.22ほど、0.03〜0.7で切る）と、
  出会うと先へ進めなくなる割合 s（平均0.25ほど）を置いた
・人の違いは「1人ずつの出会いやすさの揺れ」u だけ（対数の散らばり0.3、平均1）。出会う確率は p×u（0.95で切る）
課題の文：
 ①ふつうの言葉で書く（例：「来週の火曜の夜に、2人で席を取ってください」）
 ②ボタンの言葉をそのまま書く（例：「『空き枠をさがす』を押し、『仮押さえ』を選んでから『確定する』を押してください」）
   ②では、言葉の問題8つのうち、そのボタンの言葉が課題の文に出てくる6つ（基本、c＝0.75）で、出会う確率が h 倍（基本0.15）になる
   （文に答えが書いてあるので、言葉で迷わない）。ほかの問題は①と同じ。
 先へ進めなくなったら、進め方を教えて続けてもらう（その課題は成功に数えない）。
数えるもの：5人（1〜20人）で、言葉の問題・ほかの問題それぞれの見つかった割合、課題の成功率（先へ進めなくならずにやり終えた割合）。20,000回。
式：u の揺れなしなら、問題1つが n 人で見つかる確率は 1−(1−p)^n（②の言葉の問題は 1−(1−h×p)^n）。
確かめ：h（0・0.15・0.4）× c（0.5・0.75・1.0）× 言葉の問題の数（4・8・12）の27通り、各20,000回。
seed 1480
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN

SEED = 1480
SRC = "架空の店の予約のアプリ（作成者が置いた問題・出会う確率・課題の文の効き方からの乱数、seed 1480）"
TASKS = ["席を取る", "日を変える", "取り消す", "人数を変える"]
PER = 6
NP = len(TASKS) * PER
SIG_U = 0.3
NMAX = 20
TRIALS = 20000
BASE = {"h": 0.15, "c": 0.75, "nword": 8}


def r(x, d=3):
    return round(float(x), d) + 0.0


def setup(rng):
    p = np.clip(rng.beta(1.3, 5.0, NP), 0.03, 0.7)
    s = np.clip(rng.beta(1.5, 4.0, NP), 0.02, 0.9)
    task = np.repeat(np.arange(len(TASKS)), PER)
    # 言葉の問題にする順（課題ごとに1つずつ回して選ぶ）と、課題の文に言葉が出てくる順
    perm = np.array([rng.permutation(PER) for _ in TASKS])
    word_order = [t * PER + perm[t, j] for j in range(PER) for t in range(len(TASKS))]
    return p, s, task, np.array(word_order)


def kinds(word_order, nword, c):
    is_word = np.zeros(NP, bool); is_word[word_order[:nword]] = True
    covered = np.zeros(NP, bool); covered[word_order[:int(round(nword * c))]] = True
    return is_word, covered


def simulate(rng, p, s, task, is_word, covered, h, nmax, trials, sig_u=SIG_U):
    u = np.exp(rng.normal(0, sig_u, (trials, nmax, 1)) - sig_u ** 2 / 2)
    U = rng.random((trials, nmax, NP))
    V = rng.random((trials, nmax, NP))
    out = {}
    for lab, mult in [("plain", np.ones(NP)), ("button", np.where(covered, h, 1.0))]:
        q = np.minimum(p * mult * u, 0.95)
        hit = U < q                                          # 同じ乱数を使い、①と②で違うのは確率だけ
        stop = hit & (V < s)
        found = np.maximum.accumulate(hit, axis=1)
        succ = np.stack([~stop[:, :, task == t].any(axis=2) for t in range(len(TASKS))], axis=2)
        out[lab] = {"word_share": found[:, :, is_word].mean(axis=(0, 2)), "other_share": found[:, :, ~is_word].mean(axis=(0, 2)),
                    "all_share": found.mean(axis=(0, 2)), "word_found": found[:, :, is_word].sum(axis=2).mean(axis=0),
                    "success5": succ[:, :5].mean(), "success_task5": succ[:, :5].mean(axis=(0, 1)),
                    "word_found5_dist": found[:, 4, is_word].sum(axis=1)}
    return out


def main():
    rng = np.random.default_rng(SEED)
    p, s, task, word_order = setup(rng)
    is_word, covered = kinds(word_order, BASE["nword"], BASE["c"])

    o = simulate(rng, p, s, task, is_word, covered, BASE["h"], NMAX, TRIALS)
    A, B = o["plain"], o["button"]
    rows = []
    for n in range(1, NMAX + 1):
        i = n - 1
        rows.append({"people": n, "plain_word_share_pct": r(A["word_share"][i] * 100, 2), "button_word_share_pct": r(B["word_share"][i] * 100, 2),
                     "plain_other_share_pct": r(A["other_share"][i] * 100, 2), "button_other_share_pct": r(B["other_share"][i] * 100, 2),
                     "plain_all_share_pct": r(A["all_share"][i] * 100, 2), "button_all_share_pct": r(B["all_share"][i] * 100, 2),
                     "plain_word_found": r(A["word_found"][i], 2), "button_word_found": r(B["word_found"][i], 2)})
    bydf = pd.DataFrame(rows)
    bydf.to_csv(RES / "by_people.csv", index=False)

    # ②で、①の5人と同じだけ言葉の問題を見つけるのに要る人数
    target = A["word_share"][4]
    need = np.where(B["word_share"] >= target)[0]
    need_people = int(need[0] + 1) if len(need) else None

    # 式（u の揺れなし）
    def f_share(mult, n, mask):
        return float(np.mean(1 - (1 - np.minimum(p * mult, 0.95)[mask]) ** n))
    mult_b = np.where(covered, BASE["h"], 1.0)
    o0 = simulate(rng, p, s, task, is_word, covered, BASE["h"], 5, TRIALS, sig_u=0.0)
    formula = {"plain_word_share5_pct": r(f_share(np.ones(NP), 5, is_word) * 100, 2), "button_word_share5_pct": r(f_share(mult_b, 5, is_word) * 100, 2),
               "sim_no_spread_plain_word_share5_pct": r(o0["plain"]["word_share"][4] * 100, 2), "sim_no_spread_button_word_share5_pct": r(o0["button"]["word_share"][4] * 100, 2)}

    # 確かめ 27通り
    grows = []
    for h in [0.0, 0.15, 0.4]:
        for c in [0.5, 0.75, 1.0]:
            for nw in [4, 8, 12]:
                iw, cv = kinds(word_order, nw, c)
                g = simulate(rng, p, s, task, iw, cv, h, 5, TRIALS)
                a, b = g["plain"], g["button"]
                grows.append({"h": h, "covered_share": c, "word_problems": nw,
                              "plain_word_share5_pct": r(a["word_share"][4] * 100, 2), "button_word_share5_pct": r(b["word_share"][4] * 100, 2),
                              "word_missed_more_pct": r((1 - b["word_found"][4] / a["word_found"][4]) * 100, 2),
                              "plain_all_share5_pct": r(a["all_share"][4] * 100, 2), "button_all_share5_pct": r(b["all_share"][4] * 100, 2),
                              "all_share_drop_pts": r((a["all_share"][4] - b["all_share"][4]) * 100, 2),
                              "plain_success5_pct": r(a["success5"] * 100, 2), "button_success5_pct": r(b["success5"] * 100, 2)})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)

    # データ
    pd.DataFrame({"problem_id": [f"P{i+1:02d}" for i in range(NP)], "task": [TASKS[t] for t in task],
                  "kind": np.where(is_word, "言葉", "ほか（配置・入力・手順）"), "word_in_task_text": covered.astype(int),
                  "meet_prob": np.round(p, 4), "stop_share": np.round(s, 4)}).to_csv(DATA / "problems.csv", index=False)

    i5 = 4
    word_missed = (1 - B["word_found"][i5] / A["word_found"][i5]) * 100
    res = {"setup": {"problems": NP, "word_problems": int(is_word.sum()), "word_in_task_text": int(covered.sum()), "h": BASE["h"],
                     "person_spread_log_sd": SIG_U, "trials": TRIALS, "mean_meet_prob": r(p.mean(), 4), "mean_stop_share": r(s.mean(), 4)},
           "people5": {"plain_word_found": r(A["word_found"][i5], 2), "button_word_found": r(B["word_found"][i5], 2),
                       "word_missed_more_pct": r(word_missed, 2),
                       "plain_word_share_pct": r(A["word_share"][i5] * 100, 2), "button_word_share_pct": r(B["word_share"][i5] * 100, 2),
                       "plain_other_share_pct": r(A["other_share"][i5] * 100, 2), "button_other_share_pct": r(B["other_share"][i5] * 100, 2),
                       "plain_all_share_pct": r(A["all_share"][i5] * 100, 2), "button_all_share_pct": r(B["all_share"][i5] * 100, 2),
                       "plain_success_pct": r(A["success5"] * 100, 2), "button_success_pct": r(B["success5"] * 100, 2),
                       "all_share_drop_pts": r((A["all_share"][i5] - B["all_share"][i5]) * 100, 2), "success_rise_pts": r((B["success5"] - A["success5"]) * 100, 2),
                       "plain_word_found_zero_pct": r((A["word_found5_dist"] == 0).mean() * 100, 2),
                       "button_word_found_zero_pct": r((B["word_found5_dist"] == 0).mean() * 100, 2),
                       "button_word_found_le2_pct": r((B["word_found5_dist"] <= 2).mean() * 100, 2),
                       "plain_word_found_le2_pct": r((A["word_found5_dist"] <= 2).mean() * 100, 2)},
           "success_by_task_5people": {TASKS[t]: {"plain_pct": r(A["success_task5"][t] * 100, 2), "button_pct": r(B["success_task5"][t] * 100, 2)} for t in range(len(TASKS))},
           "people20": {"plain_word_share_pct": r(A["word_share"][19] * 100, 2), "button_word_share_pct": r(B["word_share"][19] * 100, 2)},
           "button_people_to_match_plain5_word_share": need_people,
           "formula_word_share_5people": formula,
           "grid_range": {"word_missed_more_pct": [r(grid.word_missed_more_pct.min(), 2), r(grid.word_missed_more_pct.max(), 2)],
                          "all_share_drop_pts": [r(grid.all_share_drop_pts.min(), 2), r(grid.all_share_drop_pts.max(), 2)],
                          "success_rise_pts": [r((grid.button_success5_pct - grid.plain_success5_pct).min(), 2), r((grid.button_success5_pct - grid.plain_success5_pct).max(), 2)]}}
    with open(RES / "a1480_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：5人で見つかった割合（問題の種類ごと）
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    lab = ["言葉の問題（8）", "ほかの問題（16）", "全部（24）"]
    va = [A["word_share"][i5], A["other_share"][i5], A["all_share"][i5]]
    vb = [B["word_share"][i5], B["other_share"][i5], B["all_share"][i5]]
    xx = np.arange(3); w = 0.38
    ax.bar(xx - w / 2, np.array(va) * 100, w, color=BLUE, label="①ふつうの言葉の課題文")
    ax.bar(xx + w / 2, np.array(vb) * 100, w, color=ORANGE, label="②ボタンの言葉をそのまま書いた課題文")
    for i in range(3):
        ax.text(xx[i] - w / 2, va[i] * 100 + 1.2, f"{va[i]*100:.2f}%", ha="center", fontsize=9)
        ax.text(xx[i] + w / 2, vb[i] * 100 + 1.2, f"{vb[i]*100:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(lab); ax.set_ylim(0, 100)
    ax.set_ylabel("5人で見つかった割合（%、平均）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("課題文にボタンの言葉を書くと、言葉の問題だけが見つかりにくくなる\n（②で言葉が課題文に出るのは、言葉の問題8つのうち6つ）", fontsize=11)
    save(fig, "a1480_found.png", "出典：" + SRC + "。20,000回の平均")

    # 図2：人数と、言葉の問題の見つかった割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = bydf.people
    ax.plot(x, bydf.plain_word_share_pct, "o-", color=BLUE, ms=4, label="①ふつうの言葉の課題文")
    ax.plot(x, bydf.button_word_share_pct, "s-", color=ORANGE, ms=4, label="②ボタンの言葉をそのまま書いた課題文")
    ax.axhline(A["word_share"][4] * 100, color=GRAY, lw=0.9, ls="--")
    ax.text(20, A["word_share"][4] * 100 + 1.5, f"①の5人（{A['word_share'][4]*100:.2f}%）", ha="right", fontsize=9, color=GRAY)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_ylim(0, 100)
    ax.set_xlabel("参加した人数"); ax.set_ylabel("言葉の問題の見つかった割合（%、平均）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("②では人を増やしても、言葉の問題は①の5人に届かない", fontsize=12)
    save(fig, "a1480_people.png", "出典：" + SRC + "。各20,000回")

    # 図3：27通り
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharex=True)
    labs = [f"h={h}\nc={c}" for h in [0.0, 0.15, 0.4] for c in [0.5, 0.75, 1.0]]
    xx = np.arange(9)
    for nw, mk, col in zip([4, 8, 12], ["o", "s", "^"], [GREEN, BLUE, ORANGE]):
        g = grid[grid.word_problems == nw]
        axes[0].plot(xx, g.word_missed_more_pct, mk, color=col, ms=6, label=f"言葉の問題{nw}つ（全部24）")
        axes[1].plot(xx, g.all_share_drop_pts, mk, color=col, ms=6, label=f"言葉の問題{nw}つ（全部24）")
    axes[0].set_ylim(0, 110); axes[0].set_ylabel("言葉の問題の見つかった数の減り（%）")
    axes[1].set_ylim(0, 110); axes[1].set_ylabel("全部の問題の見つかった割合の下がり（ポイント）")
    for ax in axes:
        ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=7.5)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[0].set_title("言葉の問題の減り", fontsize=11); axes[1].set_title("全部の問題の割合の下がり", fontsize=11)
    fig.supxlabel("h：課題文に言葉が出るときの出会う確率の倍率　c：言葉の問題のうち課題文に言葉が出る割合", fontsize=9.5)
    fig.suptitle(f"27通り：言葉の問題は{grid.word_missed_more_pct.min():.2f}〜{grid.word_missed_more_pct.max():.0f}%減り、全部の割合は{grid.all_share_drop_pts.min():.2f}〜{grid.all_share_drop_pts.max():.2f}ポイント下がった", fontsize=11.5, y=1.02)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "a1480_grid.png", "出典：" + SRC + "。5人、各20,000回", y=-0.03)


if __name__ == "__main__":
    main()
