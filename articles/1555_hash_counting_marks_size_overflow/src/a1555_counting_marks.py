"""1555 印の表を、印ではなく数を数える形にして消せるようにすると、同じ誤りの割合にするのに表は何倍の大きさが要り、数が上限にあふれる枠はどれだけ出るのか？（架空のデータ）

企画63の共通の場：あるかないかを確かめる印の表。枠1万個、1つの鍵に印を付ける関数の数3、入れる鍵1,000個。
鍵ごとの印の場所は、関数ごとに乱数で引いた場所と見なす。誤って「ある」の割合は、入れていない別の鍵1万個で確かめる。
数を数える形：枠ごとに「何個の鍵がここに印を付けたか」を数え、消すときは1ずつ引く。1つの枠に使う桁（2・3・4桁の2進数）で上限が決まる。
入れて消すくり返し：1,000個を入れたあと、入っている鍵を1つでたらめに消して新しい鍵を1つ入れるのを10万回。
1,000回（乱数の種を固定）。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1555
SRC = "出典：架空のプログラムの中の印の表（作成者が置いた印の場所の乱数、seed 1555）"
M, K, N, N_TEST, REPS = 10000, 3, 1000, 10000, 1000
STEPS, EVERY = 100_000, 10_000
# 方式：(名前, 上限, 消し方)  消し方 0=消さない 1=上限で止まった枠は引かない 2=上限でも引く 3=印を0に戻す
VARIANTS = [("数える形・上限なし", 1_000_000, 1),
            ("数える形・2桁（上限3）・止まった枠は引かない", 3, 1),
            ("数える形・3桁（上限7）・止まった枠は引かない", 7, 1),
            ("数える形・4桁（上限15）・止まった枠は引かない", 15, 1),
            ("数える形・2桁（上限3）・上限でも引く", 3, 2),
            ("数える形・3桁（上限7）・上限でも引く", 7, 2),
            ("数える形・4桁（上限15）・上限でも引く", 15, 2),
            ("印の表・消すときに印を0に戻す", 1, 3),
            ("印の表・消さずに入れ続ける", 1, 0)]
SHORT = ["上限なし", "2桁・止める", "3桁・止める", "4桁・止める", "2桁・引く", "3桁・引く", "4桁・引く",
         "印・0に戻す", "印・消さない"]
BITS = [None, 2, 3, 4, 2, 3, 4, 1, 1]


@njit(cache=False)
def measure(cnt, test, cur):
    t = test.shape[0]; fp = 0
    for i in range(t):
        ok = True
        for j in range(test.shape[1]):
            if cnt[test[i, j]] == 0:
                ok = False
                break
        if ok:
            fp += 1
    fn = 0
    for i in range(cur.shape[0]):
        for j in range(cur.shape[1]):
            if cnt[cur[i, j]] == 0:
                fn += 1
                break
    return fp, fn


@njit(cache=False)
def run(init, newpos, delidx, test, m, cap, mode, every):
    """戻り値：区切りごとの [誤って「ある」の数, 入っているのに「ない」の数, 上限にある枠の数, あふれた足し算の数]"""
    cnt = np.zeros(m, np.int32)
    cur = init.copy()
    over = 0
    for i in range(cur.shape[0]):
        for j in range(cur.shape[1]):
            p = cur[i, j]
            if cnt[p] < cap:
                cnt[p] += 1
            else:
                over += 1
    steps = newpos.shape[0]
    nck = steps // every + 1
    out = np.zeros((nck, 4), np.int64)
    fp, fn = measure(cnt, test, cur)
    out[0, 0] = fp; out[0, 1] = fn; out[0, 2] = (cnt >= cap).sum(); out[0, 3] = over
    c = 1
    for s in range(steps):
        d = delidx[s]
        if mode != 0:
            for j in range(cur.shape[1]):
                p = cur[d, j]
                if mode == 1:
                    if cnt[p] > 0 and cnt[p] < cap:
                        cnt[p] -= 1
                elif mode == 2:
                    if cnt[p] > 0:
                        cnt[p] -= 1
                else:
                    cnt[p] = 0
        for j in range(cur.shape[1]):
            p = newpos[s, j]
            cur[d, j] = p
            if cnt[p] < cap:
                cnt[p] += 1
            else:
                over += 1
        if (s + 1) % every == 0:
            fp, fn = measure(cnt, test, cur)
            out[c, 0] = fp; out[c, 1] = fn; out[c, 2] = (cnt >= cap).sum(); out[c, 3] = over
            c += 1
    return out


def formula(m, n, k):
    return (1 - (1 - 1 / m) ** (k * n)) ** k


def main():
    rng = np.random.default_rng(SEED)
    nck = STEPS // EVERY + 1
    res = np.zeros((len(VARIANTS), REPS, nck, 4), np.int64)
    maxval = np.zeros(REPS, np.int64)
    over_fresh = {2: [], 3: [], 4: []}
    fp_same_mem = []
    dist = np.zeros(32)
    for r in range(REPS):
        init = rng.integers(0, M, size=(N, K)); test = rng.integers(0, M, size=(N_TEST, K))
        newpos = rng.integers(0, M, size=(STEPS, K)); delidx = rng.integers(0, N, size=STEPS)
        # 入れたばかりの表（上限なし）の数の分かれ方
        c0 = np.bincount(init.ravel(), minlength=M)
        maxval[r] = c0.max()
        dist[:c0.max() + 1] += np.bincount(c0)
        for b in (2, 3, 4):
            over_fresh[b].append(int((c0 > 2 ** b - 1).sum()))
        # 同じ記憶の量（4桁×1万＝4万）を印の表に使ったとき（同じ乱数を4倍の枠に広げる）
        ut = rng.random((N + N_TEST, K))
        big = (ut * (4 * M)).astype(np.int64)
        f, _ = measure(np.bincount(big[:N].ravel(), minlength=4 * M).astype(np.int32), big[N:], big[:N])
        fp_same_mem.append(f / N_TEST)
        for v, (_, cap, mode) in enumerate(VARIANTS):
            res[v, r] = run(init, newpos, delidx, test, M, cap, mode, EVERY)
        if r == 0:
            pd.DataFrame({"place_1": init[:, 0], "place_2": init[:, 1], "place_3": init[:, 2]}).to_csv(
                DATA / "run1_first_keys_places.csv", index_label="key_no")
            pd.DataFrame({"slot": np.arange(M), "count": c0}).to_csv(DATA / "run1_counts_after_1000.csv", index=False)

    # 入れたばかりの表
    vals = np.bincount(maxval)
    fresh = {"false_yes_pct_bit_table": round(float(res[0, :, 0, 0].mean() / N_TEST * 100), 4),
             "false_yes_pct_formula": round(formula(M, N, K) * 100, 4),
             "false_yes_pct_same_memory_bit_table_40000": round(float(np.mean(fp_same_mem) * 100), 4),
             "false_yes_pct_formula_40000": round(formula(4 * M, N, K) * 100, 4),
             "size_ratio_by_bits": {"2": 2, "3": 3, "4": 4},
             "max_count_in_table_share_pct": {str(i): round(vals[i] / REPS * 100, 1) for i in range(len(vals)) if vals[i] > 0},
             "slots_over_cap_mean": {str(b): round(float(np.mean(over_fresh[b])), 3) for b in (2, 3, 4)},
             "runs_with_slot_over_cap_pct": {str(b): round(float(np.mean(np.array(over_fresh[b]) > 0) * 100), 1)
                                              for b in (2, 3, 4)},
             "share_slots_by_count_pct": {str(i): round(float(dist[i] / (M * REPS) * 100), 4)
                                          for i in range(int(maxval.max()) + 1)}}
    rows = []
    for v, (name, cap, mode) in enumerate(VARIANTS):
        for c in range(nck):
            x = res[v, :, c]
            rows.append({"method": name, "bits_per_slot": BITS[v] if BITS[v] else "", "after_steps": c * EVERY,
                         "false_yes_pct": round(float(x[:, 0].mean() / N_TEST * 100), 4),
                         "false_yes_pct_p90": round(float(np.percentile(x[:, 0] / N_TEST * 100, 90)), 4),
                         "missed_present_pct": round(float(x[:, 1].mean() / N * 100), 4),
                         "slots_at_cap": round(float(x[:, 2].mean()), 2) if mode in (1, 2) and cap < 1000 else "",
                         "overflow_adds": round(float(x[:, 3].mean()), 2) if mode in (1, 2) and cap < 1000 else ""})
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "by_steps.csv", index=False)
    fin = tab[tab.after_steps == STEPS].copy()
    fin["memory_bits"] = [M * b if b else "" for b in BITS]
    fin["memory_ratio_to_bit_table"] = [b if b else "" for b in BITS]
    runs_any_fn = [round(float((res[v, :, -1, 1] > 0).mean() * 100), 1) for v in range(len(VARIANTS))]
    fin["runs_with_missed_pct"] = runs_any_fn
    fin.to_csv(RES / "after_100k.csv", index=False)

    main = {"setting": {"slots": M, "funcs": K, "keys": N, "test_keys": N_TEST, "runs": REPS,
                        "churn_steps": STEPS, "seed": SEED},
            "fresh": fresh,
            "after_100k": {SHORT[v]: {"false_yes_pct": float(fin.iloc[v].false_yes_pct),
                                      "missed_present_pct": float(fin.iloc[v].missed_present_pct),
                                      "runs_with_missed_pct": runs_any_fn[v],
                                      "slots_at_cap": fin.iloc[v].slots_at_cap,
                                      "overflow_adds": fin.iloc[v].overflow_adds} for v in range(len(VARIANTS))}}
    (RES / "a1555_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1, default=str))

    # 図1：大きさと誤り（入れたばかり）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = ["印の表\n1万枠×1桁", "数える形\n1万枠×2桁", "数える形\n1万枠×3桁", "数える形\n1万枠×4桁", "印の表\n4万枠×1桁"]
    mem = [1, 2, 3, 4, 4]
    fpv = [fresh["false_yes_pct_bit_table"]] * 4 + [fresh["false_yes_pct_same_memory_bit_table_40000"]]
    bars = ax.bar(range(5), mem, color=[LIGHT, ORANGE, ORANGE, ORANGE, BLUE])
    for i, (mm, f) in enumerate(zip(mem, fpv)):
        ax.text(i, mm + 0.08, f"誤り{f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0, 4.8); ax.set_ylabel("記憶の量（印の表1万枠を1とした倍）")
    ax.set_title("同じ誤りの割合のまま、数える形は桁の数だけ大きくなった（入れたばかり、1,000回）", fontsize=11.5)
    save(fig, "a1555_size.png", SRC)

    # 図2：入れて消すくり返しでの誤って「ある」の割合
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    xs = np.arange(nck) * EVERY / 10000
    for v, col, ls in [(0, GRAY, "-"), (1, ORANGE, "-"), (2, GREEN, "-"), (3, BLUE, "--")]:
        t = tab[tab.method == VARIANTS[v][0]]
        axes[0].plot(xs, t.false_yes_pct, ls, color=col, marker="o", ms=3.5, label=SHORT[v])
    axes[0].set_ylim(0, None); axes[0].set_xlabel("入れて消した回数（万回）"); axes[0].set_ylabel("誤って「ある」と出た割合（%）")
    axes[0].set_title("上限で止まった枠は引かない：2桁では誤りが増え続けた", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9)
    for v, col in [(4, ORANGE), (5, GREEN), (6, BLUE)]:
        t = tab[tab.method == VARIANTS[v][0]]
        axes[1].plot(xs, t.missed_present_pct, color=col, marker="o", ms=3.5, label=SHORT[v])
    axes[1].set_ylim(0, None); axes[1].set_xlabel("入れて消した回数（万回）"); axes[1].set_ylabel("入っているのに「ない」と出た割合（%）")
    axes[1].set_title("上限でも引く：2桁では入っている鍵を見落とした", fontsize=11)
    axes[1].legend(frameon=False, fontsize=9)
    save(fig, "a1555_churn.png", SRC)

    # 図3：10万回のあとの比べ（誤りと見落とし）
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    order = [0, 1, 2, 3, 4, 5, 6, 7]
    y = np.arange(len(order))
    fpv = [fin.iloc[v].false_yes_pct for v in order]; fnv = [fin.iloc[v].missed_present_pct for v in order]
    ax.barh(y - 0.2, fpv, 0.4, color=BLUE, label="誤って「ある」（%）")
    ax.barh(y + 0.2, fnv, 0.4, color=ORANGE, label="入っているのに「ない」（%）")
    for yi, a, b in zip(y, fpv, fnv):
        ax.text(a + 0.3, yi - 0.2, f"{a}", va="center", fontsize=8.5)
        ax.text(b + 0.3, yi + 0.2, f"{b}", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[v] for v in order]); ax.invert_yaxis()
    ax.set_xlim(0, max(max(fpv), max(fnv)) * 1.15); ax.set_xlabel("割合（%）")
    ax.set_title("10万回入れて消したあと（1,000回の平均。「印・消さない」は誤り" +
                 f"{fin.iloc[8].false_yes_pct}%で図の外）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1555_after.png", SRC)


if __name__ == "__main__":
    main()
