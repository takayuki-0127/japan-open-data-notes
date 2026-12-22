"""2979 頭の音の区切りを名簿の100人だけを見て決めると、2,000人でのいちばん多い窓口の偏りはどれだけ大きくなるのか？（受付の窓口）

共通の場（場の種2973）の2,000人に、100人の行ごとの人数から選んだ区切りを当てる。100人は来る2,000人とは別に引く。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の催しの受付（記事2979、乱数の種 2973・2979）"
M = 60.0


def band(v):
    """催しごとの値：平均、平均の幅（±1.96×標準偏差÷√回数）、1回の催しの振れ（10%点〜90%点）"""
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi, "q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9))}


def rband(fn, *cols):
    """1,000回の平均どうしの割り算と、催しを束にした引き直しの幅"""
    m, lo, hi = boot_band(fn, *cols)
    return {"mean": m, "lo": lo, "hi": hi}


def wcsv(folder, name, rows):
    ks = list(rows[0])
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, **bands):
    """幅つきの値を、csv の1行に平らに並べる"""
    r = {"setting": name}
    for k, b in bands.items():
        for z in ("mean", "lo", "hi"):
            r[f"{k}_{z}"] = b[z]
    return r


def err(b):
    return [[b["mean"] - b["lo"]], [b["hi"] - b["mean"]]]


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


class Cuts:
    """窓口 k つの全部の区切りと、来た2,000人での偏り［回×区切り］"""
    def __init__(self, k, c10):
        self.k, self.cuts = k, all_cuts(k)
        self.real = np.stack([c10 @ (self.cuts == j).T.astype(int) for j in range(k)], 0).max(0) * k / PEOPLE
        self.nominal = np.round(cut_loads(self.cuts, SHARES).max(1) * k, 6)
        self.base = self.index(SHARES)

    def index(self, weights):
        return int(np.argmin(abs(self.cuts - best_cut(self.k, weights)).sum(1)))

    def choose(self, counts):
        """行ごとの人数［回×行］から選んだ区切り：2,000人での偏り、名簿の割合で見た偏り、見た人の中での偏り"""
        i = np.array([self.index(x) for x in counts]); n = int(counts[0].sum())
        seen = np.array([cut_loads(self.cuts[j][None], x)[0].max() for j, x in zip(i, counts)]) * self.k / n
        return self.real[np.arange(len(i)), i], self.nominal[i], seen, i


def summary(name, C, counts):
    r, nom, seen, i = C.choose(counts); full = C.real[:, C.base]; best = C.nominal.min()
    return {**flat(name, roster_cut=band(full), sample_cut=band(r), increase=band(r - full), nominal=band(nom), seen=band(seen), seen_gap=band(r - seen),
                   kept_best_pct=band(100. * (nom < best + 1e-4))),
            "increase_q10": float(q_inv(r - full, .1)), "increase_q90": float(q_inv(r - full, .9)),
            "larger_pct": float(100 * (r > full).mean()), "same_pct": float(100 * (r == full).mean()), "smaller_pct": float(100 * (r < full).mean()),
            "kinds_of_cut": len(set(i.tolist()))}, r - full


def main():
    out = {"field_check": checked()}
    F = make_field(); c10 = window_counts(F["row"], 10); C6 = Cuts(6, c10)
    out["cuts"] = {"count": len(C6.cuts), "roster_cut": cut_text(C6.cuts[C6.base]), "roster_cut_nominal": float(C6.nominal[C6.base]), "best_nominal_ties": int((C6.nominal < C6.nominal.min() + 1e-4).sum())}

    by_n = []; inc = {}
    for n in (30, 100, 300, 1000):
        s, inc[n] = summary(f"{n:,}人を見る", C6, np.random.default_rng([2979, 4, n]).multinomial(n, SHARES, RUNS))
        s["people_seen"] = n; by_n.append(s)
    out["main"] = by_n[1]; out["by_people_seen"] = by_n; wcsv(RES, "by_people_seen.csv", [{**b, "setting": b["setting"].replace(",", "")} for b in by_n])
    out["first100_same_day"], _ = summary("その日に最初に来た100人を見る", C6, window_counts(F["row"][:, :100], 10))

    by_k = []
    for k in (4, 5, 6, 8):
        s = by_n[1] if k == 6 else summary("", Cuts(k, c10), np.random.default_rng([2979, 5, k]).multinomial(100, SHARES, RUNS))[0]
        by_k.append({**s, "setting": f"窓口{k}", "windows": k})
    out["by_windows"] = by_k; wcsv(RES, "by_windows.csv", by_k)

    remade = []
    for sd in (297901, 297902, 297903):
        s, _ = summary("", Cuts(6, window_counts(make_field(sd)["row"], 10)), np.random.default_rng([2979, 4, 100]).multinomial(100, SHARES, RUNS))
        remade.append({"seed": sd, **{k: s[k] for k in s if k.startswith(("roster_cut", "sample_cut", "increase"))}})
    out["remade_fields"] = remade; wcsv(RES, "remade_fields.csv", remade)
    v, c = np.unique(np.round(inc[100], 3), return_counts=True)
    wcsv(DATA, "increase_100.csv", [{"increase": float(a), "runs": int(b)} for a, b in zip(v, c)])
    finish(out, "a2979_main.json")

    # ---- 図 ----
    base = by_n[0]["roster_cut_mean"]; x = np.arange(4)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(base, color=BLUE, lw=2, label="名簿の割合どおりに決めた区切り（2,000人で）")
    for key, ls, mk, mf, lb, dy, va in (("sample_cut", "--", "s", PURPLE, "一部の人を見て決めた区切り（2,000人で）", .022, "bottom"), ("seen", ":", "o", "white", "同じ区切りを、見た人の中だけで数えた値", -.022, "top")):
        y = np.array([b[key + "_mean"] for b in by_n]); e = [[b[key + "_mean"] - b[key + "_lo"] for b in by_n], [b[key + "_hi"] - b[key + "_mean"] for b in by_n]]
        ax.plot(x, y, color=PURPLE, ls=ls, marker=mk, mfc=mf, ms=7, lw=1.8, label=lb); ax.errorbar(x, y, e, fmt="none", ecolor=INK, capsize=3, lw=1.1)
        for a, b in zip(x, y): 
            up = dy > 0 or a == 0
            ax.text(a + (.1 if a == 0 else 0), b + (abs(dy) if dy > 0 else (.0 if a == 0 else dy)), f"{round_half_up(b, 3):.3f}", ha="left" if a == 0 else "center", va="center" if (a == 0 and dy < 0) else va, fontsize=9.5)
    ax.text(3, 1.382, "青い線との差が\nあるとは言えない", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["30人", "100人", "300人", "1,000人"]); ax.set_xlabel("区切りを決めるときに見た人数"); ax.set_ylabel("いちばん多い窓口の人数（平均の何倍か）")
    ax.set_ylim(1.2, 1.72); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("見る人が少ないほど2,000人での偏りは大きく、\n見た人の中だけで数えるとそれより小さく見える")
    save(fig, "a2979_by_people_seen.png", SRC + "。窓口6つ、1,000回の平均。黒い線は平均の幅。縦の軸は1.2倍から")

    fig, ax = plt.subplots(figsize=(8, 4.4)); b = np.arange(-.3, .9, .03) - .015
    ax.hist(inc[100], bins=b, color=PURPLE, hatch="//", edgecolor="white", label="100人を見て決めた区切り")
    ax.axvline(0, color=INK, ls=":", lw=1.3); m = by_n[1]
    ax.set_xlabel("名簿の割合どおりの区切りからの、偏りの増え（倍）"); ax.set_ylabel("催しの数（1,000回のうち）")
    ax.text(.97, .72, f"大きくなった催し　{m['larger_pct']:.1f}%\n変わらない催し　{m['same_pct']:.1f}%\n小さくなった催し　{m['smaller_pct']:.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=10)
    ax.legend(frameon=False, loc="upper right"); ax.set_title("増えは催しごとに大きく違い、かえって小さくなることもある")
    save(fig, "a2979_increase_per_run.png", SRC + "。窓口6つ、1,000回。点線は増え0（真ん中の棒は0のすぐ近くの値も含む）")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for k, s in enumerate(by_k):
        for dx, key, c, h, lb in ((-.19, "roster_cut", BLUE, None, "名簿の割合どおりの区切り"), (.19, "sample_cut", PURPLE, "//", "100人を見て決めた区切り")):
            q = {z: s[f"{key}_{z}"] for z in ("mean", "lo", "hi")}
            ax.bar(k + dx, q["mean"], .36, color=c, hatch=h, edgecolor="white", label=lb if k == 0 else None); ax.errorbar(k + dx, q["mean"], err(q), color=INK, capsize=3, lw=1.2)
            ax.text(k + dx, q["hi"] + .02, f"{round_half_up(q['mean'], 3):.3f}", ha="center", fontsize=9.5)
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xticks(range(4)); ax.set_xticklabels([f"窓口{s['windows']}つ" for s in by_k]); ax.set_ylim(0, 2)
    ax.set_ylabel("いちばん多い窓口の人数（平均の何倍か）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2); ax.set_title("窓口の数を変えても、100人で決めると偏りは大きくなる")
    save(fig, "a2979_by_windows.png", SRC + "。2,000人で数えた偏り、1,000回の平均。点線は1倍")


if __name__ == "__main__":
    main()
