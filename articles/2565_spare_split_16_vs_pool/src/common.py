"""共通：フォント・保存先・企画148の共通の場（場の種2565）"""
from pathlib import Path
import logging, math, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)

# ---------------- 企画148 共通の場（場の種2565） ----------------
# 架空の予備の品（交換用の部品）を、拠点 S01〜S16 で使う。拠点ごとの1日の要る数は、でたらめに起きる回数の分布（平均 MU）。
# 補充は週1回（日0・7・14…の朝）。その朝、手元＋届く途中−渡せていない分（＝持ち高）が S になるまで頼み、LEAD 日後の朝に届く。
# 要る数を渡せなかった分は、次に届くまで待つ（消えない）。「足りない日」＝その日の終わりに渡せていない分が残っている日。
# 決まり：足りない日の割合が 2% 以下になるいちばん小さい S を置く（式で決める。シミュレーションで確かめる）。
FIELD_SEED = 2565
N_SITES = 16                   # 拠点 S01〜S16（輪に並べ、S16 の隣は S01）
MU = 1.0                       # 1拠点の1日の要る数の平均
YEARS = 1000                   # 360日を1,000回（くり返し）
DAYS = 360                     # 数える日数（日0〜359）
WARM = 21                      # 数える前に回す日数（日−21〜−1。足りない日には数えない）
LEAD = 5                       # 頼んでから届くまでの日数
REVIEW = (0,)                  # 頼む曜日（日 mod 7）。週2回は (0, 3)
TARGET = 0.02                  # 足りない日の割合の上限
SITES = [f"S{i:02d}" for i in range(1, N_SITES + 1)]

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_148.md の「共通の場の確かめの値」）
    "dem_y1_d0_S01_S08": [0, 1, 1, 2, 2, 1, 1, 0], "dem_y1_S01_first10": [0, 1, 0, 0, 0, 0, 2, 2, 1, 1],
    "dem_y1_total": 5754, "dem_mean": 1.0003, "protect": [8, 9, 10, 11, 12, 6, 7],
    "S_site": 17, "S_sep_total": 272, "S_pool": 208, "ratio_sep_pool": 1.3077,
    "rate_site_formula": 1.6681, "rate_pool_formula": 1.8039,
    "rate_site_sim": 1.6554, "rate_pool_sim": 1.7953, "any_site_short_sim": 19.5583, "y1_S01_short": 6,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_demand(mu=MU, seed=FIELD_SEED, years=YEARS, n_sites=N_SITES, cv=0.0):
    """要る数の記録：int32 配列 (years, WARM+DAYS, n_sites)。日の添字 j は日 j−WARM（j=WARM が日0）。
    乱数（np.random.default_rng(seed)、この順）：
    ① cv>0 のときだけ、日ごとの共通の倍率 g（形 years×(WARM+DAYS)、平均1・ばらつきの係数 cv の山の形＝gamma(1/cv², cv²)）
    ② 要る数：rng.poisson(mu×g, size=(years, WARM+DAYS, n_sites))（cv=0 なら g=1）。mu はスカラーか長さ n_sites の配列"""
    rng = np.random.default_rng(seed)
    mu = np.broadcast_to(np.asarray(mu, dtype=float), (n_sites,))
    if cv > 0:
        g = rng.gamma(1.0 / cv ** 2, cv ** 2, size=(years, WARM + DAYS))
        lam = g[:, :, None] * mu[None, None, :]
    else:
        lam = np.broadcast_to(mu, (years, WARM + DAYS, n_sites))
    return rng.poisson(lam).astype(np.int32)


def last_review(day, lead=LEAD, review=REVIEW):
    """日 day に届いている最後の注文を頼んだ日 r（r＋lead ≤ day を満たす頼む日のうち最も遅い日）"""
    r = day - lead
    while (r % 7) not in review:
        r -= 1
    return r


def protect(lead=LEAD, review=REVIEW):
    """曜日0〜6ごとの「守る日数」k＝day−r＋1（頼んだ日 r の要る数からその日までの日数）"""
    return np.array([d - last_review(d, lead, review) + 1 for d in range(70, 77)])


def _pmf(mean, upto, shape=None):
    """0〜upto の確率。shape なし＝でたらめに起きる回数の分布（平均 mean）、shape あり＝そのばらつきを広げた分布（形 shape）"""
    k = np.arange(upto + 1)
    lg = np.array([math.lgamma(i + 1) for i in k])
    if shape is None:
        return np.exp(k * math.log(mean) - mean - lg)
    p = shape / (shape + mean)
    lgk = np.array([math.lgamma(i + shape) for i in k])
    return np.exp(lgk - math.lgamma(shape) - lg + shape * math.log(p) + k * math.log1p(-p))


def short_rate(S, m=MU, lead=LEAD, review=REVIEW, cv=0.0):
    """式：S を置いたときの足りない日の割合（7曜日の平均）＝mean_t P(k_t 日の要る数の合計 > S)。
    m＝その置き場の1日の要る数の平均。cv>0 は日ごとの共通の倍率（1日ずつ別に引く）を入れたとき"""
    out = []
    for kk in protect(lead, review):
        mean = kk * m
        shape = None if cv <= 0 else kk / cv ** 2
        upto = int(S)
        out.append(1.0 - _pmf(mean, upto, shape).sum() if upto >= 0 else 1.0)
    return float(np.mean(out))


def need_S(m=MU, lead=LEAD, review=REVIEW, target=TARGET, cv=0.0):
    """足りない日の割合が target 以下になるいちばん小さい S（式）"""
    S = 0
    while short_rate(S, m, lead, review, cv) > target:
        S += 1
    return S


def short_days(dem, S, lead=LEAD, review=REVIEW):
    """シミュレーション（週の補充・待つ決まり）：日0〜359 の足りない日（bool、形 dem から日を DAYS にしたもの）。
    dem は (years, WARM+DAYS[, n])。S はスカラーか最後の軸に合う配列。
    その日の終わりの手元−待ち＝S −（頼んだ日 r からその日までの要る数の合計）。これが負なら足りない日"""
    C = np.concatenate([np.zeros_like(dem[:, :1]), np.cumsum(dem, axis=1)], axis=1)
    out = np.empty((dem.shape[0], DAYS) + dem.shape[2:], dtype=bool)
    for d in range(DAYS):
        kk = d - last_review(d, lead, review) + 1
        j = WARM + d
        out[:, d] = (C[:, j + 1] - C[:, j + 1 - kk]) > S
    return out


def simulate(dem, S, lead=LEAD, review=REVIEW, transfer_keep=None, central=None):
    """日を1日ずつ進めるシミュレーション（場面5・9・11 用。transfer_keep も central もなしなら short_days と同じ答え）。
    dem (years, WARM+DAYS, n)。S：拠点ごとの持ち高の目標（スカラーか長さ n）。
    1日の順（日 a＝−WARM〜359）：
      1. 届く注文（と前の日に回した品・送った品）を手元に足す
      2. 頼む曜日なら、持ち高（手元−待ち＋届く途中）が S になるまで頼む（lead 日後の朝に届く）
      3. 要る数を引く。終わりに手元−待ち < 0 なら、その拠点の足りない日（central のときは「待つ日」）
    transfer_keep＝k（場面9）：3. のあと、S01 から順に、足りない拠点は 右隣（番号＋1）→ 左隣（番号−1）の順に、
      隣の手元のうち k 個を超える分から、待ちの数まで回してもらう。回した品は次の日の朝に届く（届く途中に入る）
    central＝(Sc, s)（場面5・11）：まとめた所（持ち高の目標 Sc、週1回 lead 日で届く）と、拠点の手元 s 個。
      拠点はその日に使った数をその日の終わりにまとめた所へ頼み、まとめた所は手元から送る（次の日の朝に届く）。
      まとめた所の手元が足りないときは、送れなかった分をためて（拠点ごとの借り）、次の日から送る。送る順は、
      拠点 S01 から数えて (a mod n) 番目の拠点から番号の順に回る。拠点自身は頼む曜日の補充をしない。
    返り値 dict：short (years, DAYS, n) bool、central_short (years, DAYS) bool（central のときだけ。送れなかった分が残る日）"""
    Y, J, n = dem.shape
    S = np.broadcast_to(np.asarray(S, dtype=np.int64), (n,))
    short = np.zeros((Y, DAYS, n), dtype=bool)
    if central is None:
        net = np.tile(S, (Y, 1)).astype(np.int64)
        pipe = np.zeros((Y, J + lead + 2, n), dtype=np.int64)       # 日の添字ごとの届く数
        onway = np.zeros((Y, n), dtype=np.int64)
        for j in range(J):
            a = j - WARM
            net += pipe[:, j]; onway -= pipe[:, j]
            if (a % 7) in review:
                q = S[None, :] - (net + onway)
                q = np.maximum(q, 0)
                pipe[:, j + lead] += q; onway += q
            net -= dem[:, j]
            if a >= 0:
                short[:, a] = net < 0
            if transfer_keep is not None:
                for i in range(n):
                    for nb in ((i + 1) % n, (i - 1) % n):
                        need = np.maximum(-net[:, i], 0)
                        give = np.minimum(need, np.maximum(net[:, nb] - transfer_keep, 0))
                        net[:, nb] -= give
                        pipe[:, j + 1, i] += give; onway[:, i] += give
        return dict(short=short)
    Sc, s = central
    s = np.broadcast_to(np.asarray(s, dtype=np.int64), (n,))
    cs = np.zeros((Y, DAYS), dtype=bool)
    cnet = np.full(Y, Sc, dtype=np.int64)                            # まとめた所の手元（送れなかった分は owe に別に持つ）
    owe = np.zeros((Y, n), dtype=np.int64)
    cpipe = np.zeros((Y, J + lead + 2), dtype=np.int64)
    conway = np.zeros(Y, dtype=np.int64)
    net = np.tile(s, (Y, 1)).astype(np.int64)
    ship = np.zeros((Y, n), dtype=np.int64)                          # 前の日に送った分（今朝届く）
    for j in range(J):
        a = j - WARM
        cnet += cpipe[:, j]; conway -= cpipe[:, j]
        if (a % 7) in review:
            q = np.maximum(Sc - (cnet - owe.sum(axis=1) + conway), 0)
            cpipe[:, j + lead] += q; conway += q
        net += ship
        net -= dem[:, j]
        if a >= 0:
            short[:, a] = net < 0
        owe += dem[:, j]
        ship = np.zeros((Y, n), dtype=np.int64)
        st = a % n
        for t in range(n):
            i = (st + t) % n
            g = np.minimum(owe[:, i], cnet)
            cnet -= g; owe[:, i] -= g; ship[:, i] = g
        if a >= 0:
            cs[:, a] = owe.sum(axis=1) > 0
    return dict(short=short, central_short=cs)


def field_check():
    """共通の場の確かめの値（既定：16拠点・平均1・週1回・届くまで5日・2%）"""
    dem = make_demand()
    k = protect()
    S1 = need_S(MU); Sp = need_S(MU * N_SITES)
    sep = short_days(dem, S1)
    pool = short_days(dem.sum(axis=2), Sp)
    got = {
        "dem_y1_d0_S01_S08": [int(v) for v in dem[0, WARM, :8]],
        "dem_y1_S01_first10": [int(v) for v in dem[0, WARM:WARM + 10, 0]],
        "dem_y1_total": int(dem[0, WARM:].sum()),
        "dem_mean": round_half_up(dem[:, WARM:].mean(), 4),
        "protect": [int(v) for v in k],
        "S_site": S1, "S_sep_total": S1 * N_SITES, "S_pool": Sp,
        "ratio_sep_pool": round_half_up(S1 * N_SITES / Sp, 4),
        "rate_site_formula": round_half_up(short_rate(S1, MU) * 100, 4),
        "rate_pool_formula": round_half_up(short_rate(Sp, MU * N_SITES) * 100, 4),
        "rate_site_sim": round_half_up(sep.mean() * 100, 4),
        "rate_pool_sim": round_half_up(pool.mean() * 100, 4),
        "any_site_short_sim": round_half_up(sep.any(axis=2).mean() * 100, 4),
        "y1_S01_short": int(sep[0, :, 0].sum()),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
