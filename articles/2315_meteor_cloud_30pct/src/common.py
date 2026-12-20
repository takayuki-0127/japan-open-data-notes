"""共通：フォント・保存先・企画127の共通の場（場の種2313）"""
from pathlib import Path
import logging, warnings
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


# ---------------- 企画127 共通の場 ----------------
FIELD_SEED = 2313
RUNS = 1000                    # 観察会10回（10夜）を1組として1,000組
NIGHTS = 10
MINUTES = 480                  # 20:00〜翌4:00 を1分刻み（分の番号0〜479、0＝20:00〜20:01）
BLOCK_MIN = 15                 # 雲は15分ごとに置き直す（32区切り）
N_BLOCK = MINUTES // BLOCK_MIN
T0_H = -4.0                    # 20:00 は真夜中から −4時間

# 群れの活発さ：本当の数（出てくる方向が真上・見える限界の明るさ6.5等・空全体・雲なし）
PEAK_H = 1.0                   # 山の時刻（真夜中から+1時間＝1:00）
WIDTH_H = 2.5                  # 山の広がり（時間）
PEAK_PER_NIGHT = (60, 45, 75, 55, 65, 50, 70, 40, 80, 60)   # 夜ごとの山の高さ（1時間あたり、平均60）
LM_PER_NIGHT = (6.5, 6.0, 6.3, 5.5, 6.5, 5.8, 6.2, 6.0, 5.0, 6.4)  # 見える限界の明るさ（等）
CLOUD_PER_NIGHT = (0.0, 0.1, 0.3, 0.2, 0.0, 0.4, 0.1, 0.3, 0.2, 0.0)  # 雲の割合（空の面積）

# 出てくる方向の高さ：sin h = sin(LAT)sin(DEC) + cos(LAT)cos(DEC)cos(15°×(t−6時))
LAT_DEG, DEC_DEG, TRANSIT_H = 35.0, 58.0, 6.0

# 明るさ：1等明るくなるごとに数が 1/R になる（R＝2.5）。7.0等までを流す
R_POP = 2.5
LM_REF = 6.5
M_FAINT = 7.0

SPORADIC_PER_H = 6.0           # 群れでない流れ星（6.5等・空全体で1時間6個、高さの影響なし）

# 空：高さ10度より上を「空全体」とする。sin(高さ) を4等分した帯×方位36度ずつ10区切り＝面積の等しい40区画
ALT_MIN_DEG = 10.0
N_BAND, N_SECTOR = 4, 10
N_CELL = N_BAND * N_SECTOR
CLOUD_BAND_W = (3.0, 2.0, 1.0, 1.0)   # 雲のかかりやすさ（低い帯から高い帯へ）

# 見る人：最大10人。j 番目の人は方位36×j 度・高さ50度を向く。中心から30度まで0.9、60度で0になる直線
N_OBS = 10
OBS_ALT_DEG = 50.0
P_CENTER, D_FLAT, D_ZERO = 0.9, 30.0, 60.0

FIELD_EXPECTED = {
    "r1n1_n_shower": 280, "r1n1_n_sporadic": 94,
    "r1n1_first3_min": [32.81, 59.929, 63.44], "r1n1_first3_mag": [6.205, 6.128, 1.805],
    "r1n1_visible": 173, "r1n1_obs0": 49, "r1n1_union10": 171, "r1n1_sum10": 553,
    "mean_visible_night": 107.588, "mean_obs0_night": 33.777, "mean_union10_night": 105.4534,
    "mean_sum10_night": 337.4507, "mean_sporadic_obs0_night": 9.0993,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def hours_from_midnight(minute):
    """分の番号（0＝20:00）を真夜中からの時間に"""
    return T0_H + np.asarray(minute, dtype=float) / 60.0


def sin_alt(t_h):
    """出てくる方向の高さの sin（負は0にする）"""
    la, de = np.radians(LAT_DEG), np.radians(DEC_DEG)
    H = np.radians(15.0 * (np.asarray(t_h, dtype=float) - TRANSIT_H))
    return np.maximum(np.sin(la) * np.sin(de) + np.cos(la) * np.cos(de) * np.cos(H), 0.0)


def activity(t_h, peak=60.0):
    """本当の数（1時間あたり）：peak×exp(−(t−1)²÷(2×2.5²))"""
    return peak * np.exp(-((np.asarray(t_h, dtype=float) - PEAK_H) ** 2) / (2 * WIDTH_H ** 2))


def minute_rates(peak, r=R_POP, sporadic=SPORADIC_PER_H):
    """分ごとの、7.0等までに流れる数の見込み（群れ・群れでない）。分の中ほどの時刻で決める"""
    tm = hours_from_midnight(np.arange(MINUTES) + 0.5)
    k = r ** (M_FAINT - LM_REF)
    lam_s = activity(tm, peak) * sin_alt(tm) * k / 60.0
    lam_b = np.full(MINUTES, sporadic * k / 60.0)
    return lam_s, lam_b


def draw_night(rng, peak, r=R_POP, sporadic=SPORADIC_PER_H, lam=None):
    """1夜分の流れ星と雲を引く。引く順番：
    ①群れの分ごとの数（480）②群れでないの分ごとの数（480）③分の中の時刻（M）④明るさ用の指数（M）
    ⑤高さ用の一様（M）⑥方位用の一様（M）⑦見る人10人の一様（M×10）⑧雲の鍵（32×40）
    lam＝(群れ, 群れでない) の分ごとの見込み（長さ L）を渡すと、それを使う（雲の鍵は ceil(L/15)×40）"""
    lam_s, lam_b = minute_rates(peak, r, sporadic) if lam is None else (np.asarray(lam[0], float), np.asarray(lam[1], float))
    L = len(lam_s)
    ns = rng.poisson(lam_s); nb = rng.poisson(lam_b)
    minute = np.concatenate([np.repeat(np.arange(L), ns), np.repeat(np.arange(L), nb)])
    shower = np.concatenate([np.ones(ns.sum(), bool), np.zeros(nb.sum(), bool)])
    M = len(minute)
    t_min = minute + rng.random(M)
    mag = M_FAINT - rng.exponential(1.0, M) / np.log(r)
    s_lo = np.sin(np.radians(ALT_MIN_DEG))
    s = s_lo + (1 - s_lo) * rng.random(M)
    az = 360.0 * rng.random(M)
    u_obs = rng.random((M, N_OBS))
    cloud_key = rng.random((-(-L // BLOCK_MIN), N_CELL))
    band = np.minimum(((s - s_lo) / (1 - s_lo) * N_BAND).astype(int), N_BAND - 1)
    sector = np.minimum((az / 36.0).astype(int), N_SECTOR - 1)
    return dict(t_min=t_min, minute=minute, shower=shower, mag=mag, alt=np.degrees(np.arcsin(s)), az=az,
                cell=band * N_SECTOR + sector, u_obs=u_obs, cloud_key=cloud_key)


def iter_field(seed=FIELD_SEED, runs=RUNS, peaks=PEAK_PER_NIGHT, r=R_POP, sporadic=SPORADIC_PER_H):
    """場：1組ずつ、10夜分の draw_night のリストを返す（場の種2313。組→夜の順に引く）"""
    rng = np.random.default_rng(seed)
    for _ in range(runs):
        yield [draw_night(rng, p, r, sporadic) for p in peaks]


def cloud_cells(cloud_key, frac, band_w=CLOUD_BAND_W):
    """15分ごとの雲の区画（32×40 の真偽）。round(frac×40) 区画を、鍵 u^(1/重み) の大きい順に選ぶ"""
    n = int(np.floor(frac * N_CELL + 0.5))
    out = np.zeros_like(cloud_key, dtype=bool)
    if n == 0:
        return out
    w = np.repeat(np.asarray(band_w, float), N_SECTOR)
    key = cloud_key ** (1.0 / w)
    idx = np.argsort(-key, axis=1, kind="stable")[:, :n]
    np.put_along_axis(out, idx, True, axis=1)
    return out


def detect_prob(alt, az, obs_az, obs_alt=OBS_ALT_DEG, p0=P_CENTER, d_flat=D_FLAT, d_zero=D_ZERO):
    """見る人が向く中心からの角度 d で、見つける確率（d≤30度で0.9、60度で0の直線）"""
    a, A = np.radians(alt), np.radians(az)
    a0, A0 = np.radians(obs_alt), np.radians(obs_az)
    cd = np.sin(a) * np.sin(a0) + np.cos(a) * np.cos(a0) * np.cos(A - A0)
    d = np.degrees(np.arccos(np.clip(cd, -1, 1)))
    return np.where(d <= d_flat, p0, np.clip(p0 * (d_zero - d) / (d_zero - d_flat), 0.0, p0))


def seen_matrix(nt, lm, cloud, obs_idx=range(N_OBS), obs_az=None, obs_alt=OBS_ALT_DEG, band_w=CLOUD_BAND_W):
    """見えた・見つけたの判定。返り値：visible（限界より明るく雲の外。M）、seen（M×人数）
    obs_az を与えなければ j 番目の人は方位36×j 度"""
    clouds = cloud_cells(nt["cloud_key"], cloud, band_w)
    blk = (nt["minute"] // BLOCK_MIN).astype(int)
    covered = clouds[blk, nt["cell"]]
    visible = (nt["mag"] <= lm) & ~covered
    obs_idx = list(obs_idx)
    if obs_az is None:
        obs_az = [36.0 * j for j in obs_idx]
    seen = np.empty((len(visible), len(obs_idx)), bool)
    for c, (j, oa) in enumerate(zip(obs_idx, obs_az)):
        seen[:, c] = visible & (nt["u_obs"][:, j] < detect_prob(nt["alt"], nt["az"], oa, obs_alt))
    return visible, seen


def expected_per_hour(t_h, peak=60.0, lm=LM_REF, r=R_POP):
    """式：空全体・雲なしで、限界 lm より明るい群れの数（1時間あたり）＝本当の数×sin h×R^(lm−6.5)"""
    return activity(t_h, peak) * sin_alt(t_h) * r ** (lm - LM_REF)


def coverage_one(obs_alt=OBS_ALT_DEG, n=2000):
    """式（数値積分）：空全体（高さ10度より上）に一様に流れた星を、1人が見つける割合"""
    s_lo = np.sin(np.radians(ALT_MIN_DEG))
    s = s_lo + (1 - s_lo) * (np.arange(n) + 0.5) / n
    az = 360.0 * (np.arange(n) + 0.5) / n
    S, AZ = np.meshgrid(s, az, indexing="ij")
    return float(detect_prob(np.degrees(np.arcsin(S)), AZ, 0.0, obs_alt).mean())


def coverage_group(obs_az=tuple(36.0 * j for j in range(N_OBS)), obs_alt=OBS_ALT_DEG, n=1000):
    """式（数値積分）：空全体に一様に流れた星を、向きの違う何人かの誰か1人でも見つける割合（1人ずつは別々に見つける）"""
    s_lo = np.sin(np.radians(ALT_MIN_DEG))
    s = s_lo + (1 - s_lo) * (np.arange(n) + 0.5) / n
    az = 360.0 * (np.arange(n) + 0.5) / n
    S, AZ = np.meshgrid(s, az, indexing="ij")
    A = np.degrees(np.arcsin(S))
    miss = np.ones_like(S)
    for oa in obs_az:
        miss *= 1 - detect_prob(A, AZ, oa, obs_alt)
    return float((1 - miss).mean())


def field_check(raw_out=None):
    """共通の場の確かめの値を出す（群れの星だけを数える。数え方：1人目（方位0度）・10人の誰か1人でも・10人の合計）"""
    vis, o0, un, sm, spo = [], [], [], [], []
    got = {}
    for r, nights in enumerate(iter_field()):
        for k, nt in enumerate(nights):
            visible, seen = seen_matrix(nt, LM_PER_NIGHT[k], CLOUD_PER_NIGHT[k])
            sh = nt["shower"]
            if r == 0 and k == 0:
                got.update(r1n1_n_shower=int(sh.sum()), r1n1_n_sporadic=int((~sh).sum()),
                           r1n1_first3_min=[round_half_up(v, 3) for v in nt["t_min"][:3]],
                           r1n1_first3_mag=[round_half_up(v, 3) for v in nt["mag"][:3]],
                           r1n1_visible=int((visible & sh).sum()), r1n1_obs0=int((seen[:, 0] & sh).sum()),
                           r1n1_union10=int((seen.any(1) & sh).sum()), r1n1_sum10=int(seen[sh].sum()))
            vis.append((visible & sh).sum()); o0.append((seen[:, 0] & sh).sum())
            un.append((seen.any(1) & sh).sum()); sm.append(seen[sh].sum()); spo.append((seen[:, 0] & ~sh).sum())
    raw = dict(mean_visible_night=float(np.mean(vis)), mean_obs0_night=float(np.mean(o0)),
               mean_union10_night=float(np.mean(un)), mean_sum10_night=float(np.mean(sm)),
               mean_sporadic_obs0_night=float(np.mean(spo)))
    got.update({k: round_half_up(v, 4) for k, v in raw.items()})
    if raw_out is not None:
        raw_out.update(raw)
    return got


if __name__ == "__main__":
    import json, time
    t = time.time()
    raw = {}
    g = field_check(raw)
    print(json.dumps(g, ensure_ascii=False))
    print(json.dumps(raw, ensure_ascii=False))
    print("一致" if g == FIELD_EXPECTED else "不一致", f"{time.time() - t:.1f}秒")
