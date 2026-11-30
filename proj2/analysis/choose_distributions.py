"""특징별로 어떤 확률분포가 적절한지 training 안의 교차검증으로 비교하고, 규칙에 따라 자동으로 고른다.
testing.csv는 쓰지 않는다.

방법
  - training을 label 비율을 유지하며 5조각으로 나누고(stratified 5-fold), 이것을 10번 반복한다 (seed 고정)
  - 4조각으로 label별 분포를 학습하고, 남은 1조각으로 잰다
      LL      : 떼어 둔 날의 값이 자기 label 분포에서 얼마나 그럴듯한지 (평균 log 밀도, 클수록 좋다)
      로그손실: -log P(실제 label | x)의 평균. 사후확률 P(y | x)가 얼마나 정확한지 (작을수록 좋다) ← 주 기준
      F1      : 그 특징 하나만 쓴 Naive Bayes, 기준값 0.5 (참고용)
  - 모든 분포를 같은 조각으로 평가하므로, 정규분포와의 차이를 조각마다 짝지어 평균과 표준오차(SE)를 낸다

후보 분포 (11종류, 모두 math만으로 구현 가능)
  정규      : label별 평균·표준편차(n으로 나눔)
  로그정규  : log(x)에 정규분포. 양수 특징만
  감마      : 모양 k와 크기 θ. k는 최대우도의 닫힌 근사식(Minka), θ = 평균 / k. 양수 특징만
  베타      : (x + 0.5) / 101로 0~1 안에 넣고 적률법으로 a, b. 습도만
  라플라스  : 중앙값과 평균 절대편차. 정규보다 뾰족하고 꼬리가 두꺼움
  혼합정규2 : 정규분포 2개의 가중합, EM 200회 (초깃값 = 25%·75% 분위수, 분산 하한 = 전체 분산의 1%)
  YJ변환    : Yeo-Johnson 변환 후 정규분포. λ는 -2~4를 0.05 간격으로 훑어 최대우도. 변환 전에 표준화
  KDE       : 가우시안 커널, 폭은 Silverman 규칙 0.9·min(sd, IQR/1.34)·n^(-1/5)
  구간10    : 같은 폭 10구간, Laplace α = 1. 밀도 = 구간 확률 / 구간 폭
  분위수10  : 같은 개수 10구간 (경계 = 학습 데이터의 10% 분위수), Laplace α = 1
  기상청    : 기상청 기준값 구간 (최고기온 33·35, 최저기온 25, 불쾌지수 68·75·80), Laplace α = 1
  다른 척도로 바꾸는 분포(로그정규, 베타, YJ변환)는 변환의 미분값을 곱해 원래 척도의 밀도로 비교한다

선택 규칙 (특징마다 자동)
  1. 정규가 기본이다
  2. 정규보다 로그손실이 0.01 이상, 그리고 SE의 2배 이상 좋아진 후보만 "통과"
  3. 통과한 후보 중 가장 좋은 것과 0.005 이내인 후보들 가운데 가장 단순한 것을 고른다
     단순한 순서: 값 2개만 학습(정규·로그정규·감마·베타·라플라스) < YJ변환(λ 추가) < 혼합정규2(5개)
                  < 기상청 구간(구간 확률 + α) < KDE(학습 데이터 전체 + 폭)·구간10·분위수10(구간 확률 + 구간 수·α)

실행: python proj2/analysis/choose_distributions.py [--seed N]
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_distributions import DATA_FILE, load  # noqa: E402

K, REPEATS, DEFAULT_SEED = 5, 10, 2026
PASS_GAIN, PASS_SE, TIE = 0.01, 2.0, 0.005

# 복잡도 순위 (선택 규칙 3에서 씀). 학습하는 값의 수와 하이퍼파라미터 수를 함께 본다
COMPLEXITY = {"정규": 1, "로그정규": 1, "감마": 1, "베타": 1, "라플라스": 1, "YJ변환": 2,
              "혼합정규2": 3, "기상청": 4, "KDE": 5, "구간10": 5, "분위수10": 5}


# ---------- 특징 ----------
def build_features(x):
    """이름 → (값, 양수 여부, 0~100 범위 여부, 기상청 경계)"""
    tavg, tmax, tmin, havg, hmax, hmin, power = x.T
    di_pm = 0.81 * tmax + 0.01 * hmin * (0.99 * tmax - 14.3) + 46.3
    return {
        "A1 평균기온": (tavg, False, False, None),
        "A2 최고기온": (tmax, False, False, [33, 35]),
        "A3 최저기온": (tmin, False, False, [25]),
        "B1 평균습도": (havg, True, True, None),
        "B2 최고습도": (hmax, True, True, None),
        "B3 최저습도": (hmin, True, True, None),
        "C 전력": (power, True, False, None),
        "오후 불쾌지수": (di_pm, True, False, [68, 75, 80]),
    }


def candidates(positive, bounded, cuts):
    c = ["정규"]
    if positive:
        c += ["로그정규", "감마"]
    if bounded:
        c += ["베타"]
    c += ["라플라스", "혼합정규2", "YJ변환", "KDE", "구간10", "분위수10"]
    if cuts:
        c += ["기상청"]
    return c


# ---------- 분포: fit(label 하나의 학습 값, 그 조각의 전체 학습 값) → logpdf(값) ----------
def norm_logpdf(t, mu, sd):
    return -0.5 * np.log(2 * np.pi * sd ** 2) - (t - mu) ** 2 / (2 * sd ** 2)


def fit_normal(v, _):
    mu, sd = v.mean(), v.std()
    return lambda t: norm_logpdf(t, mu, sd)


def fit_lognormal(v, _):
    lv = np.log(v)
    mu, sd = lv.mean(), lv.std()
    return lambda t: norm_logpdf(np.log(t), mu, sd) - np.log(t)


def fit_gamma(v, _):
    m = v.mean()
    s = math.log(m) - np.mean(np.log(v))
    k = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)  # Minka 근사
    theta = m / k
    c = math.lgamma(k) + k * math.log(theta)
    return lambda t: (k - 1) * np.log(t) - t / theta - c


def fit_beta(v, _):
    u = (v + 0.5) / 101
    m, var = u.mean(), u.var()
    common = m * (1 - m) / var - 1
    a, b = m * common, (1 - m) * common
    ln_b = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

    def logpdf(t):
        w = np.clip((t + 0.5) / 101, 1e-9, 1 - 1e-9)
        return (a - 1) * np.log(w) + (b - 1) * np.log(1 - w) - ln_b - math.log(101)
    return logpdf


def fit_laplace(v, _):
    mu = np.median(v)
    b = np.mean(np.abs(v - mu))
    return lambda t: -np.log(2 * b) - np.abs(t - mu) / b


def fit_gmm2(v, _, iters=200):
    var0 = v.var()
    floor = 0.01 * var0
    mu = np.percentile(v, [25, 75]).astype(float)
    var = np.array([var0, var0])
    w = np.array([0.5, 0.5])
    for _ in range(iters):
        lp = np.log(w) + norm_logpdf(v[:, None], mu, np.sqrt(var))
        r = np.exp(lp - np.logaddexp(lp[:, 0], lp[:, 1])[:, None])
        nk = r.sum(axis=0) + 1e-12
        w = np.clip(nk / len(v), 1e-6, 1)
        mu = (r * v[:, None]).sum(axis=0) / nk
        var = np.maximum((r * (v[:, None] - mu) ** 2).sum(axis=0) / nk, floor)

    def logpdf(t):
        lp = np.log(w) + norm_logpdf(t[:, None], mu, np.sqrt(var))
        return np.logaddexp(lp[:, 0], lp[:, 1])
    return logpdf


def yeo_johnson(z, lam):
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = np.log1p(z[pos]) if abs(lam) < 1e-8 else ((z[pos] + 1) ** lam - 1) / lam
    out[~pos] = -np.log1p(-z[~pos]) if abs(lam - 2) < 1e-8 else -((1 - z[~pos]) ** (2 - lam) - 1) / (2 - lam)
    return out


def yj_log_jacobian(z, lam):
    return np.where(z >= 0, lam - 1, 1 - lam) * np.log1p(np.abs(z))


def fit_yj(v, pooled):
    m, s = pooled.mean(), pooled.std()
    z = (v - m) / s
    best = None
    for lam in np.arange(-2, 4.0001, 0.05):
        zt = yeo_johnson(z, lam)
        ll = np.sum(norm_logpdf(zt, zt.mean(), zt.std()) + yj_log_jacobian(z, lam))
        if best is None or ll > best[0]:
            best = (ll, lam, zt.mean(), zt.std())
    _, lam, mu, sd = best

    def logpdf(t):
        zz = (t - m) / s
        return norm_logpdf(yeo_johnson(zz, lam), mu, sd) + yj_log_jacobian(zz, lam) - math.log(s)
    return logpdf


def fit_kde(v, _):
    n = len(v)
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    h = 0.9 * min(v.std(ddof=1), iqr / 1.34) * n ** (-0.2)

    def logpdf(t):
        a = -0.5 * ((t[:, None] - v[None, :]) / h) ** 2
        mx = a.max(axis=1, keepdims=True)
        return mx[:, 0] + np.log(np.exp(a - mx).sum(axis=1)) - np.log(n * h * math.sqrt(2 * math.pi))
    return logpdf


def make_binned(edges_fn, alpha=1.0):
    def fit(v, pooled):
        edges = edges_fn(pooled)
        counts = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)[0]
        prob = (counts + alpha) / (counts.sum() + alpha * len(counts))
        logdens = np.log(prob / np.diff(edges))

        def logpdf(t):
            idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(counts) - 1)
            return logdens[idx]
        return logpdf
    return fit


def equal_edges(pooled, n=10):
    return np.linspace(pooled.min(), pooled.max(), n + 1)


def quantile_edges(pooled, n=10):
    return np.unique(np.percentile(pooled, np.linspace(0, 100, n + 1)))


def domain_edges(cuts):
    def edges(pooled):
        lo, hi = pooled.min(), pooled.max()
        return np.array([lo] + [c for c in cuts if lo < c < hi] + [hi], dtype=float)
    return edges


def fitter(name, cuts):
    return {
        "정규": fit_normal, "로그정규": fit_lognormal, "감마": fit_gamma, "베타": fit_beta,
        "라플라스": fit_laplace, "혼합정규2": fit_gmm2, "YJ변환": fit_yj, "KDE": fit_kde,
        "구간10": make_binned(equal_edges), "분위수10": make_binned(quantile_edges),
        "기상청": make_binned(domain_edges(cuts or [])),
    }[name]


# ---------- 교차검증 ----------
def stratified_folds(y, rng):
    folds = [[] for _ in range(K)]
    for lab in (0, 1):
        idx = rng.permutation(np.where(y == lab)[0])
        for i, j in enumerate(idx):
            folds[i % K].append(j)
    return [np.array(f) for f in folds]


def f1_score(pred, true):
    tp = np.sum((pred == 1) & (true == 1))
    fp = np.sum((pred == 1) & (true == 0))
    fn = np.sum((pred == 0) & (true == 1))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def evaluate(v, y, dist, cuts, seed):
    rng = np.random.default_rng(seed)
    ll0, ll1, losses, f1s = [], [], [], []
    fit = fitter(dist, cuts)
    for _ in range(REPEATS):
        folds = stratified_folds(y, rng)
        for k in range(K):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(K) if j != k])
            vtr, ytr, vte, yte = v[tr], y[tr], v[te], y[te]
            dens, post = [], []
            for lab in (0, 1):
                f = fit(vtr[ytr == lab], vtr)
                dens.append(f(vte))
                post.append(math.log(np.mean(ytr == lab)) + dens[-1])
            ll0.append(np.mean(dens[0][yte == 0]))
            ll1.append(np.mean(dens[1][yte == 1]))
            norm = np.logaddexp(post[0], post[1])
            losses.append(-np.mean(np.where(yte == 1, post[1], post[0]) - norm))
            f1s.append(f1_score((post[1] > post[0]).astype(int), yte))
    return np.array(ll0), np.array(ll1), np.array(losses), np.array(f1s)


def se(d):
    return d.std(ddof=1) / math.sqrt(len(d))


def choose(results):
    """results: 분포 → (로그손실 평균, 정규 대비 Δ 평균, Δ의 SE). 선택 규칙 1~3을 적용한다."""
    passed = [d for d, (_, dm, ds) in results.items()
              if d != "정규" and dm <= -PASS_GAIN and dm <= -PASS_SE * ds]
    if not passed:
        return "정규", passed
    best = min(results[d][0] for d in passed)
    near = [d for d in passed if results[d][0] <= best + TIE]
    return min(near, key=lambda d: (COMPLEXITY[d], results[d][0])), passed


def run(seed, verbose=True):
    months, x, y = load(DATA_FILE)
    decisions = {}
    for name, (v, positive, bounded, cuts) in build_features(x).items():
        if verbose:
            print(f"[{name}]")
            print(f"  {'분포':<7} {'LL 정상':>8} {'LL 이상치':>9} {'로그손실':>8} {'F1':>6}  | "
                  f"{'Δ로그손실 (SE)':>16} {'ΔF1 (SE)':>16}")
        results, base = {}, None
        for dist in candidates(positive, bounded, cuts):
            l0, l1, loss, f1 = evaluate(v, y, dist, cuts, seed)
            if base is None:
                base = (loss, f1)
                results[dist] = (loss.mean(), 0.0, 0.0)
                diff = ""
            else:
                dl, df = loss - base[0], f1 - base[1]
                results[dist] = (loss.mean(), dl.mean(), se(dl))
                diff = f"  | {dl.mean():+9.3f} ({se(dl):.3f}) {df.mean():+9.3f} ({se(df):.3f})"
            if verbose:
                print(f"  {dist:<7} {l0.mean():8.3f} {l1.mean():9.3f} {loss.mean():8.3f} {f1.mean():6.3f}{diff}")
        pick, passed = choose(results)
        # 기준선(-0.01) 근처라 seed에 따라 결정이 바뀔 수 있는 후보
        close = ", ".join(f"{d} {dm:+.4f}" for d, (_, dm, _s) in results.items()
                          if d != "정규" and abs(dm + PASS_GAIN) < 0.002)
        decisions[name] = (pick, passed, close)
        if verbose:
            print(f"  → 통과: {', '.join(passed) if passed else '없음'} / 선택: {pick}\n")
    return decisions


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--quiet", action="store_true", help="선택 결과만 출력")
    args = parser.parse_args()
    months, x, y = load(DATA_FILE)
    p1 = np.mean(y == 1)
    prior_loss = -(p1 * math.log(p1) + (1 - p1) * math.log(1 - p1))
    if not args.quiet:
        print(f"training {len(y)}일 (정상 {np.sum(y == 0)}, 이상치 {np.sum(y == 1)}), "
              f"stratified {K}-fold × {REPEATS}회, seed {args.seed}")
        print(f"로그손실은 작을수록 좋음 (특징 없이 사전확률만 쓰면 {prior_loss:.3f}). "
              "Δ는 정규 대비 차이(음수 = 더 좋음), 괄호는 SE\n")
    decisions = run(args.seed, verbose=not args.quiet)
    print(f"[선택 결과, seed {args.seed}]")
    for name, (pick, passed, close) in decisions.items():
        extra = f", 기준선 근처: {close}" if close else ""
        print(f"  {name}: {pick}  (통과: {', '.join(passed) if passed else '없음'}{extra})")


if __name__ == "__main__":
    main()
