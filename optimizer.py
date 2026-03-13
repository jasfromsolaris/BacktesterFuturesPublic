"""
BananaAlgo — Internal Optimization Algorithms

All algorithms implemented from scratch (no external optimization libraries).

Supported methods:
  grid     — Exhaustive grid search
  random   — Random sampling from parameter space
  bayesian — Gaussian Process with Expected Improvement
  tpe      — Tree-Parzen Estimators
  cmaes    — CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
  sobol    — Sobol quasi-random sequences + Nelder-Mead local search
"""
import numpy as np
import math
import itertools
import threading
from typing import List, Dict, Callable, Optional, Any
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed


# ════════════════════════════════════════════════════════════
# Top-K Results (memory cap: keep only top 20 at any time)
# ════════════════════════════════════════════════════════════

def _params_key(r: Dict) -> tuple:
    """Hashable key for deduplication by parameter combo."""
    params = r.get("params") or {}
    return tuple(sorted((k, v) for k, v in params.items()))


class TopKResults:
    """Keeps at most k results sorted by score. Deduplicates by params so convergence
    re-evaluations of the same point don't fill the list with identical rows."""
    def __init__(self, k=20, maximize=True):
        self.k = k
        self.maximize = maximize
        self.results: List[Dict] = []

    def add(self, r: Dict) -> None:
        score = r.get('score', 0)
        key = _params_key(r)
        # If we already have this param combo, update only if score is better
        for i, existing in enumerate(self.results):
            if _params_key(existing) == key:
                existing_score = existing.get('score', 0)
                if (self.maximize and score > existing_score) or (not self.maximize and score < existing_score):
                    self.results[i] = r
                    self.results.sort(key=lambda x: x.get('score', 0), reverse=self.maximize)
                return
        if len(self.results) < self.k:
            self.results.append(r)
            self.results.sort(key=lambda x: x.get('score', 0), reverse=self.maximize)
            return
        worst = self.results[-1]
        worst_score = worst.get('score', 0)
        is_better = (score > worst_score) if self.maximize else (score < worst_score)
        if is_better:
            self.results[-1] = r
            self.results.sort(key=lambda x: x.get('score', 0), reverse=self.maximize)

    def get(self) -> List[Dict]:
        return self.results


# ════════════════════════════════════════════════════════════
# Parameter Space
# ════════════════════════════════════════════════════════════

class ParamSpace:
    """Defines the optimization search space."""

    def __init__(self, params: List[Dict]):
        """
        params: list of dicts with keys: name, type, min, max, step
        """
        self.params = params
        self.names = [p['name'] for p in params]
        self.dim = len(params)
        self.bounds = np.array([(p['min'], p['max']) for p in params], dtype=float)
        self.steps = np.array([p['step'] for p in params], dtype=float)
        self.types = [p.get('type', 'float') for p in params]

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Map from parameter space to [0,1]^d."""
        ranges = self.bounds[:, 1] - self.bounds[:, 0]
        ranges = np.where(ranges == 0, 1, ranges)
        return (np.asarray(x) - self.bounds[:, 0]) / ranges

    def denormalize(self, x_norm: np.ndarray) -> np.ndarray:
        """Map from [0,1]^d to parameter space."""
        ranges = self.bounds[:, 1] - self.bounds[:, 0]
        return np.asarray(x_norm) * ranges + self.bounds[:, 0]

    def snap(self, x: np.ndarray) -> np.ndarray:
        """Snap values to nearest grid point defined by step sizes."""
        result = np.array(x, dtype=float)
        for i in range(self.dim):
            mn, mx, st = self.bounds[i, 0], self.bounds[i, 1], self.steps[i]
            if self.types[i] == 'bool':
                result[i] = 1.0 if result[i] >= 0.5 else 0.0
            else:
                result[i] = mn + round((result[i] - mn) / st) * st
                result[i] = np.clip(result[i], mn, mx)
                if self.types[i] == 'int':
                    result[i] = int(round(result[i]))
        return result

    def to_dict(self, x: np.ndarray) -> Dict[str, Any]:
        """Convert parameter array to named dict."""
        d = {}
        for i, name in enumerate(self.names):
            val = x[i]
            if self.types[i] == 'bool':
                val = bool(round(val))
            elif self.types[i] == 'int':
                val = int(round(val))
            else:
                val = round(float(val), 6)
            d[name] = val
        return d

    def random_point(self) -> np.ndarray:
        """Generate a random point snapped to grid."""
        x = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1])
        return self.snap(x)

    def grid_points(self) -> List[np.ndarray]:
        """Generate all grid points (cartesian product)."""
        ranges = []
        for i in range(self.dim):
            mn, mx, st = self.bounds[i, 0], self.bounds[i, 1], self.steps[i]
            if self.types[i] == 'bool':
                vals = [0.0, 1.0]
            elif self.types[i] == 'int':
                vals = list(range(int(mn), int(mx) + 1, int(st)))
            else:
                vals = list(np.arange(mn, mx + st * 0.5, st))
                vals = [round(v, 6) for v in vals]
            ranges.append(vals)
        return [np.array(combo) for combo in itertools.product(*ranges)]

    def grid_size(self) -> int:
        """Count of grid points without generating them."""
        total = 1
        for i in range(self.dim):
            if self.types[i] == 'bool':
                total *= 2
            else:
                mn, mx, st = self.bounds[i, 0], self.bounds[i, 1], self.steps[i]
                total *= int((mx - mn) / st) + 1
        return total


# ════════════════════════════════════════════════════════════
# Helper: standard normal PDF / CDF
# ════════════════════════════════════════════════════════════

def _norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / math.sqrt(2.0)))

def _norm_pdf(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / math.sqrt(2.0 * math.pi)


# ════════════════════════════════════════════════════════════
# 1. Grid Search
# ════════════════════════════════════════════════════════════

def grid_search(space, eval_fn, progress_cb=None, cancel_fn=None, n_workers=1, executor=None, max_results=20, maximize=True):
    """Exhaustive grid search over all parameter combinations."""
    points = space.grid_points()
    total = len(points)
    topk = TopKResults(k=max_results, maximize=maximize)
    done = [0]

    def _eval(pt):
        combo = space.to_dict(pt)
        r = eval_fn(combo)
        r['params'] = combo
        return r

    if n_workers > 1 or executor is not None:
        pool = executor if executor is not None else ThreadPoolExecutor(max_workers=n_workers)
        own_pool = executor is None
        try:
            futures = {}
            for pt in points:
                if cancel_fn and cancel_fn():
                    break
                futures[pool.submit(_eval, pt)] = True

            for f in as_completed(futures):
                if cancel_fn and cancel_fn():
                    break
                topk.add(f.result())
                done[0] += 1
                if progress_cb:
                    progress_cb(done[0], total)
        finally:
            if own_pool:
                pool.shutdown(wait=True)
    else:
        for pt in points:
            if cancel_fn and cancel_fn():
                break
            topk.add(_eval(pt))
            done[0] += 1
            if progress_cb:
                progress_cb(done[0], total)

    return topk.get()


# ════════════════════════════════════════════════════════════
# 2. Random Search
# ════════════════════════════════════════════════════════════

def random_search(space, eval_fn, budget=100, progress_cb=None, cancel_fn=None, n_workers=1, executor=None, max_results=20, maximize=True):
    """Uniform random sampling from the parameter grid."""
    # Deduplicate
    seen = set()
    unique = []
    for _ in range(budget * 3):          # oversample to fill after dedup
        pt = space.random_point()
        key = tuple(pt)
        if key not in seen:
            seen.add(key)
            unique.append(pt)
        if len(unique) >= budget:
            break

    total = len(unique)
    topk = TopKResults(k=max_results, maximize=maximize)
    done = [0]

    def _eval(pt):
        combo = space.to_dict(pt)
        r = eval_fn(combo)
        r['params'] = combo
        return r

    if n_workers > 1 or executor is not None:
        pool = executor if executor is not None else ThreadPoolExecutor(max_workers=n_workers)
        own_pool = executor is None
        try:
            futures = {}
            for pt in unique:
                if cancel_fn and cancel_fn():
                    break
                futures[pool.submit(_eval, pt)] = True
            for f in as_completed(futures):
                if cancel_fn and cancel_fn():
                    break
                topk.add(f.result())
                done[0] += 1
                if progress_cb:
                    progress_cb(done[0], total)
        finally:
            if own_pool:
                pool.shutdown(wait=True)
    else:
        for pt in unique:
            if cancel_fn and cancel_fn():
                break
            topk.add(_eval(pt))
            done[0] += 1
            if progress_cb:
                progress_cb(done[0], total)

    return topk.get()


# ════════════════════════════════════════════════════════════
# 3. Bayesian Optimization (Gaussian Process + EI)
# ════════════════════════════════════════════════════════════

class _GaussianProcess:
    """Minimal GP implementation with RBF kernel."""

    def __init__(self, noise=1e-6):
        self.noise = noise
        self.X = None
        self.y = None
        self.L = None
        self.alpha = None
        self.length_scale = 1.0
        self.variance = 1.0

    def fit(self, X, y):
        self.X = np.array(X, dtype=float)
        self.y = np.array(y, dtype=float)
        n = len(y)
        if n == 0:
            return

        # Auto-tune length scale from median pairwise distance
        if n > 1:
            dists = np.sqrt(np.sum((self.X[:, None] - self.X[None, :]) ** 2, axis=2))
            np.fill_diagonal(dists, np.inf)
            med = np.median(dists[dists < np.inf])
            if med > 0:
                self.length_scale = med

        K = self._rbf(self.X, self.X)
        K += (self.noise + 1e-8) * np.eye(n)

        try:
            self.L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            K += 1e-4 * np.eye(n)
            self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y))

    def predict(self, X_new):
        X_new = np.atleast_2d(X_new)
        if self.X is None or len(self.X) == 0:
            return np.zeros(len(X_new)), np.ones(len(X_new))

        Ks = self._rbf(X_new, self.X)
        mu = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        var = self.variance - np.sum(v ** 2, axis=0)
        var = np.maximum(var, 1e-10)
        return mu, np.sqrt(var)

    def _rbf(self, X1, X2):
        sq = np.sum(X1 ** 2, axis=1, keepdims=True) - 2 * X1 @ X2.T + np.sum(X2 ** 2, axis=1)
        sq = np.maximum(sq, 0)
        return self.variance * np.exp(-0.5 * sq / (self.length_scale ** 2))


def _expected_improvement(mu, sigma, best_y, xi=0.01):
    with np.errstate(divide='ignore', invalid='ignore'):
        z = (mu - best_y - xi) / sigma
        ei = (mu - best_y - xi) * _norm_cdf(z) + sigma * _norm_pdf(z)
        ei = np.where(sigma > 1e-10, ei, 0.0)
    return ei


def bayesian_search(space, eval_fn, budget=100, n_initial=None,
                    progress_cb=None, cancel_fn=None, n_workers=1, executor=None, batch_size=None, max_results=20, maximize=True):
    """Bayesian optimisation with GP-EI. When batch_size > 1, eval_fn(list_of_combos) is used."""
    if n_initial is None:
        n_initial = max(10, 2 * space.dim)
    n_initial = min(n_initial, budget)

    topk = TopKResults(k=max_results, maximize=maximize)
    X_obs, y_obs = [], []
    gp = _GaussianProcess()
    use_batch = batch_size is not None and batch_size > 1

    # Phase 1: random warm-up (parallel when n_workers > 1 or executor)
    phase1_pts = [space.random_point() for _ in range(n_initial)]
    if n_workers > 1 or executor is not None:
        done = [0]
        lock = threading.Lock()
        def _eval_one(pt):
            if cancel_fn and cancel_fn():
                return None
            combo = space.to_dict(pt)
            r = eval_fn(combo)
            r['params'] = combo
            with lock:
                done[0] += 1
                if progress_cb:
                    progress_cb(done[0], budget)
            return (pt, r)
        pool = executor if executor is not None else ThreadPoolExecutor(max_workers=n_workers)
        own_pool = executor is None
        try:
            for out in pool.map(_eval_one, phase1_pts):
                if out is not None:
                    pt, r = out
                    topk.add(r)
                    X_obs.append(space.normalize(pt))
                    y_obs.append(r.get('score', 0))
        finally:
            if own_pool:
                pool.shutdown(wait=True)
    else:
        for i in range(n_initial):
            if cancel_fn and cancel_fn():
                return topk.get()
            pt = phase1_pts[i]
            combo = space.to_dict(pt)
            r = eval_fn(combo)
            r['params'] = combo
            topk.add(r)
            X_obs.append(space.normalize(pt))
            y_obs.append(r.get('score', 0))
            if progress_cb:
                progress_cb(i + 1, budget)

    # Phase 2: GP-guided (batch when batch_size > 1)
    completed = n_initial
    n_cand = max(2000, 200 * space.dim)

    while completed < budget:
        if cancel_fn and cancel_fn():
            break

        take = min(batch_size if use_batch else 1, budget - completed)
        gp.fit(np.array(X_obs), np.array(y_obs))
        best_y = max(y_obs)

        cands = np.random.uniform(0, 1, (n_cand, space.dim))
        mu, sigma = gp.predict(cands)
        ei = _expected_improvement(mu, sigma, best_y)
        top_idx = np.argsort(ei)[::-1][:take]
        next_norms = cands[top_idx]

        next_pts = [space.snap(space.denormalize(next_norms[j])) for j in range(len(top_idx))]
        combos = [space.to_dict(pt) for pt in next_pts]

        if use_batch:
            results_batch = eval_fn(combos)
        else:
            results_batch = [eval_fn(c) for c in combos]

        for r, pt, combo in zip(results_batch, next_pts, combos):
            r['params'] = combo
            topk.add(r)
            X_obs.append(space.normalize(pt))
            y_obs.append(r.get('score', 0))

        completed += len(results_batch)
        if progress_cb:
            progress_cb(completed, budget)

    return topk.get()


# ════════════════════════════════════════════════════════════
# 4. Tree-Parzen Estimators (TPE)
# ════════════════════════════════════════════════════════════

class _KDE1D:
    """1-D Gaussian KDE with Silverman bandwidth."""

    def __init__(self, samples, lo=0.0, hi=1.0):
        self.samples = np.asarray(samples, dtype=float)
        self.n = len(samples)
        self.lo, self.hi = lo, hi
        if self.n > 1:
            std = max(np.std(self.samples), 1e-8)
            iqr = np.percentile(self.samples, 75) - np.percentile(self.samples, 25)
            bw_est = min(std, iqr / 1.34) if iqr > 0 else std
            self.bw = 1.06 * max(bw_est, 1e-8) * self.n ** (-0.2)
        else:
            self.bw = (hi - lo) * 0.1

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        r = np.zeros_like(x)
        for s in self.samples:
            r += np.exp(-0.5 * ((x - s) / self.bw) ** 2)
        r /= (self.n * self.bw * math.sqrt(2 * math.pi))
        # mix with uniform prior
        r = 0.9 * r + 0.1 / max(self.hi - self.lo, 1e-10)
        return r

    def sample(self, n=1):
        idx = np.random.randint(0, self.n, size=n)
        s = self.samples[idx] + np.random.normal(0, self.bw, size=n)
        return np.clip(s, self.lo, self.hi)


def tpe_search(space, eval_fn, budget=100, n_initial=None, gamma=0.25,
               progress_cb=None, cancel_fn=None, n_workers=1, executor=None, batch_size=None, max_results=20, maximize=True):
    """Tree-Parzen Estimator optimization. When batch_size > 1, eval_fn(list_of_combos) is used."""
    if n_initial is None:
        n_initial = max(20, 3 * space.dim)
    n_initial = min(n_initial, budget)

    topk = TopKResults(k=max_results, maximize=maximize)
    X_obs, y_obs = [], []
    use_batch = batch_size is not None and batch_size > 1

    # Phase 1: random (parallel when n_workers > 1 or executor; report in completion order)
    phase1_pts = [space.random_point() for _ in range(n_initial)]
    if n_workers > 1 or executor is not None:
        done = [0]
        lock = threading.Lock()
        def _eval_one(idx_pt):
            idx, pt = idx_pt
            if cancel_fn and cancel_fn():
                return (idx, None)
            combo = space.to_dict(pt)
            r = eval_fn(combo)
            r['params'] = combo
            with lock:
                done[0] += 1
                if progress_cb:
                    progress_cb(done[0], budget)
            return (idx, (pt, r))
        pool = executor if executor is not None else ThreadPoolExecutor(max_workers=n_workers)
        own_pool = executor is None
        try:
            futures = [pool.submit(_eval_one, (i, pt)) for i, pt in enumerate(phase1_pts)]
            by_idx = {}
            for f in as_completed(futures):
                idx, out = f.result()
                if out is not None:
                    pt, r = out
                    by_idx[idx] = (pt, r)
            for i in range(n_initial):
                if i in by_idx:
                    pt, r = by_idx[i]
                    topk.add(r)
                    X_obs.append(space.normalize(pt))
                    y_obs.append(r.get('score', 0))
        finally:
            if own_pool:
                pool.shutdown(wait=True)
    else:
        for i in range(n_initial):
            if cancel_fn and cancel_fn():
                return topk.get()
            pt = phase1_pts[i]
            combo = space.to_dict(pt)
            r = eval_fn(combo)
            r['params'] = combo
            topk.add(r)
            X_obs.append(space.normalize(pt))
            y_obs.append(r.get('score', 0))
            if progress_cb:
                progress_cb(i + 1, budget)

    # Phase 2: TPE-guided (batch when batch_size > 1)
    completed = n_initial
    n_cand = max(200, 25 * space.dim)

    while completed < budget:
        if cancel_fn and cancel_fn():
            break

        take = min(batch_size if use_batch else 1, budget - completed)
        X = np.array(X_obs)
        y = np.array(y_obs)
        n_good = max(1, int(gamma * len(y)))
        ranked = np.argsort(y)[::-1]
        good_idx = ranked[:n_good]
        bad_idx = ranked[n_good:] if len(ranked) > n_good else ranked
        X_good = X[good_idx]
        X_bad = X[bad_idx]

        # Collect top `take` candidates by EI (same surrogate for whole batch)
        cands_ei = []
        for _ in range(n_cand):
            cand = np.zeros(space.dim)
            l_dens = 1.0
            g_dens = 1.0
            for d in range(space.dim):
                kde_l = _KDE1D(X_good[:, d], 0.0, 1.0)
                kde_g = _KDE1D(X_bad[:, d], 0.0, 1.0)
                cand[d] = kde_l.sample(1)[0]
                l_dens *= max(kde_l.pdf(np.array([cand[d]]))[0], 1e-30)
                g_dens *= max(kde_g.pdf(np.array([cand[d]]))[0], 1e-30)
            ei = l_dens / g_dens
            cands_ei.append((ei, cand.copy()))
        cands_ei.sort(key=lambda x: x[0], reverse=True)
        top_cands = [cands_ei[i][1] for i in range(min(take, len(cands_ei)))]

        next_pts = [space.snap(space.denormalize(c)) for c in top_cands]
        combos = [space.to_dict(pt) for pt in next_pts]

        if use_batch:
            results_batch = eval_fn(combos)
        else:
            results_batch = [eval_fn(c) for c in combos]

        for r, pt, combo in zip(results_batch, next_pts, combos):
            r['params'] = combo
            topk.add(r)
            X_obs.append(space.normalize(pt))
            y_obs.append(r.get('score', 0))

        completed += len(results_batch)
        if progress_cb:
            progress_cb(completed, budget)

    return topk.get()


# ════════════════════════════════════════════════════════════
# 5. CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
# ════════════════════════════════════════════════════════════

def cmaes_search(space, eval_fn, budget=100, population_size=None, sigma0=0.3,
                 progress_cb=None, cancel_fn=None, n_workers=1, executor=None, batch_size=None, max_results=20, maximize=True):
    """Standard (μ/μ_w, λ)-CMA-ES in normalised [0,1]^d space. When batch_size is set, eval_fn(list) is used."""
    dim = space.dim
    use_batch = batch_size is not None and batch_size > 1

    # Population parameters
    lam = population_size or (4 + int(3 * math.log(max(dim, 1))))
    mu = lam // 2

    # Recombination weights
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mueff = 1.0 / np.sum(weights ** 2)

    # Adaptation parameters
    cc = (4 + mueff / dim) / (dim + 4 + 2 * mueff / dim)
    cs = (mueff + 2) / (dim + mueff + 5)
    c1 = 2 / ((dim + 1.3) ** 2 + mueff)
    cmu_val = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((dim + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (dim + 1)) - 1) + cs
    chiN = math.sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim ** 2))

    # State vectors
    mean = np.full(dim, 0.5)
    sigma = sigma0
    C = np.eye(dim)
    pc = np.zeros(dim)
    ps = np.zeros(dim)

    topk = TopKResults(k=max_results, maximize=maximize)
    evals = 0
    gen = 0

    while evals < budget:
        if cancel_fn and cancel_fn():
            break
        gen += 1

        # Eigendecomposition
        try:
            eigvals, eigvecs = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 1e-20)
            sqrt_C = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
            inv_sqrt_C = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        except np.linalg.LinAlgError:
            C = np.eye(dim)
            sqrt_C = np.eye(dim)
            inv_sqrt_C = np.eye(dim)

        # Sample λ candidates
        arz = np.random.randn(lam, dim)
        arx = mean + sigma * (arz @ sqrt_C.T)
        arx = np.clip(arx, 0, 1)

        # Evaluate (batch when use_batch, else parallel or serial)
        n_to_eval = min(lam, budget - evals)
        if cancel_fn and cancel_fn():
            break
        if n_to_eval <= 0:
            break

        gen_results = [None] * n_to_eval
        gen_scores = [0.0] * n_to_eval

        if use_batch:
            combos = [space.to_dict(space.snap(space.denormalize(arx[j]))) for j in range(n_to_eval)]
            results_batch = eval_fn(combos)
            for j in range(n_to_eval):
                r = results_batch[j]
                r['params'] = combos[j]
                gen_results[j] = r
                gen_scores[j] = r.get('score', 0)
                evals += 1
                if progress_cb:
                    progress_cb(evals, budget)
        else:
            def _eval_pop_item(args):
                j, arx_j = args
                if evals >= budget or (cancel_fn and cancel_fn()):
                    return (j, None, 0.0)
                pt = space.snap(space.denormalize(arx_j))
                combo = space.to_dict(pt)
                r = eval_fn(combo)
                r['params'] = combo
                sc = r.get('score', 0)
                return (j, r, sc)

            if n_workers > 1 or executor is not None:
                eval_args = [(j, arx[j]) for j in range(n_to_eval)]
                pool = executor if executor is not None else ThreadPoolExecutor(max_workers=n_workers)
                own_pool = executor is None
                try:
                    for j, r, sc in pool.map(_eval_pop_item, eval_args):
                        if r is not None:
                            gen_results[j] = r
                            gen_scores[j] = sc
                            evals += 1
                            if progress_cb:
                                progress_cb(evals, budget)
                finally:
                    if own_pool:
                        pool.shutdown(wait=True)
            else:
                for j in range(n_to_eval):
                    if evals >= budget or (cancel_fn and cancel_fn()):
                        break
                    _, r, sc = _eval_pop_item((j, arx[j]))
                    if r is not None:
                        gen_results[j] = r
                        gen_scores[j] = sc
                        evals += 1
                        if progress_cb:
                            progress_cb(evals, budget)

        # Filter out None (cancelled)
        valid = [(j, gen_results[j], gen_scores[j]) for j in range(n_to_eval) if gen_results[j] is not None]
        if len(valid) < mu:
            break
        scores_arr = np.array([v[2] for v in valid])
        arx_gen = np.array([arx[v[0]] for v in valid])
        for _, r, _ in valid:
            topk.add(r)

        actual_lam = len(valid)

        # Sort descending (maximize)
        ranked = np.argsort(scores_arr)[::-1]

        # Update mean
        old_mean = mean.copy()
        mean = np.sum(weights[:mu, None] * arx_gen[ranked[:mu]], axis=0)
        mean = np.clip(mean, 0, 1)

        mean_diff = (mean - old_mean) / max(sigma, 1e-20)

        # Evolution paths
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (inv_sqrt_C @ mean_diff)
        hs = float(np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN < 1.4 + 2 / (dim + 1))
        pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mueff) * mean_diff

        # Covariance update
        artmp = (arx_gen[ranked[:mu]] - old_mean) / max(sigma, 1e-20)
        C = ((1 - c1 - cmu_val) * C
             + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C)
             + cmu_val * (artmp.T @ np.diag(weights[:mu]) @ artmp))
        C = (C + C.T) / 2  # symmetry

        # Step-size update
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        sigma = np.clip(sigma, 1e-20, 5.0)

    return topk.get()


# ════════════════════════════════════════════════════════════
# 6. Sobol Quasi-Random Sequences + Nelder-Mead Local Search
# ════════════════════════════════════════════════════════════

# Joe-Kuo direction number data (dimensions 2–21)
# (polynomial_degree, coefficient, [initial_m_values])
_JOE_KUO = [
    (1, 0, [1]),                # dim 2
    (1, 1, [1]),                # dim 3
    (2, 1, [1, 1]),             # dim 4
    (2, 1, [1, 3]),             # dim 5
    (2, 2, [1, 1]),             # dim 6
    (3, 1, [1, 1, 1]),          # dim 7
    (3, 4, [1, 3, 3]),          # dim 8
    (3, 2, [1, 3, 1]),          # dim 9
    (3, 4, [1, 1, 1]),          # dim 10
    (3, 7, [1, 1, 3]),          # dim 11
    (3, 3, [1, 3, 1]),          # dim 12
    (4, 1, [1, 1, 1, 1]),       # dim 13
    (4, 4, [1, 1, 3, 1]),       # dim 14
    (4, 2, [1, 3, 1, 1]),       # dim 15
    (4, 7, [1, 1, 3, 3]),       # dim 16
    (4, 11, [1, 3, 3, 1]),      # dim 17
    (4, 13, [1, 3, 1, 3]),      # dim 18
    (4, 14, [1, 1, 1, 3]),      # dim 19
    (5, 1, [1, 1, 1, 1, 1]),    # dim 20
    (5, 18, [1, 3, 1, 3, 3]),   # dim 21
]


def _generate_sobol(n_points, n_dims, skip=1):
    """Generate Sobol quasi-random points in [0, 1)^d."""
    BITS = 30
    scale = 1.0 / (1 << BITS)

    V = np.zeros((n_dims, BITS), dtype=np.int64)

    # Dimension 0: van der Corput base-2
    for j in range(BITS):
        V[0, j] = 1 << (BITS - 1 - j)

    # Higher dimensions
    for d in range(1, n_dims):
        if d - 1 < len(_JOE_KUO):
            s, a, m_init = _JOE_KUO[d - 1]
            for j in range(s):
                V[d, j] = m_init[j] << (BITS - 1 - j)
            for j in range(s, BITS):
                V[d, j] = V[d, j - s] ^ (V[d, j - s] >> s)
                for k in range(1, s):
                    if a & (1 << (s - 1 - k)):
                        V[d, j] ^= V[d, j - k]
        else:
            # Fallback for dims > 21: Halton-style with scrambled primes
            _primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
            base = _primes[min(d, len(_primes) - 1)]
            for j in range(BITS):
                V[d, j] = 1 << (BITS - 1 - j)
            seed = (d * 2654435761) & 0xFFFFFFFF
            for j in range(BITS):
                if (seed >> (j % 32)) & 1:
                    V[d, j] ^= V[d, max(0, j - 1)]

    # Gray-code generation
    result = np.zeros((n_points, n_dims))
    x = np.zeros(n_dims, dtype=np.int64)
    idx = 0
    for i in range(1, skip + n_points + 1):
        c = 0
        val = i - 1
        while val & 1:
            val >>= 1
            c += 1
        c = min(c, BITS - 1)
        x = x ^ V[:, c]
        if i > skip:
            result[idx] = x * scale
            idx += 1
            if idx >= n_points:
                break

    return np.clip(result, 0, 1 - 1e-10)


def _nelder_mead(eval_fn_norm, x0, max_iter=50, tol=1e-6):
    """Nelder-Mead simplex in [0,1]^d, maximizing eval_fn_norm."""
    dim = len(x0)

    simplex = np.zeros((dim + 1, dim))
    simplex[0] = x0.copy()
    for i in range(dim):
        v = x0.copy()
        v[i] = min(v[i] + 0.05, 1.0)
        simplex[i + 1] = v

    scores = np.array([eval_fn_norm(simplex[k]) for k in range(dim + 1)])

    for _ in range(max_iter):
        order = np.argsort(scores)[::-1]
        simplex = simplex[order]
        scores = scores[order]

        if not np.isfinite(scores[0]) or not np.isfinite(scores[-1]) or abs(scores[0] - scores[-1]) < tol:
            break

        centroid = np.mean(simplex[:-1], axis=0)

        # Reflection
        xr = np.clip(centroid + (centroid - simplex[-1]), 0, 1)
        sr = eval_fn_norm(xr)

        if sr > scores[0]:
            xe = np.clip(centroid + 2 * (xr - centroid), 0, 1)
            se = eval_fn_norm(xe)
            if se > sr:
                simplex[-1], scores[-1] = xe, se
            else:
                simplex[-1], scores[-1] = xr, sr
        elif sr > scores[-2]:
            simplex[-1], scores[-1] = xr, sr
        else:
            if sr > scores[-1]:
                xc = np.clip(centroid + 0.5 * (xr - centroid), 0, 1)
            else:
                xc = np.clip(centroid - 0.5 * (centroid - simplex[-1]), 0, 1)
            sc = eval_fn_norm(xc)
            if sc > scores[-1]:
                simplex[-1], scores[-1] = xc, sc
            else:
                for k in range(1, dim + 1):
                    simplex[k] = simplex[0] + 0.5 * (simplex[k] - simplex[0])
                    simplex[k] = np.clip(simplex[k], 0, 1)
                    scores[k] = eval_fn_norm(simplex[k])

    best = np.argmax(scores)
    return simplex[best], scores[best]


def sobol_local_search(space, eval_fn, budget=100, n_sobol=None,
                       n_local_starts=5, progress_cb=None, cancel_fn=None, n_workers=1, executor=None, batch_size=None, max_results=20, maximize=True):
    """Sobol quasi-random exploration → Nelder-Mead local refinement. When batch_size > 1, Phase 1 uses eval_fn(list)."""
    if n_sobol is None:
        n_sobol = max(budget * 2 // 3, 10)
    n_sobol = min(n_sobol, budget)

    topk = TopKResults(k=max_results, maximize=maximize)
    evals = [0]
    X_exp, y_exp = [], []
    lock = threading.Lock()
    use_batch = batch_size is not None and batch_size > 1

    # Phase 1: Sobol exploration (batched when use_batch, else parallel or serial)
    sobol_pts = _generate_sobol(n_sobol, space.dim, skip=1)
    if use_batch:
        i = 0
        while i < n_sobol and evals[0] < budget:
            if cancel_fn and cancel_fn():
                break
            chunk_size = min(batch_size, n_sobol - i, budget - evals[0])
            chunk_pts = [space.snap(space.denormalize(sobol_pts[i + j])) for j in range(chunk_size)]
            combos = [space.to_dict(pt) for pt in chunk_pts]
            results_batch = eval_fn(combos)
            for j, r in enumerate(results_batch):
                r['params'] = combos[j]
                topk.add(r)
                X_exp.append(sobol_pts[i + j])
                y_exp.append(r.get('score', 0))
                evals[0] += 1
                if progress_cb:
                    progress_cb(evals[0], budget)
            i += chunk_size
    elif n_workers > 1 or executor is not None:
        def _eval_sobol(i):
            if evals[0] >= budget or (cancel_fn and cancel_fn()):
                return None
            pt = space.snap(space.denormalize(sobol_pts[i]))
            combo = space.to_dict(pt)
            r = eval_fn(combo)
            r['params'] = combo
            with lock:
                evals[0] += 1
                if progress_cb:
                    progress_cb(evals[0], budget)
            return (i, pt, r, r.get('score', 0))
        pool = executor if executor is not None else ThreadPoolExecutor(max_workers=n_workers)
        own_pool = executor is None
        try:
            for out in pool.map(_eval_sobol, range(n_sobol)):
                if out is not None:
                    i, _, r, sc = out
                    topk.add(r)
                    X_exp.append(sobol_pts[i])
                    y_exp.append(sc)
                if evals[0] >= budget:
                    break
        finally:
            if own_pool:
                pool.shutdown(wait=True)
    else:
        for i in range(n_sobol):
            if evals[0] >= budget or (cancel_fn and cancel_fn()):
                break
            pt = space.snap(space.denormalize(sobol_pts[i]))
            combo = space.to_dict(pt)
            r = eval_fn(combo)
            r['params'] = combo
            topk.add(r)
            X_exp.append(sobol_pts[i])
            y_exp.append(r.get('score', 0))
            evals[0] += 1
            if progress_cb:
                progress_cb(evals[0], budget)

    if evals[0] >= budget or (cancel_fn and cancel_fn()):
        return topk.get()

    # Phase 2: local search around best points (parallel when n_workers > 1)
    y_arr = np.array(y_exp)
    top_idx = np.argsort(y_arr)[::-1][:n_local_starts]

    local_iters = max(3, (budget - evals[0]) // max(n_local_starts * (space.dim + 2), 1))

    def _eval_norm(x_norm):
        with lock:
            if evals[0] >= budget or (cancel_fn and cancel_fn()):
                return float('-inf')
        pt = space.snap(space.denormalize(x_norm))
        combo = space.to_dict(pt)
        r = eval_fn(combo)
        r['params'] = combo
        with lock:
            topk.add(r)
            evals[0] += 1
            if progress_cb:
                progress_cb(evals[0], budget)
        return r.get('score', 0)

    if (n_workers > 1 or executor is not None) and n_local_starts > 1:
        def _run_local(start_idx):
            if evals[0] >= budget or (cancel_fn and cancel_fn()):
                return
            _nelder_mead(_eval_norm, np.array(X_exp[start_idx]), max_iter=local_iters)
        pool = executor if executor is not None else ThreadPoolExecutor(max_workers=min(n_workers, n_local_starts))
        own_pool = executor is None
        try:
            list(pool.map(_run_local, top_idx))
        finally:
            if own_pool:
                pool.shutdown(wait=True)
    else:
        for ti in top_idx:
            if evals[0] >= budget or (cancel_fn and cancel_fn()):
                break
            _nelder_mead(_eval_norm, np.array(X_exp[ti]), max_iter=local_iters)

    return topk.get()


# ════════════════════════════════════════════════════════════
# 7. Walk-Forward Analysis (WFA)
# ════════════════════════════════════════════════════════════

def compute_fold_metrics(trades: List[Dict]) -> Dict[str, float]:
    """
    Compute standard performance metrics from a subset of trades.

    Each trade dict must have at least: { 'pnl': float }
    Returns dict with: total_pnl, total_trades, win_rate, profit_factor,
    sharpe, sortino, calmar, max_drawdown, avg_trade, avg_win, avg_loss.
    """
    zero = {
        "total_pnl": 0, "total_trades": 0, "win_rate": 0,
        "profit_factor": 0, "sharpe": 0, "sortino": 0,
        "max_drawdown": 0, "avg_trade": 0, "calmar": 0,
        "avg_win": 0, "avg_loss": 0,
    }
    if not trades:
        return zero

    pnls = [t.get("pnl", 0) for t in trades]
    n = len(pnls)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    total_pnl = sum(pnls)
    win_pnl = sum(wins)
    loss_pnl = sum(losses)

    # Equity curve & max drawdown
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for p in pnls:
        cum += p
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd

    pf = abs(win_pnl / loss_pnl) if loss_pnl != 0 else 999.99
    if math.isinf(pf) or math.isnan(pf):
        pf = 999.99

    m = {
        "total_pnl": total_pnl,
        "total_trades": n,
        "win_rate": len(wins) / n * 100 if n else 0,
        "profit_factor": min(pf, 999.99),
        "max_drawdown": max_dd,
        "avg_trade": total_pnl / n if n else 0,
        "avg_win": win_pnl / len(wins) if wins else 0,
        "avg_loss": loss_pnl / len(losses) if losses else 0,
    }

    # Sharpe / Sortino / Calmar
    if n > 1:
        mean_pnl = np.mean(pnls)
        std_pnl = np.std(pnls, ddof=1)
        m["sharpe"] = float(mean_pnl / std_pnl * math.sqrt(252)) if std_pnl > 0 else 0
        down = [p for p in pnls if p < 0]
        d_std = np.std(down, ddof=1) if len(down) > 1 else 1.0
        m["sortino"] = float(mean_pnl / d_std * math.sqrt(252)) if d_std > 0 else 0
        m["calmar"] = total_pnl / max_dd if max_dd > 0 else 0
    else:
        m["sharpe"] = m["sortino"] = m["calmar"] = 0

    return m


def walk_forward_score(
    trades: List[Dict],
    n_splits: int = 5,
    anchored: bool = True,
    score_key: str = "sharpe",
) -> Dict:
    """
    Walk-Forward Analysis scoring.

    Splits trades chronologically into ``n_splits`` groups.
    For each test fold (starting after a minimum number of in-sample folds):
        IS = preceding groups  (anchored → from start; rolling → fixed window)
        OOS = current group
    Returns dict with average OOS score and per-fold details.

    Parameters
    ----------
    trades : list of trade dicts with 'exit_time' and 'pnl'
    n_splits : number of chronological splits (default 5)
    anchored : True = anchored WFA (IS grows); False = rolling window
    score_key : metric key to optimise on (e.g. 'sharpe', 'profit_factor')

    Returns
    -------
    dict: { 'oos_score': float, 'fold_scores': list, 'fold_details': list }
    """
    result = {"oos_score": 0.0, "fold_scores": [], "fold_details": []}

    if not trades or len(trades) < n_splits * 2:
        return result

    # Sort by exit time
    sorted_trades = sorted(trades, key=lambda t: t.get("exit_time", ""))
    n = len(sorted_trades)

    # Build groups
    group_size = n // n_splits
    groups = []
    for i in range(n_splits):
        start = i * group_size
        end = (i + 1) * group_size if i < n_splits - 1 else n
        groups.append(sorted_trades[start:end])

    # Minimum IS folds before first OOS evaluation
    min_is = max(2, n_splits // 2)

    oos_scores = []
    fold_details = []

    for oos_idx in range(min_is, n_splits):
        if anchored:
            is_trades = [t for g in groups[:oos_idx] for t in g]
        else:
            is_start = max(0, oos_idx - min_is)
            is_trades = [t for g in groups[is_start:oos_idx] for t in g]

        oos_trades = groups[oos_idx]
        if not oos_trades:
            continue

        is_metrics = compute_fold_metrics(is_trades)
        oos_metrics = compute_fold_metrics(oos_trades)
        oos_val = oos_metrics.get(score_key, 0)
        if oos_val is None or (not isinstance(oos_val, (int, float))):
            oos_val = 0.0
        oos_scores.append(oos_val)

        fold_details.append({
            "fold": oos_idx + 1,
            "is_trades": len(is_trades),
            "oos_trades": len(oos_trades),
            "is_score": round(is_metrics.get(score_key, 0), 4),
            "oos_score": round(oos_val, 4),
            "oos_pnl": round(oos_metrics.get("total_pnl", 0), 2),
        })

    avg_oos = sum(oos_scores) / len(oos_scores) if oos_scores else 0.0
    result["oos_score"] = avg_oos
    result["fold_scores"] = [round(s, 4) for s in oos_scores]
    result["fold_details"] = fold_details
    return result


# ════════════════════════════════════════════════════════════
# 8. Combinatorial Purged Cross-Validation (CPCV)
# ════════════════════════════════════════════════════════════

def cpcv_score(
    trades: List[Dict],
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge_pct: float = 0.01,
    embargo_pct: float = 0.01,
    score_key: str = "sharpe",
) -> Dict:
    """
    Combinatorial Purged Cross-Validation scoring.

    From Marcos López de Prado, *Advances in Financial Machine Learning*.

    Generates all C(n_groups, n_test_groups) train/test splits.
    Purges observations near train/test boundaries to prevent leakage.
    Applies an embargo period after each purge zone.

    Parameters
    ----------
    trades : list of trade dicts with 'exit_time' and 'pnl'
    n_groups : number of chronological groups (default 6)
    n_test_groups : groups used as test per split (default 2)
    purge_pct : fraction of total trades to remove near boundaries (default 1%)
    embargo_pct : fraction of total trades to embargo after test (default 1%)
    score_key : metric key to optimise on

    Returns
    -------
    dict: { 'oos_score': float, 'fold_scores': list, 'n_paths': int,
            'fold_details': list }
    """
    result = {"oos_score": 0.0, "fold_scores": [], "n_paths": 0,
              "fold_details": []}

    if not trades or len(trades) < n_groups * 2:
        return result

    sorted_trades = sorted(trades, key=lambda t: t.get("exit_time", ""))
    n = len(sorted_trades)

    # Build groups
    group_size = n // n_groups
    group_ranges = []           # (start_idx, end_idx) inclusive-exclusive
    for i in range(n_groups):
        start = i * group_size
        end = (i + 1) * group_size if i < n_groups - 1 else n
        group_ranges.append((start, end))

    purge_n = max(1, int(n * purge_pct))
    embargo_n = max(1, int(n * embargo_pct))

    # Generate all C(n_groups, n_test_groups) combinations
    test_combos = list(itertools.combinations(range(n_groups), n_test_groups))
    result["n_paths"] = len(test_combos)

    oos_scores = []
    fold_details = []

    for combo_idx, test_group_ids in enumerate(test_combos):
        train_group_ids = [i for i in range(n_groups) if i not in test_group_ids]

        # Collect raw test indices
        test_idx = set()
        for tg in test_group_ids:
            s, e = group_ranges[tg]
            test_idx.update(range(s, e))

        # Collect raw train indices
        train_idx = set()
        for tg in train_group_ids:
            s, e = group_ranges[tg]
            train_idx.update(range(s, e))

        # Purge: remove train observations near each test boundary
        purged = set()
        for tg in test_group_ids:
            ts, te = group_ranges[tg]
            # Remove train trades just before test group starts
            for idx in range(max(0, ts - purge_n), ts):
                purged.add(idx)
            # Embargo: remove trades just after test group ends
            for idx in range(te, min(n, te + embargo_n)):
                purged.add(idx)

        train_idx -= purged
        test_idx -= purged

        # Score on OOS trades
        oos_trades = [sorted_trades[i] for i in sorted(test_idx)]
        if not oos_trades:
            continue

        oos_metrics = compute_fold_metrics(oos_trades)
        oos_val = oos_metrics.get(score_key, 0)
        if oos_val is None or (not isinstance(oos_val, (int, float))):
            oos_val = 0.0
        oos_scores.append(oos_val)

        fold_details.append({
            "combo": combo_idx + 1,
            "test_groups": list(test_group_ids),
            "train_trades": len(train_idx),
            "oos_trades": len(oos_trades),
            "purged_trades": len(purged),
            "oos_score": round(oos_val, 4),
            "oos_pnl": round(oos_metrics.get("total_pnl", 0), 2),
        })

    avg_oos = sum(oos_scores) / len(oos_scores) if oos_scores else 0.0
    result["oos_score"] = avg_oos
    result["fold_scores"] = [round(s, 4) for s in oos_scores]
    result["fold_details"] = fold_details
    return result


# ════════════════════════════════════════════════════════════
# Dispatcher
# ════════════════════════════════════════════════════════════

def run_optimization(method, space, eval_fn, *,
                     budget=100, maximize=True,
                     progress_cb=None, cancel_fn=None,
                     n_workers=1, executor=None, **kwargs):
    """
    Run the chosen optimisation method.

    Returns list of result dicts sorted by score.
    executor: optional ProcessPoolExecutor or ThreadPoolExecutor for parallel eval.
    """
    # For minimisation, negate scores internally then flip back
    if not maximize:
        _orig = eval_fn
        def eval_fn(params):
            if isinstance(params, list):
                out = _orig(params)
                for r in out:
                    r['score'] = -r.get('score', 0)
                return out
            r = _orig(params)
            r['score'] = -r.get('score', 0)
            return r

    batch_size = kwargs.get('batch_size')  # When set, optimizers call eval_fn(list_of_combos)
    max_results = kwargs.get('max_results', 20)  # Cap in-memory results to top 20

    if method == 'grid':
        out = grid_search(space, eval_fn, progress_cb, cancel_fn, n_workers, executor,
                          max_results=max_results, maximize=maximize)
    elif method == 'random':
        out = random_search(space, eval_fn, budget, progress_cb, cancel_fn, n_workers, executor,
                            max_results=max_results, maximize=maximize)
    elif method == 'bayesian':
        out = bayesian_search(space, eval_fn, budget,
                              kwargs.get('n_initial'), progress_cb, cancel_fn, n_workers, executor,
                              batch_size=batch_size, max_results=max_results, maximize=maximize)
    elif method == 'tpe':
        out = tpe_search(space, eval_fn, budget,
                         kwargs.get('n_initial'), kwargs.get('gamma', 0.25),
                         progress_cb, cancel_fn, n_workers, executor,
                         batch_size=batch_size, max_results=max_results, maximize=maximize)
    elif method == 'cmaes':
        out = cmaes_search(space, eval_fn, budget,
                           kwargs.get('population_size'), kwargs.get('sigma0', 0.3),
                           progress_cb, cancel_fn, n_workers, executor,
                           batch_size=batch_size, max_results=max_results, maximize=maximize)
    elif method == 'sobol':
        out = sobol_local_search(space, eval_fn, budget,
                                 kwargs.get('n_sobol'), kwargs.get('n_local_starts', 5),
                                 progress_cb, cancel_fn, n_workers, executor,
                                 batch_size=batch_size, max_results=max_results, maximize=maximize)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Un-negate
    if not maximize:
        for r in out:
            r['score'] = -r.get('score', 0)

    out.sort(key=lambda r: r.get('score', 0), reverse=maximize)
    return out
