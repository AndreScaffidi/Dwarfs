"""CATHODE-style background interpolation for the EagleEye 3x3 window.

THE MAPPING. CATHODE (Hallin et al. 2021, arXiv:2109.00546) trains a conditional
density estimator on sidebands, interpolates it into the signal region, and samples
synthetic background there. Here:

    signal region  <->  the central tile Y
    sidebands      <->  the 8 surrounding reference tiles
    condition m    <->  sky position (dra, ddec) relative to the grid centre
    features x     <->  proper motion (pmra, pmdec)

The geometry is unusually kind to this. CATHODE's validity rests on INTERPOLATING the
sideband density into the signal region rather than extrapolating, and here the signal
region is a hole at the centre of a ring of training data -- interpolation in two
dimensions, surrounded on all sides. A mass sideband only ever brackets the signal
region from two.

THE FACTORISATION. A synthetic star needs a position and a proper motion, so the
density is split

    p(dra, ddec, pmra, pmdec) = lambda(dra, ddec) * p(pmra, pmdec | dra, ddec)

with `lambda` a smooth spatial rate (2-D polynomial in log-density, fitted on the ring
and evaluated in the hole) and the conditional a small autoregressive flow. Both are
fitted ONLY on reference stars, so nothing in Y informs the background model.

WHAT THIS IS AND IS NOT. The flow is smooth, so its samples lack whatever texture sits
below its effective resolution, while real sky has structure at every scale. A null
built from it is therefore mildly OPTIMISTIC -- it is a better background than the
4-D uniform cube in bootstrap_gamma_null_uniform, not a perfect one. `aa_test` below
measures how much, in the method's own units, rather than leaving it to argument.

Signal contamination is the other hazard: an extended object's tails reach into the
reference tiles, the flow learns them, and the excess quietly disappears. Equalisation
is run first to cut localised overdensities, which handles globulars and the like; it
does not handle a smooth tidal halo.
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------
# A conditional autoregressive flow, written out for 2-D features.
# ----------------------------------------------------------------------
def _torch():
    import torch
    return torch


class CondMAF:
    """Conditional masked autoregressive flow, D-dimensional features on an n-D context.

        z_1 = (x_1 - mu_1(c))          / exp(s_1(c))
        z_d = (x_d - mu_d(x_{<d}, c))  / exp(s_d(x_{<d}, c))

    One small network per feature dimension per block, which is explicit rather than
    masked -- at D = 2 to 5 that is cheaper to read than a MADE and no slower. Blocks
    are separated by a cyclic roll of the feature axis so every dimension gets to be
    conditioned on the others. Trained by maximum likelihood against a standard
    normal base.
    """

    def __init__(self, n_context, n_features=2, n_blocks=5, hidden=64, seed=0):
        torch = _torch()
        torch.manual_seed(int(seed))
        self.torch = torch
        nn = torch.nn
        self.n_context = int(n_context)
        self.D = int(n_features)

        def mlp(n_in):
            return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 2))
        # net d sees the d features before it, plus the context
        self.blocks = [[mlp(d + self.n_context) for d in range(self.D)]
                       for _ in range(int(n_blocks))]
        self.params = [p for b in self.blocks for net in b for p in net.parameters()]
        self.x_mean = self.x_std = self.c_mean = self.c_std = None

    # -- the transform, both directions -------------------------------------
    def _forward(self, x, c):
        """data -> noise, returning log|det J|. All dimensions at once: x is known."""
        torch = self.torch
        logdet = torch.zeros(x.shape[0])
        for nets in self.blocks:
            zs = []
            for d, net in enumerate(nets):
                h = net(torch.cat([x[:, :d], c], dim=1))
                mu, sc = h[:, 0], torch.clamp(h[:, 1], -6.0, 6.0)
                zs.append((x[:, d] - mu) * torch.exp(-sc))
                logdet = logdet - sc
            x = torch.roll(torch.stack(zs, dim=1), 1, dims=1)
        return x, logdet

    def _inverse(self, z, c):
        """noise -> data. Sequential in d: x_d needs x_{<d}."""
        torch = self.torch
        for nets in reversed(self.blocks):
            z = torch.roll(z, -1, dims=1)
            xs = []
            for d, net in enumerate(nets):
                prev = torch.stack(xs, dim=1) if xs else z[:, :0]
                h = net(torch.cat([prev, c], dim=1))
                mu, sc = h[:, 0], torch.clamp(h[:, 1], -6.0, 6.0)
                xs.append(mu + z[:, d] * torch.exp(sc))
            z = torch.stack(xs, dim=1)
        return z

    # -- fit / sample --------------------------------------------------------
    def fit(self, x, c, *, n_epochs=300, batch=4096, lr=2e-3, val_frac=0.15,
            patience=30, verbose=True):
        torch = self.torch
        x = np.asarray(x, float); c = np.asarray(c, float)
        if x.ndim == 1:
            x = x[:, None]
        assert x.shape[1] == self.D, f"expected {self.D} features, got {x.shape[1]}"
        self.x_mean, self.x_std = x.mean(0), x.std(0) + 1e-12
        self.c_mean, self.c_std = c.mean(0), c.std(0) + 1e-12
        X = torch.tensor((x - self.x_mean) / self.x_std, dtype=torch.float32)
        C = torch.tensor((c - self.c_mean) / self.c_std, dtype=torch.float32)

        n = len(X); rng = np.random.default_rng(0)
        perm = rng.permutation(n); n_val = int(val_frac * n)
        vi, ti = perm[:n_val], perm[n_val:]
        opt = torch.optim.Adam(self.params, lr=lr)
        best, best_state, bad, ep = np.inf, None, 0, 0
        for ep in range(int(n_epochs)):
            idx = ti[rng.permutation(len(ti))]
            for s0 in range(0, len(idx), batch):
                bidx = idx[s0:s0 + batch]
                opt.zero_grad()
                z, ld = self._forward(X[bidx], C[bidx])
                loss = (0.5 * (z ** 2).sum(1) - ld).mean()   # -log p, up to a constant
                loss.backward(); opt.step()
            with torch.no_grad():
                z, ld = self._forward(X[vi], C[vi])
                vl = float((0.5 * (z ** 2).sum(1) - ld).mean())
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = [[{k: v.clone() for k, v in net.state_dict().items()}
                               for net in b] for b in self.blocks]
            else:
                bad += 1
                if bad >= patience:
                    break
            if verbose and ep % 25 == 0:
                print(f"    epoch {ep:4d}  val -logp {vl:8.4f}"
                      + ("  *" if bad == 0 else ""), flush=True)
        if best_state is not None:
            for b, sb in zip(self.blocks, best_state):
                for net, st in zip(b, sb):
                    net.load_state_dict(st)
        if verbose:
            print(f"    done: best val -logp {best:.4f} after {ep+1} epochs "
                  f"({self.D}-D features)")
        self.val_logp = -best
        return self

    def sample(self, c, *, seed=0):
        torch = self.torch
        c = np.asarray(c, float)
        g = torch.Generator().manual_seed(int(seed))
        C = torch.tensor((c - self.c_mean) / self.c_std, dtype=torch.float32)
        z = torch.randn(len(C), self.D, generator=g)
        with torch.no_grad():
            x = self._inverse(z, C).numpy()
        return x * self.x_std + self.x_mean


# ----------------------------------------------------------------------
# The spatial rate: fitted on the ring, evaluated in the hole
# ----------------------------------------------------------------------
def _design(dra, ddec, deg):
    """Polynomial design matrix in two variables up to total degree `deg`."""
    cols = [np.ones_like(dra)]
    for d in range(1, int(deg) + 1):
        for i in range(d + 1):
            cols.append(dra ** (d - i) * ddec ** i)
    return np.column_stack(cols)


class SpatialRate:
    """Smooth stellar surface density, fitted where there is data and extrapolated
    into the central tile.

    Counts are binned on a grid finer than a tile (so a quadratic has something to
    bite on -- eight tiles would give eight numbers for six coefficients), the fit
    is to log-density with Poisson weights, and bins inside Y are excluded so that
    nothing in the signal region informs the background.
    """

    def __init__(self, deg=2, n_bins=12):
        self.deg, self.n_bins = int(deg), int(n_bins)

    def fit(self, dra, ddec, h, *, verbose=True):
        e = np.linspace(-3 * h, 3 * h, self.n_bins + 1)
        cnt, _, _ = np.histogram2d(dra, ddec, bins=[e, e])
        cx, cy = 0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] + e[:-1])
        gx, gy = np.meshgrid(cx, cy, indexing="ij")
        area = (e[1] - e[0]) ** 2
        inY = (np.abs(gx) < h) & (np.abs(gy) < h)        # the hole: never fitted
        use = (~inY) & (cnt > 0)
        A = _design(gx[use], gy[use], self.deg)
        y = np.log(cnt[use] / area)
        w = np.sqrt(cnt[use])                            # Poisson: var(log N) ~ 1/N
        self.coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        self.h = float(h)
        pred = A @ self.coef
        self.rms = float(np.sqrt(np.average((y - pred) ** 2, weights=cnt[use])))
        if verbose:
            lo, hi = np.exp(pred.min()), np.exp(pred.max())
            print(f"  spatial rate: degree {self.deg}, {int(use.sum())} bins outside Y, "
                  f"rms {self.rms:.3f} dex")
            print(f"    fitted density ranges {lo:.0f} to {hi:.0f} per deg^2 "
                  f"({hi/lo:.2f}x across the window)")
            print(f"    predicted in Y: {self.predict(np.zeros(1), np.zeros(1))[0]:.0f}"
                  f" per deg^2 at the centre")
        return self

    def predict(self, dra, ddec):
        return np.exp(_design(np.asarray(dra, float), np.asarray(ddec, float),
                              self.deg) @ self.coef)

    def expected_count(self, h, n_grid=200, h_dra=None):
        """Integral of the rate over the test tile.

        `h_dra` is the half-width in the COS-CORRECTED dra, which is not h: the
        pipeline cuts cells 2h wide in RAW RA (split_into_3x3), so the tile spans
        h*cos(dec) once the cos factor is applied. Getting this wrong puts 1-cos(dec)
        of the synthetic reference outside the test footprint, where it contributes
        X-only neighbours and biases Upsilon down along the dra edges.
        """
        hx = float(h if h_dra is None else h_dra)
        gx = np.linspace(-hx, hx, n_grid)
        gy = np.linspace(-h, h, n_grid)
        mx, my = np.meshgrid(gx, gy, indexing="ij")
        return float(self.predict(mx.ravel(), my.ravel()).mean() * (2 * hx) * (2 * h))

    def sample_positions(self, n, h, *, h_dra=None, seed=0):
        """Rejection sampling inside the tile, proportional to the fitted rate."""
        hx = float(h if h_dra is None else h_dra)
        rng = np.random.default_rng(seed)
        gx = np.linspace(-hx, hx, 101)
        gy = np.linspace(-h, h, 101)
        mx, my = np.meshgrid(gx, gy, indexing="ij")
        lmax = self.predict(mx.ravel(), my.ravel()).max() * 1.05
        out = []
        got = 0
        while got < n:
            m = int(max(1024, 2.2 * (n - got)))
            p = np.column_stack([rng.uniform(-hx, hx, m), rng.uniform(-h, h, m)])
            keep = rng.uniform(0, lmax, m) < self.predict(p[:, 0], p[:, 1])
            out.append(p[keep]); got += int(keep.sum())
        return np.vstack(out)[:n]


# ----------------------------------------------------------------------
# Putting it together
# ----------------------------------------------------------------------
def equalised_reference_stars(r, ra0, dec0, h, *, kM="auto", p_ext=1e-3,
                              null_N=200_000, dpa_Z=2.65, srb_threshold=5.0,
                              max_passes=3, n_jobs=8, verbose=True):
    """The 8 reference tiles with localised overdensities cut out.

    Runs the pipeline's own `equalise_references`, then maps the removed rows back
    to the star table so the survivors can be used as training data in sky
    coordinates rather than in the scaled feature space.

    Returns a dict with per-tile row indices into `r`, the removed source_ids, and
    the 3x3 bookkeeping.
    """
    import analyze_known_dwarfs as akd
    import robustness as rb

    Y, X_refs, parts, scale = akd.make_Xrefs_and_Y_from_window_3x3(
        r, ra0, dec0, h, fit_scaling_on="all", do_robust_scale=True)
    nXs = [len(x) for x in X_refs]
    kM_eff = rb.resolve_km(kM, nXs, len(Y))[0]
    if verbose:
        print(f"window: n_Y={len(Y)}, n_X={nXs}, K_M={kM_eff}")

    X_eq, info = rb.equalise_references(
        Y, X_refs, kM=kM_eff, p_ext=p_ext, null_N=null_N, dpa_Z=dpa_Z,
        n_jobs=n_jobs, srb_threshold=srb_threshold, max_passes=max_passes,
        verbose=verbose)

    sid = np.asarray(r["source_id"], dtype="int64")
    kept_rows, removed_sids = [], set()
    for j, rows in enumerate(parts["ref_idx_list"]):
        rows = np.asarray(rows, int)
        rem = np.asarray(info["removed_idx"][j], int)
        mask = np.ones(rows.size, bool)
        if rem.size:
            mask[rem] = False
            removed_sids.update(int(s) for s in sid[rows[rem]])
        kept_rows.append(rows[mask])
    if verbose:
        n_rm = sum(len(np.asarray(x, int)) for x in info["removed_idx"])
        print(f"equalisation removed {n_rm} stars "
              f"({100*n_rm/sum(nXs):.2f}% of the references)")
    return {"ref_rows": kept_rows, "test_rows": np.asarray(parts["test_idx"], int),
            "removed_sids": removed_sids, "parts": parts, "scale": scale,
            "kM": kM_eff, "eq_info": info}


PM_FEATURES  = ("pmra", "pmdec")
CMD_FEATURES = ("pmra", "pmdec", "bp_rp", "phot_g_mean_mag")


def fit_background(r, ra0, dec0, h, *, eq=None, n_blocks=5, hidden=64,
                   n_epochs=300, rate_deg=2, rate_bins=12, seed=0,
                   features=PM_FEATURES, verbose=True, **eq_kw):
    """Fit lambda(position) and p(features | position) on the EQUALISED references.

    Nothing in Y is used. `eq` may be a previous `equalised_reference_stars` result,
    to avoid paying for equalisation twice.

    `features` is the list of columns the flow models, conditioned on sky position.
    PM_FEATURES is proper motion alone; CMD_FEATURES adds colour and magnitude.

    WHY COLOUR AND MAGNITUDE ARE WORTH ADDING. On the injected mocks the CMD is the
    strongest discriminant available -- at log M* = 4 the 26 surviving members traced
    a clean red giant branch while being invisible in proper motion. The reason they
    cannot simply be bolted onto the 8-fold scheme is that the field CMD varies
    across the window through extinction and survey depth, so reference tiles would
    mismatch in exactly the dimensions being added. A position-conditional model
    absorbs that variation by construction, which is what makes them usable here.

    Rows with a non-finite feature are dropped (a few hundred in a Gaia field lack
    bp_rp); the count is reported rather than silently absorbed.
    """
    if eq is None:
        eq = equalised_reference_stars(r, ra0, dec0, h, verbose=verbose, **eq_kw)
    features = tuple(features)
    missing = [c for c in features if c not in r]
    if missing:
        raise KeyError(f"features {missing} are not in the star table; available: "
                       f"{sorted(r)}")
    rows = np.concatenate(eq["ref_rows"])
    cd = np.cos(np.deg2rad(float(dec0)))
    dra = ((np.asarray(r["ra"], float)[rows] - ra0 + 180) % 360 - 180) * cd
    ddec = np.asarray(r["dec"], float)[rows] - dec0
    pm = np.column_stack([np.asarray(r[c], float)[rows] for c in features])

    ok = np.isfinite(pm).all(axis=1)
    if not ok.all():
        if verbose:
            print(f"  dropping {int((~ok).sum())} of {len(rows)} reference stars with "
                  f"a non-finite feature ({100*(~ok).mean():.2f}%)")
        rows, dra, ddec, pm = rows[ok], dra[ok], ddec[ok], pm[ok]
    if verbose:
        print(f"\ntraining on {len(rows):,} equalised reference stars; "
              f"features = {features}")

    rate = SpatialRate(deg=rate_deg, n_bins=rate_bins).fit(dra, ddec, h, verbose=verbose)
    if verbose:
        print(f"  conditional flow: {len(features)}-D features on 2-D "
              f"position, {n_blocks} blocks")
    flow = CondMAF(n_context=2, n_features=len(features), n_blocks=n_blocks,
                   hidden=hidden, seed=seed)
    flow.fit(pm, np.column_stack([dra, ddec]), n_epochs=n_epochs, verbose=verbose)
    return {"rate": rate, "flow": flow, "eq": eq, "h": float(h),
            "features": features,
            "ra0": float(ra0), "dec0": float(dec0), "cd": cd,
            "train_rows": rows, "n_train": len(rows),
            # the support of the REAL data. The pipeline cuts |pm| <= 5, so Y is
            # bounded; a sample from the flow must be too, or X and Y differ in a
            # way that has nothing to do with the sky.
            "pm_lo": pm.min(axis=0), "pm_hi": pm.max(axis=0)}


def sample_reference(bkg, *, n=None, factor=1.0, seed=0, pm_bounds=None,
                     verbose=True):
    """Synthetic background inside the Y tile: positions from lambda, pm from the flow.

    The synthetic stars occupy the SAME (dra, ddec) box as Y. That is deliberate --
    it is what the per-tile recentring achieves for real references, and it is what
    lets EagleEye compare the two samples in one feature space.

    `factor` scales the count above the fitted expectation; a larger reference drives
    p_hat = n_Y/(n_X+n_Y) down, which raises the Upsilon ceiling and relaxes the
    locality bound, at no cost in background uncertainty because the background is
    generated rather than measured.
    """
    h = bkg["h"]
    h_dra = h * bkg["cd"]          # the tile is 2h wide in RAW RA, hence h*cos(dec)
    n_exp = bkg["rate"].expected_count(h, h_dra=h_dra)
    if n is None:
        n = int(round(factor * n_exp))
    feats = bkg.get("features", ("pmra", "pmdec"))
    lo = bkg["pm_lo"] if pm_bounds is None else np.asarray(pm_bounds[0], float)
    hi = bkg["pm_hi"] if pm_bounds is None else np.asarray(pm_bounds[1], float)

    pos = bkg["rate"].sample_positions(int(n), h, h_dra=h_dra, seed=seed)
    pm = bkg["flow"].sample(pos, seed=seed + 1)

    # REJECTION. The flow's base is an unbounded Gaussian and its scale is an
    # exponential, so a draw in the tail can land at |pm| of hundreds -- far outside
    # anything the |pm| <= 5 cut leaves in Y. Redraw those until they are in support.
    # The rejected fraction is a flow-quality number in its own right: a well
    # calibrated model should lose well under a percent here.
    bad = np.any((pm < lo) | (pm > hi), axis=1)
    n_bad0, tries = int(bad.sum()), 0
    while bad.any() and tries < 40:
        tries += 1
        pos[bad] = bkg["rate"].sample_positions(int(bad.sum()), h, h_dra=h_dra,
                                                seed=seed + 100 + tries)
        pm[bad] = bkg["flow"].sample(pos[bad], seed=seed + 200 + tries)
        bad = np.any((pm < lo) | (pm > hi), axis=1)
    if bad.any():          # give up on the stragglers rather than loop forever
        keep = ~bad
        pos, pm = pos[keep], pm[keep]

    if verbose:
        print(f"synthetic reference: {len(pm):,} stars "
              f"(rate predicts {n_exp:.0f} in Y, factor {len(pm)/n_exp:.2f})")
        print("  support (from the training data): "
              + ", ".join(f"{c} [{a:.2f}, {b:.2f}]"
                          for c, a, b in zip(feats, lo, hi)))
        print(f"  out-of-support draws: {n_bad0} of {n} "
              f"({100*n_bad0/max(n,1):.2f}%)"
              + (f", {int(bad.sum())} dropped after {tries} redraws"
                 if bad.any() else f", all recovered in {tries} redraw(s)"))
        if n_bad0 / max(n, 1) > 0.01:
            print("  WARNING: >1% out of support -- the flow's tails are poorly "
                  "calibrated; more blocks or capacity, or trim n_epochs less "
                  "aggressively")
    out = {"dra": pos[:, 0], "ddec": pos[:, 1]}
    for _k, _c in enumerate(feats):
        out[_c] = pm[:, _k]
    out["_features"] = feats
    return out


def aa_test(r, ra0, dec0, h, *, hold_out=0, eq=None, verbose=True, **fit_kw):
    """Hold out one reference tile, fit on the rest, and compare it with samples.

    The honest test of an interpolated background: if the model is right, the real
    held-out tile and a synthetic sample drawn at its position are indistinguishable.
    If the model over-smooths, the real tile looks clumpy against its own model and
    THAT is the calibration bias, measured in the units the method actually uses.

    Returns the two samples; feed them to EagleEye to get the bias as a false-positive
    rate, or compare their marginals for a cheaper check.
    """
    if eq is None:
        eq = equalised_reference_stars(r, ra0, dec0, h, verbose=verbose)
    cd = np.cos(np.deg2rad(float(dec0)))
    keep_rows = np.concatenate([x for j, x in enumerate(eq["ref_rows"])
                                if j != int(hold_out)])
    out_rows = np.asarray(eq["ref_rows"][int(hold_out)], int)

    dra = ((np.asarray(r["ra"], float)[keep_rows] - ra0 + 180) % 360 - 180) * cd
    ddec = np.asarray(r["dec"], float)[keep_rows] - dec0
    pm = np.column_stack([np.asarray(r["pmra"], float)[keep_rows],
                          np.asarray(r["pmdec"], float)[keep_rows]])
    if verbose:
        print(f"A/A test: holding out reference tile {hold_out} "
              f"({out_rows.size} stars), training on {keep_rows.size}")
    rate = SpatialRate(deg=fit_kw.get("rate_deg", 2),
                       n_bins=fit_kw.get("rate_bins", 12)).fit(dra, ddec, h,
                                                               verbose=False)
    flow = CondMAF(n_context=2, n_blocks=fit_kw.get("n_blocks", 5),
                   hidden=fit_kw.get("hidden", 64),
                   seed=fit_kw.get("seed", 0))
    flow.fit(pm, np.column_stack([dra, ddec]),
             n_epochs=fit_kw.get("n_epochs", 300), verbose=False)

    # the real held-out tile, in the same coordinates
    o_dra = ((np.asarray(r["ra"], float)[out_rows] - ra0 + 180) % 360 - 180) * cd
    o_ddec = np.asarray(r["dec"], float)[out_rows] - dec0
    real = {"dra": o_dra, "ddec": o_ddec,
            "pmra": np.asarray(r["pmra"], float)[out_rows],
            "pmdec": np.asarray(r["pmdec"], float)[out_rows]}
    # a synthetic sample at the SAME positions, so only the pm model is being tested
    syn_pm = flow.sample(np.column_stack([o_dra, o_ddec]), seed=1)
    syn = {"dra": o_dra, "ddec": o_ddec, "pmra": syn_pm[:, 0], "pmdec": syn_pm[:, 1]}
    return {"real": real, "synthetic": syn, "rate": rate, "flow": flow,
            "hold_out": int(hold_out)}


# ----------------------------------------------------------------------
# EagleEye against ONE synthetic reference
# ----------------------------------------------------------------------
def run_single_reference(r, ra0, dec0, h, X, *, kM=None, p_ext=1e-3,
                         null_N=200_000, dpa_Z=2.65, dbscan_eps=1.0,
                         dbscan_min=5, n_jobs=8, features=None, verbose=True):
    """EagleEye with R = 1, the reference supplied rather than measured.

    WHY THIS IS SIMPLER THAN THE 3x3. With one reference there is no
    Gamma = sum_j Upsilon^(j), so the Fisher combination and its independence
    assumption disappear -- along with the R_eff correlation correction and the
    gap between k_fit and R that the stacked version has to carry. Upsilon IS the
    statistic, and its null is the Monte Carlo in `compute_the_null_multi_refs`,
    exact by construction. No bootstrap is needed for the threshold: Upsilon* is a
    quantile of that null directly.

    WHAT IT COSTS. Everything now rests on the background model. The 3x3 is
    robust because it assumes nothing -- whatever the sky does, the references do
    too. Here an error in B_0 is a bias in the answer, not just in the error bar,
    and a model smoother than reality makes real small-scale texture look like
    signal. Treat this as the efficient cross-check, not the primary claim.

    `X` is a dict of (dra, ddec, pmra, pmdec) as returned by `sample_reference`.
    """
    import analyze_known_dwarfs as akd
    import robustness as rb

    if features is None:
        features = tuple(X.get("_features", ("pmra", "pmdec")))
    features = tuple(features)

    cd = np.cos(np.deg2rad(float(dec0)))
    sel = (np.abs(((np.asarray(r["ra"], float) - ra0 + 180) % 360 - 180)) <= h) & \
          (np.abs(np.asarray(r["dec"], float) - dec0) <= h)
    idx = np.where(sel)[0]
    Y_raw = np.column_stack(
        [((np.asarray(r["ra"], float)[idx] - ra0 + 180) % 360 - 180) * cd,
         np.asarray(r["dec"], float)[idx] - dec0]
        + [np.asarray(r[c], float)[idx] for c in features])
    # a star with no colour cannot be placed in a CMD feature space; drop it from Y
    _ok = np.isfinite(Y_raw).all(axis=1)
    if not _ok.all():
        if verbose:
            print(f"  dropping {int((~_ok).sum())} of {len(idx)} test stars with a "
                  f"non-finite feature")
        idx, Y_raw = idx[_ok], Y_raw[_ok]
    X_raw = np.column_stack([X["dra"], X["ddec"]]
                            + [np.asarray(X[c], float) for c in features])

    # ONE scaling for both, fitted on the pool, exactly as _build_window does
    med, mad = akd.robust_fit_mad(np.vstack([Y_raw, X_raw]))
    Y = akd.robust_apply(Y_raw, med, mad)
    Xs = akd.robust_apply(X_raw, med, mad)

    nY, nX = len(Y), len(Xs)
    bound = int(0.05 * min(nY, nX))
    kM_eff = int(kM) if kM is not None else max(25, bound)
    p = nY / (nY + nX)
    if verbose:
        print(f"single reference: n_Y={nY:,}  n_X={nX:,}  p_hat={p:.4f}  "
              f"K_M={kM_eff} (bound {bound})")
        print(f"  feature space is {Y.shape[1]}-D: "
              f"(dra, ddec, {', '.join(features)})")
        print(f"  Upsilon ceiling -(K_M-1)ln(p_hat) = {-(kM_eff-1)*np.log(p):.0f}")

    snm = akd.compute_the_null_multi_refs(p_list=[p], K_M=kM_eff, N=null_N,
                                          n_jobs=min(8, n_jobs))
    with rb._q():
        out = akd.compute_Gamma_i_multi_ref(X_refs=[Xs], Y=Y, stats_null_multi=snm,
                                            K_M=kM_eff, p_ext=p_ext, n_jobs=n_jobs,
                                            Z=dpa_Z)
    ups = np.asarray(out["Upsilon_by_ref"][0], float)
    null_vals = np.asarray(snm["by_ref"][0]["stats_null"][p], float)
    null_vals = null_vals[np.isfinite(null_vals)]
    ups_star = float(np.quantile(null_vals, 1 - p_ext))   # no bootstrap required
    mask = ups > ups_star

    cl = akd.srootB_for_Gamma_clusters_from_Brefs(
        EE_books=out["EE_books"], SrootB_by_ref=out["SrootB_by_ref"],
        B_by_ref=out["B_by_ref"], Y=Y, A_Gamma_mask=mask, overlap_min=1,
        use_cluster_key="Repechaged", weight_mode="overlap",
        dbscan_eps=dbscan_eps, dbscan_min_samples=dbscan_min,
        cluster_cols=tuple(range(Y.shape[1])))
    if verbose:
        print(f"  Upsilon* = {ups_star:.3f} (p_ext={p_ext:g}); "
              f"flagged {int(mask.sum())} of {nY} ({100*mask.mean():.2f}%); "
              f"{len(cl['gamma_clusters'])} cluster(s)")
    return {"Y": Y, "X": Xs, "test_rows": idx, "Upsilon": ups,
            "features": features,
            "Upsilon_star": ups_star, "A_mask": mask, "p_hat": p, "kM": kM_eff,
            "gamma_clusters": cl["gamma_clusters"], "cluster_stats": cl["cluster_stats"],
            "EE_books": out["EE_books"], "null_vals": null_vals}
