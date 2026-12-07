#!/usr/bin/env python3
import jax
import jax.numpy as jnp
import functools

class DynObstaclesCritic:
    """
    Collision-probability risk cost of DRA-MPPI (arXiv 2506.21205, eqs. 8-14) at one rollout step.

    Each person is a 2-D Gaussian (mean, covariance) at this step; the robot collides with a
    person whose centre lies within effective_radius (robot + person plan radius) of it.
    """
    def __init__(self, cfg, risk_cfg, euclid_dim):
        self.enabled = cfg["enabled"]
        self.robot_r = cfg["robot_radius"]          # injected from robot.plan_radius
        self.obs_r = cfg["obstacles_radius"]        # injected from pedestrian.plan_radius
        self.effective_radius = self.robot_r+self.obs_r
        self.euclid_dim = euclid_dim

        self.num_monte_carlo_samples = int(risk_cfg["num_monte_carlo_samples"])   # uniform estimator
        # Per-person collision probability estimator:
        #   gaussian - sample each person's Gaussian (default; accurate for sharp covariances)
        #   uniform  - the paper's uniform points in the box around all rollouts (eqs. 10, 12)
        self.cp_estimator = str(risk_cfg.get("cp_estimator", "gaussian"))
        if self.cp_estimator not in ("gaussian", "uniform"):
            raise ValueError(f"risk.cp_estimator must be gaussian or uniform, got {self.cp_estimator!r}")
        self.num_gaussian_samples = int(risk_cfg.get("num_gaussian_samples", 1000))
        self.cov_floor = float(risk_cfg.get("cov_floor", 1e-8))   # [m^2] added to the diagonal before Cholesky
        self.obs_w_soft = float(risk_cfg["obs_weights"]["soft"])
        self.obs_w_hard = float(risk_cfg["obs_weights"]["hard"])
        self.obs_sigma_threshold = float(risk_cfg["sigma_threshold"])
        # Multiplies every predicted standard deviation (covariance x cov_scale^2) before the
        # probability is computed: a simple correction for overconfident predictions.
        self.cov_scale = float(risk_cfg.get("cov_scale", 1.0))
        # How the per-person probabilities are combined into the risk measure used by the cost:
        #   union - P = 1 - prod_o (1 - P_o), the probability of hitting anyone (paper eq. 9)
        #   sum   - P = sum_o P_o, the expected number of people hit; an upper bound on the union
        #           (Boole), equal to it for small P_o, but it keeps ranking rollouts in dense crowds
        # Diagnostics (collision_probability, plan_cp) always use the union.
        self.combine = str(risk_cfg.get("combine", "union"))
        if self.combine not in ("union", "sum"):
            raise ValueError(f"risk.combine must be union or sum, got {self.combine!r}")
        if self.cov_scale <= 0.0:
            raise ValueError(f"risk.cov_scale must be > 0, got {self.cov_scale}")
    
    @functools.partial(jax.jit, static_argnums=0)
    def obstacle_pdfs(self,mc_points,means,covs):
        """
        Gaussian density of every person at every Monte Carlo point.

        :param mc_points: [Nmc, 2]
        :param means: [No, 2]
        :param covs: [No, 2, 2]
        :returns: p[o, j] = p_t^o(x_j, y_j)
        :shape: (No, Nmc)
        """
        diff = mc_points[:,None,:] - means[None,:,:] # (Nmc,No,2)
        inv_cov = jnp.linalg.inv(covs) #(No,2,2)
        # (No, Nmc)
        quad = jnp.einsum('moi,oij,moj->om',diff,inv_cov,diff)
        # Normalization constant (No,)
        det_cov = jnp.linalg.det(covs)
        norm = 1.0/(2.0*jnp.pi*jnp.sqrt(det_cov))
        # pdf (No, Nmc)
        pdfs = norm[:,None]*jnp.exp(-0.5*quad)
        return pdfs

    @functools.partial(jax.jit, static_argnums=0)
    def person_probability_uniform(self, rbt_xy, obs_state, obs_cov, key):
        """P_o(q_k) [K, N] with the paper's uniform points (eqs. 10, 12), integrated per person.

        Nmc uniform points in the box around all rollouts; P_o = disk area x mean density of
        the points inside the disk. Unreliable when a person's std is comparable to the point
        spacing (~sqrt(box / Nmc)).
        """
        r = self.effective_radius
        lo = jnp.min(rbt_xy, axis=0) - r
        hi = jnp.max(rbt_xy, axis=0) + r
        mc = jax.random.uniform(key, (self.num_monte_carlo_samples, self.euclid_dim),
                                minval=lo, maxval=hi)                         # (Nmc, 2)
        pdf = self.obstacle_pdfs(mc, obs_state, obs_cov)                      # (N, Nmc) densities
        d2 = jnp.sum((mc[None, :, :] - rbt_xy[:, None, :]) ** 2, axis=-1)     # (K, Nmc)
        inside = d2 <= r * r
        n_in = jnp.maximum(jnp.sum(inside, axis=1), 1)                       # (K,)
        dens_sum = jnp.matmul(inside.astype(jnp.float32), pdf.T.astype(jnp.float32))   # (K, N)
        return jnp.pi * r * r * dens_sum.astype(rbt_xy.dtype) / n_in[:, None]

    @functools.partial(jax.jit, static_argnums=0)
    def person_probability_gaussian(self, rbt_xy, obs_state, obs_cov, key):
        """P_o(q_k) [K, N] by sampling each person's Gaussian.

        M points per person, x_om = mu_o + L_o z_m (L_o = Cholesky factor, independent z per
        person), drawn once per step and shared by all rollouts; P_o(q_k) = fraction of the
        person's points within effective_radius of q_k. Unbiased, standard error
        sqrt(P (1 - P) / M) whatever the covariance.
        """
        r = self.effective_radius
        n, m = obs_state.shape[0], self.num_gaussian_samples
        z = jax.random.normal(key, (n, m, self.euclid_dim), dtype=rbt_xy.dtype)
        chol = jnp.linalg.cholesky(obs_cov + self.cov_floor * jnp.eye(self.euclid_dim))   # (N, 2, 2)
        c = jnp.mean(rbt_xy, axis=0)                                          # centre: small numbers in float32
        x = obs_state[:, None, :] + jnp.einsum("nij,nmj->nmi", chol, z) - c   # (N, M, 2)
        q = (rbt_xy - c).astype(jnp.float32)                                  # (K, 2)
        x = x.reshape(n * m, self.euclid_dim).astype(jnp.float32)             # (N*M, 2)
        # |q - x|^2 = |q|^2 - 2 q.x + |x|^2, as one matrix product (K x N*M)
        d2 = jnp.sum(q * q, axis=1)[:, None] - 2.0 * q @ x.T + jnp.sum(x * x, axis=1)[None, :]
        inside = (d2 <= r * r).reshape(q.shape[0], n, m)                      # (K, N, M)
        return jnp.mean(inside, axis=-1).astype(rbt_xy.dtype)                 # (K, N)

    @functools.partial(jax.jit, static_argnums=0)
    def person_probabilities(self, state, obs_state, obs_cov, obs_mask, key):
        """Per-person collision probabilities P_o(q_k) [K, N] (paper eq. 8), 0 for masked slots.

        state: [K, 3]; obs_state: [N, 2]; obs_cov: [N, 2, 2] (scaled by risk.cov_scale^2);
        obs_mask: [N] bool. Estimator: risk.cp_estimator.
        """
        rbt_xy = state[:, :self.euclid_dim]                                   # (K, 2)
        obs_cov = obs_cov * self.cov_scale ** 2                               # risk.cov_scale
        if self.cp_estimator == "gaussian":
            p_o = self.person_probability_gaussian(rbt_xy, obs_state, obs_cov, key)
        else:
            p_o = self.person_probability_uniform(rbt_xy, obs_state, obs_cov, key)
        return jnp.where(obs_mask[None, :], jnp.clip(p_o, 0.0, 1.0), 0.0)    # masked: probability 0

    @functools.partial(jax.jit, static_argnums=0)
    def collision_probability(self, state, obs_state, obs_cov, obs_mask, key):
        """Joint collision probability of every rollout at one step (paper eqs. 8-9), always the
        union: [K] P_k = 1 - prod_o (1 - P_o(q_k)). Used for diagnostics (plan_cp) whatever
        risk.combine is; the cost uses risk_measure."""
        p_o = self.person_probabilities(state, obs_state, obs_cov, obs_mask, key)
        return 1.0 - jnp.prod(1.0 - p_o, axis=1)                             # (K,) eq. 9

    @functools.partial(jax.jit, static_argnums=0)
    def risk_measure(self, state, obs_state, obs_cov, obs_mask, key):
        """The quantity the cost uses [K]: the union (paper) or the sum of P_o (risk.combine)."""
        p_o = self.person_probabilities(state, obs_state, obs_cov, obs_mask, key)
        if self.combine == "sum":
            return jnp.sum(p_o, axis=1)
        return 1.0 - jnp.prod(1.0 - p_o, axis=1)

    @functools.partial(jax.jit, static_argnums=0)
    def __call__(self, state, obs_state, obs_cov, obs_mask, goal, key):
        """Risk cost per rollout at one step (paper eq. 14): w_soft P + w_hard 1[P > sigma]."""
        return self.cost_and_risky(state, obs_state, obs_cov, obs_mask, goal, key)[0]

    @functools.partial(jax.jit, static_argnums=0)
    def cost_and_risky(self, state, obs_state, obs_cov, obs_mask, goal, key):
        """(cost [K], risky [K] bool): risky = P > sigma_threshold, i.e. the hard term is on
        (P = risk_measure: union or sum, risk.combine)."""
        if not self.enabled:
            return jnp.zeros((state.shape[0],)), jnp.zeros((state.shape[0],), bool)
        p = self.risk_measure(state, obs_state, obs_cov, obs_mask, key)
        risky = p > self.obs_sigma_threshold
        return self.obs_w_soft * p + self.obs_w_hard * risky, risky
