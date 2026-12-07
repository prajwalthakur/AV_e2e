#!/usr/bin/env python3
import jax
import jax.numpy as jnp
import functools

class ObstaclesCritic:
    """
    Distance-based obstacle cost (vanilla MPPI) at one rollout step.

    Each robot-person distance falls in one of three regions:
      collision  d < r_eff                     -> collision_cost
      critical   r_eff <= d < r_eff + delta     -> critical_weight * exp(-power (d - r_eff))
      soft       d >= r_eff + delta             -> repulsion_weight * exp(-power (d - r_eff - delta))
    with r_eff = robot_radius + obstacles_radius and delta = collision_margin_distance.

    consider_obs_density = True : the region cost of every person is summed (a crowd costs more
                                  than one person at the same distance).
    consider_obs_density = False: only the closest person counts.

    People with obs_mask False (padding, or a person absent at this step) contribute nothing;
    with nobody left, the cost is 0.
    """
    def __init__(self, cfg,euclid_dim):
        self.enabled = cfg["enabled"]
        self.power = cfg["cost_power"]
        self.repulsion_weight = cfg["repulsion_weight"]
        self.critical_weight = cfg["critical_weight"]
        self.collision_cost = cfg["collision_cost"]
        self.collision_margin_distance = cfg["collision_margin_distance"]
        self.near_goal_distance = cfg["near_goal_distance"]
        self.robot_r = cfg["robot_radius"]
        self.obs_r = cfg["obstacles_radius"]
        self.buffer_r = cfg["buffer_radius"]
        self.consider_obs_density = cfg["consider_obs_density"]
        self.effective_radius = self.robot_r+self.obs_r
        self.euclid_dim = euclid_dim
    
    @functools.partial(jax.jit, static_argnums=0)
    def __call__(self, state, obs_state, obs_cov, obs_mask, goal):
        """
        state:     [K, 3] robot state of every rollout at this step
        obs_state: [N, 2] people's predicted mean at this step
        obs_cov:   [N, 2, 2] unused here; kept so both obstacle critics take the same arguments
        obs_mask:  [N] bool, True = a real person at this step
        goal:      [3, 1] goal pose
        returns    [K] cost per rollout
        """
        euclid_dim = self.euclid_dim
        if not self.enabled:
            return jnp.zeros((state.shape[0],))
        if not self.consider_obs_density:
            """consider only the closest obstacle"""
            dist_to_goal = jnp.linalg.norm(state[:, :euclid_dim] - goal[:euclid_dim, 0], axis=1) # (K,)
            relax_mask = dist_to_goal < self.near_goal_distance

            rbt_xy = state[:,0:euclid_dim] # (K, 2); K is the number of rollouts
            obs_xy = obs_state[:,0:euclid_dim] # (N, 2)
            diff = rbt_xy[:,None,:] - obs_xy[None,:,:] # (K, N, 2)
            rbt_dist_to_obs = jnp.linalg.norm(diff,axis=-1) # (K, N)

 
            # Masked people are infinitely far; with nobody left d_min = inf and every term below is 0
            d_min = jnp.min(jnp.where(obs_mask[None, :], rbt_dist_to_obs, jnp.inf), axis=-1) # (K,)
            
            r_eff = self.effective_radius
            delta = self.collision_margin_distance

            # Region mask
            collision_mask = d_min < r_eff
            critical_mask = (d_min>=r_eff) & (d_min < r_eff + delta)
            soft_mask =  (d_min >= (r_eff + delta))
            
            # Costs
            collision_cost = jnp.where(collision_mask,self.collision_cost,0.0)
            critical_cost = jnp.where(critical_mask,self.critical_weight*jnp.exp(-self.power*(d_min-r_eff)),0.0)
            soft_cost = jnp.where(soft_mask,self.repulsion_weight*jnp.exp(-self.power*(d_min-r_eff-delta)),0.0)  # same as the density branch

            temp_total_cost = collision_cost + critical_cost + soft_cost
            total_cost = jnp.where(jnp.isfinite(d_min), temp_total_cost, 0.0)
            total_cost = jnp.where(relax_mask, 0.3 * total_cost, total_cost)
            return total_cost
        if self.consider_obs_density:
            # Being surrounded by many obstacles is more dangerous
            # than being near just one.
            # -----------------------
            # Goal relaxation
            # -----------------------
            dist_to_goal = jnp.linalg.norm(
                state[:, :euclid_dim] - goal[:euclid_dim,0], axis=1
            )  # (K,)
            relax_mask = dist_to_goal < self.near_goal_distance

            # -----------------------
            # Distances to obstacles
            # -----------------------
            rbt_xy = state[:, :euclid_dim]          # (K, 2)
            obs_xy = obs_state[:, :euclid_dim]      # (N, 2)

            diff = rbt_xy[:, None, :] - obs_xy[None, :, :]   # (K, N, 2)
            dists = jnp.linalg.norm(diff, axis=-1)           # (K, N)

            r_eff = self.effective_radius
            delta = self.collision_margin_distance

            # -----------------------
            # Region masks (K, N)
            # -----------------------
            collision_mask = dists < r_eff
            critical_mask  = (dists >= r_eff) & (dists < r_eff + delta)
            soft_mask      = dists >= (r_eff + delta)

            # -----------------------
            # Per-obstacle costs
            # -----------------------
            collision_cost = collision_mask * self.collision_cost

            critical_cost = critical_mask * (
                self.critical_weight *
                jnp.exp(-self.power * (dists - r_eff))
            )

            soft_cost = soft_mask * (
                self.repulsion_weight *
                jnp.exp(-self.power * (dists - r_eff - delta))
            )

            # -----------------------
            # Sum over obstacles
            # -----------------------
            per_obs = collision_cost + critical_cost + soft_cost # (K, N)
            total_cost = jnp.sum(jnp.where(obs_mask[None,:],per_obs,0.0),axis=1)  # (K,)

            # -----------------------
            # Near-goal relaxation
            # -----------------------
            #total_cost = jnp.where(relax_mask, 0.3 * total_cost, total_cost)

            return total_cost


