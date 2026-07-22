"""Stanley + PID trajectory-tracking controller for unicycle / differential-drive robots.

Lateral:       delta = heading_err + arctan(k_e * cross_track / (|v| + k_soft))
               w = v * path_curvature + k_steer * delta   (feedforward + feedback)
Longitudinal:  v = PID toward a target speed derived from waypoint spacing,
               path curvature and remaining distance.

Trajectory: [T, 4] = (x, y, cos_heading, sin_heading) in world frame,
or [T, 5] with a trailing time column. Output: (v, w).
"""

import numpy as np


def _norm_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


class StanleyController:

    def __init__(self, v_pref=1.0, max_speed=1.0,
                 max_angular_velocity=1.5, time_step=0.25,
                 rotate_to_heading_min_angle=0.785,
                 rotate_angular_vel=1.2,
                 reverse_speed_ratio=0.5,
                 goal_tolerance=0.1,
                 k_e=2.5,
                 k_soft=1.0,
                 k_steer=1.0,
                 k_p=1.0,
                 k_i=0.2,
                 k_d=0.0,
                 curvature_speed_gain=1.5,
                 min_speed=0.25,
                 approach_dist=0.6,
                 min_approach_speed=0.05,
                 max_angular_accel=3.2,
                 max_linear_accel=2.5,
                 max_linear_decel=2.5):

        self.v_pref = v_pref
        self.max_speed = max_speed
        self.max_angular_velocity = max_angular_velocity
        self.time_step = time_step

        self.rotate_to_heading_min_angle = rotate_to_heading_min_angle
        self.rotate_angular_vel = rotate_angular_vel
        self.reverse_speed_ratio = reverse_speed_ratio
        self.goal_tolerance = goal_tolerance

        self.k_e = k_e
        self.k_soft = k_soft
        self.k_steer = k_steer

        self.k_p = k_p
        self.k_i = k_i
        self.k_d = k_d

        self.curvature_speed_gain = curvature_speed_gain
        self.min_speed = min_speed
        self.approach_dist = approach_dist
        self.min_approach_speed = min_approach_speed

        self.max_angular_accel = max_angular_accel
        self.max_linear_accel = max_linear_accel
        self.max_linear_decel = max_linear_decel

        self._last_v = 0.0
        self._last_w = 0.0
        self._v_integral = 0.0
        self._prev_v_error = 0.0

        self.trajectory = None
        self.last_mode = 'stop'
        self.replan_count = 0
        self._elapsed = 0.0
        self._furthest_reached = 0

    def reset(self):
        self.trajectory = None
        self.last_mode = 'stop'
        self.replan_count = 0
        self._elapsed = 0.0
        self._furthest_reached = 0
        self._last_v = 0.0
        self._last_w = 0.0
        self._v_integral = 0.0
        self._prev_v_error = 0.0

    def set_trajectory(self, traj):
        """Set a new trajectory, [T, 4] or [T, 5]. A time column is appended if missing."""
        if traj is not None and len(traj) > 0:
            traj = np.array(traj, dtype=np.float64)
            if traj.shape[1] < 5:
                t_col = np.arange(len(traj), dtype=np.float64) * self.time_step
                self.trajectory = np.column_stack([traj, t_col])
            else:
                self.trajectory = traj.copy()
            self._elapsed = 0.0
            self._furthest_reached = 0
            self.replan_count += 1
            self._v_integral = 0.0
            self._prev_v_error = 0.0

    def compute(self, px, py, theta):
        """One control step at (px, py, theta). Returns (v, w)."""
        if self.trajectory is None or len(self.trajectory) == 0:
            self.last_mode = 'stop'
            return 0.0, 0.0

        traj = self.trajectory
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        dists_sq = (traj[:, 0] - px)**2 + (traj[:, 1] - py)**2
        closest_idx = self._find_closest(dists_sq)
        self._furthest_reached = max(self._furthest_reached, closest_idx)

        path_heading = np.arctan2(traj[closest_idx, 3], traj[closest_idx, 2])
        heading_err = _norm_angle(path_heading - theta)

        # cross_track > 0: robot is to the right of the path
        ex = px - traj[closest_idx, 0]
        ey = py - traj[closest_idx, 1]
        cross_track = np.sin(path_heading) * ex - np.cos(path_heading) * ey

        # look-ahead point in robot frame, used for reverse detection
        look_idx = min(closest_idx + 2, len(traj) - 1)
        ldx = traj[look_idx, 0] - px
        ldy = traj[look_idx, 1] - py
        look_rx = ldx * cos_t + ldy * sin_t
        look_ry = -ldx * sin_t + ldy * cos_t

        v, w, mode = self._decide_action(
            closest_idx, heading_err, cross_track,
            look_rx, look_ry, traj)

        self.last_mode = mode
        self._debug = {
            'heading_err': float(heading_err),
            'cross_track': float(cross_track),
            'traj_heading': float(path_heading),
            'robot_theta': float(theta),
            'closest_idx': int(closest_idx),
            'furthest': int(self._furthest_reached),
        }
        v = np.clip(v, -self.max_speed, self.max_speed)
        w = np.clip(w, -self.max_angular_velocity, self.max_angular_velocity)

        self._last_v = v
        self._last_w = w
        self._elapsed += self.time_step
        return v, w

    def is_done(self, px, py, theta=None):
        if self.trajectory is None or len(self.trajectory) == 0:
            return True
        d = np.sqrt((px - self.trajectory[-1, 0])**2 +
                    (py - self.trajectory[-1, 1])**2)
        if d >= self.goal_tolerance:
            return False
        return self._furthest_reached >= len(self.trajectory) - 3

    def _stanley_steering(self, heading_err, cross_track):
        v_abs = max(abs(self._last_v), 0.01)
        delta = heading_err + np.arctan2(self.k_e * cross_track,
                                          v_abs + self.k_soft)
        return delta * self.k_steer

    def _pid_speed(self, v_target):
        v_current = abs(self._last_v)
        error = v_target - v_current

        self._v_integral = np.clip(
            self._v_integral + error * self.time_step, -1.0, 1.0)
        d_error = (error - self._prev_v_error) / self.time_step
        self._prev_v_error = error

        adj = self.k_p * error + self.k_i * self._v_integral + self.k_d * d_error
        return np.clip(v_current + adj, self.min_speed, self.max_speed)

    def _path_curvature(self, idx, traj):
        end = min(idx + 3, len(traj) - 1)
        if end <= idx:
            return 0.0
        h0 = np.arctan2(traj[idx, 3], traj[idx, 2])
        h1 = np.arctan2(traj[end, 3], traj[end, 2])
        dh = _norm_angle(h1 - h0)
        ds = 0.0
        for i in range(idx, end):
            ds += np.sqrt((traj[i+1, 0] - traj[i, 0])**2 +
                          (traj[i+1, 1] - traj[i, 1])**2)
        if ds < 1e-6:
            return 0.0
        return dh / ds

    def _target_speed(self, closest_idx, traj):
        look_end = min(closest_idx + 3, len(traj) - 1)
        if look_end > closest_idx:
            seg_dists = np.sqrt(np.sum(
                (traj[closest_idx+1:look_end+1, :2] - traj[closest_idx:look_end, :2])**2,
                axis=1))
            waypoint_speed = float(np.mean(seg_dists)) / self.time_step
        else:
            waypoint_speed = self.v_pref

        kappa = abs(self._path_curvature(closest_idx, traj))
        v_curv = self.v_pref / (1.0 + self.curvature_speed_gain * kappa)

        # waypoint spacing encodes the planner's intended speed; never exceed it
        v = min(waypoint_speed, v_curv)
        v = max(v, self.min_speed)

        if closest_idx < len(traj) - 1:
            segs = traj[closest_idx + 1:, :2] - traj[closest_idx:-1, :2]
            remaining = float(np.sum(np.sqrt(np.sum(segs**2, axis=1))))
            if remaining < self.approach_dist:
                scale = remaining / self.approach_dist
                v = max(self.min_approach_speed, v * scale)
        else:
            v = self.min_approach_speed
        return v

    def _decide_action(self, closest_idx, heading_err, cross_track,
                        look_rx, look_ry, traj):

        if abs(heading_err) > self.rotate_to_heading_min_angle:
            return self._rotate_cmd(heading_err)

        L = np.sqrt(look_rx**2 + look_ry**2)
        at_end = self._furthest_reached >= len(traj) - 3
        if at_end and L < self.goal_tolerance:
            return 0.0, 0.0, 'stop'
        if L < 0.01:
            self._furthest_reached = min(closest_idx + 1, len(traj) - 1)
            return 0.0, 0.0, 'stop'

        if self.last_mode == 'forward':
            is_reverse = look_rx < -0.1
        else:
            is_reverse = look_rx < 0

        v_target = self._target_speed(closest_idx, traj)

        if is_reverse:
            # reverse uses pure-pursuit style curvature (Stanley assumes forward motion)
            v = -self._pid_speed(v_target * self.reverse_speed_ratio)
            L_sq = look_rx**2 + look_ry**2
            curvature = np.clip(2.0 * look_ry / (L_sq + 1e-8), -2.0, 2.0)
            w = v * curvature
            return v, w, 'reverse'
        else:
            v = self._pid_speed(v_target)
            kappa = self._path_curvature(closest_idx, traj)
            w_ff = v * kappa
            w_fb = self._stanley_steering(heading_err, cross_track)
            w = w_ff + w_fb
            return v, w, 'forward'

    def _rotate_cmd(self, angle_err):
        # decel-to-stop profile with overshoot guard
        s = 1.0 if angle_err > 0 else -1.0
        w = s * self.rotate_angular_vel
        max_w_to_stop = np.sqrt(2.0 * self.max_angular_accel * abs(angle_err))
        max_w_step = abs(angle_err) / self.time_step
        w_limit = min(max_w_to_stop, max_w_step)
        if abs(w) > w_limit:
            w = s * w_limit
        return 0.0, w, 'rotate'

    def _apply_accel_limits(self, v, w):
        dt = self.time_step
        if v > self._last_v:
            v = min(v, self._last_v + self.max_linear_accel * dt)
        else:
            v = max(v, self._last_v - self.max_linear_decel * dt)
        w = np.clip(w,
                    self._last_w - self.max_angular_accel * dt,
                    self._last_w + self.max_angular_accel * dt)
        return v, w

    def _find_all_minima(self, dists_sq):
        n = len(dists_sq)
        if n == 1:
            return [0]
        minima = []
        if dists_sq[0] <= dists_sq[1]:
            minima.append(0)
        for i in range(1, n - 1):
            if dists_sq[i] <= dists_sq[i-1] and dists_sq[i] <= dists_sq[i+1]:
                minima.append(i)
        if dists_sq[-1] <= dists_sq[-2]:
            minima.append(n - 1)
        if not minima:
            minima = [int(np.argmin(dists_sq))]
        return minima

    def _find_closest(self, dists_sq):
        # earliest local minimum not behind progress, so self-crossing paths don't jump back
        minima = self._find_all_minima(dists_sq)
        candidates = [i for i in minima if i >= self._furthest_reached]
        if not candidates:
            candidates = minima
        return candidates[0]
