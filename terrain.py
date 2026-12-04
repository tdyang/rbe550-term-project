"""Sloped floors, and a dribble that accounts for them.

Terrain: the floor's height h(x, y) under the course. On a slope the floor
bounce no longer just sends the ball back up -- the floor's normal leans
downhill, so every bounce kicks the ball downhill along with it (about
0.45 m/s on a 5-degree slope, 0.9 m/s on 10, as much as the robot's whole
cruise speed), and floor friction then turns part of that into spin. The
bounce also returns less of its speed upward, while the floor under the
next contact can be higher or lower than under this one -- and on flat
ground the ball only clears the paddle's contact plane by about 1.3cm, so
an uncorrected slope can leave the ball short of the paddle altogether.

Profiles (--terrain on simulation.py):
  flat               the original floor (plane.urdf); h = 0
  decline:DEG        one constant slope down the course (+x) at DEG degrees
  incline:DEG        one constant slope up the course at DEG degrees
  rolling:DEG[:WL]   hills along the course: h = A (1 - cos(2 pi x / WL)),
                     flat at the start line, peaking at DEG degrees of
                     slope, a full up-and-down every WL meters (default 2,
                     i.e. three hills over the 6m course)

The slope-aware push (solve_push): rather than the flat-floor mirror law
(push straight down at V_PUSH, plus the planner's horizontal speed), the
paddle aims *through* the floor bounce. predict_flight rolls one flight
forward -- ballistic fall, the bounce off the floor's local tangent plane
(restitution on the normal, rolling friction on the tangent, spin
included), ballistic rise to the next contact plane -- and solve_push runs
Newton's method on the push's three components so the ball arrives (1) at
the planner's next contact point and (2) at a set upward speed (a 7cm
peak above the contact plane), so the bounce keeps its height and rhythm
on any slope. The paddle face then tilts to deliver that push through the
same impact model as before (physics.paddle_impact), so energy is still
accounted for at every contact. Knowing where and when the ball will come
back up also lets the robot drive straight there between contacts
(simulation.py), rather than shadowing the ball's lurching path.

BounceAdapter tunes that upward speed online from how the real bounces
compare with the prediction.

What it buys (experiments.py slopes, 30 roaming courses per terrain, live
D* Lite + DWA planner; raw rows in results/slopes.json), courses finished:

  terrain      aware   mirror      terrain      aware   mirror
  flat         29/30   27/30       incline:6    27/30    0/30
  decline:3    28/30    0/30       decline:10   27/30    0/30
  incline:3    29/30    1/30       incline:10   29/30    0/30
  decline:6    28/30    0/30       rolling:6    27/30    0/30
                                   rolling:10   30/30    0/30

With the mirror law a slope carries the ball 6-24cm off its aim at every
bounce (downhill it runs away, uphill it falls short of the paddle); the
aware push lands within 3-9mm (mean) everywhere, and every run it didn't
finish involved an obstacle hit or a planner timeout, not a lost bounce.
At 10 degrees it needs the paddle's full 30-degree tilt on some pushes --
about the steepest slope this paddle can dribble on.
"""

import math
from dataclasses import dataclass

import numpy as np
import pybullet as p

from config import BALL_RADIUS, CONTACT_Z, COURSE_HALF_WIDTH, COURSE_LENGTH, FLOOR_E, G, V_PUSH

# The floor bounce as PyBullet actually performs it. Restitution: PyBullet
# multiplies the ball's and floor's restitution (0.85 x 0.85) and then adds
# back some speed while pushing the ball out of the floor, so the effective
# value isn't config.FLOOR_E; 0.785 is the value at which this model's
# flat-floor flight reaches the contact plane at the speed PyBullet's does
# (0.51-0.52 m/s), measured by dropping the ball at dribbling speeds.
# Single bounces scatter around it by +-0.03 depending on where in a 1/240s
# step contact happens; across random pushes, spins and slopes up to 12
# degrees, whole predicted flights land 4-13mm (mean) from where PyBullet's
# do.
# Tangentially the floor always grips: combined friction 0.5 (the floor's
# 1.0 times the ball's 0.5) far exceeds what stopping the contact point's
# slip takes, so the ball leaves every bounce rolling -- 5/7 of its
# tangential speed on a flat floor, measured exactly.
E_EFF = 0.785
MU_FLOOR = 0.5
SPIN_INERTIA_COEFF = 0.4   # solid sphere: I = 0.4 m r^2

# Floor extent beyond the course, so a ball or obstacle near an edge never
# runs off the floor, and the rolling profile's segment length.
FLOOR_X_RANGE = (-2.0, COURSE_LENGTH + 2.0)
FLOOR_Y_HALF = COURSE_HALF_WIDTH + 1.5
SEGMENT = 0.05
SLAB_THICKNESS = 0.2


class Terrain:
    """Floor height along the course: h(x) only (the profiles here are
    uniform across the course's width), with its slope h'(x).

    Every piece of floor the ball can bounce on is an infinite PyBullet
    plane, the one contact primitive whose bounce matches the model here
    (and the original flat floor's behavior): a constant slope is plane.urdf
    rotated about y; rolling hills are one tilted plane per SEGMENT-meter
    chord of the profile, of which only the one under the ball is switched
    on for collisions at any moment (follow). Two alternatives were tried
    and dropped: a heightfield and a triangle mesh gave the ball wrong
    bounce normals at their internal edges (velocity errors up to 1.2 m/s,
    even on a perfectly uniform slope, vs. under 0.2 for a plane), and
    tilted boxes bounced it with a lower, erratic restitution (0.62-0.72,
    vs. 0.73-0.78 off a plane), plus spurious corner contacts at the seams
    between them. height() and slope() describe those same chords, so what
    the dribble predicts is the floor the ball really hits."""

    def __init__(self, spec="flat"):
        self.spec = spec
        kind, *args = spec.split(":")
        self.kind = kind
        self.knots = None
        if kind == "flat":
            self.m = 0.0
        elif kind in ("decline", "incline"):
            deg = float(args[0]) if args else 3.0
            self.m = math.tan(math.radians(deg)) * (-1 if kind == "decline" else 1)
        elif kind == "rolling":
            deg = float(args[0]) if args else 6.0
            wl = float(args[1]) if len(args) > 1 else 2.0
            amp = math.tan(math.radians(deg)) * wl / (2 * math.pi)   # max of h' is A * 2pi/WL
            x0, x1 = FLOOR_X_RANGE
            xs = x0 + SEGMENT * np.arange(int(round((x1 - x0) / SEGMENT)) + 1)
            self.knots = (xs, amp * (1 - np.cos(2 * math.pi / wl * xs)))
        else:
            raise ValueError(f"unknown terrain {spec!r} (flat, decline:DEG, incline:DEG, rolling:DEG[:WL])")

    @property
    def flat(self):
        return self.kind == "flat"

    def height(self, x, y=0.0):
        if self.knots is None:
            return self.m * x
        return float(np.interp(x, *self.knots))

    def slope(self, x):
        if self.knots is None:
            return self.m
        xs, hs = self.knots
        i = self.segment_at(x)
        return float((hs[i + 1] - hs[i]) / (xs[i + 1] - xs[i]))

    def normal(self, x, y=0.0):
        n = np.array([-self.slope(x), 0.0, 1.0])
        return n / np.linalg.norm(n)

    def max_slope_deg(self):
        # Cached: obstacles ask for it every step (obstacles._sink), and
        # recomputing it each time was most of a hill run's cost.
        if getattr(self, "_max_slope_deg", None) is None:
            self._max_slope_deg = math.degrees(
                math.atan(max(abs(self.slope(x)) for x in np.linspace(0.0, COURSE_LENGTH, 601))))
        return self._max_slope_deg

    def spawn(self):
        """The floor as PyBullet bodies: plane.urdf when flat, so flat runs
        are exactly what they were; plane.urdf rotated about y for a
        constant slope; for rolling hills, one tilted plane per segment
        (inactive until follow() switches it on), drawn as a slab."""
        if self.knots is None:
            body = p.loadURDF("plane.urdf", [0, 0, 0], p.getQuaternionFromEuler([0, -math.atan(self.m), 0]))
            p.changeDynamics(body, -1, restitution=FLOOR_E)
            self.planes = [body]
            return self.planes
        # Building ~200 bodies with the GUI redrawing after each one is slow;
        # pause drawing until they're all in (a no-op without a GUI).
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
        xs, hs = self.knots
        self.planes = []
        plane_col = p.createCollisionShape(p.GEOM_PLANE)
        for i in range(len(xs) - 1):
            dx, dz = xs[i + 1] - xs[i], hs[i + 1] - hs[i]
            length = math.hypot(dx, dz)
            quat = p.getQuaternionFromEuler([0, -math.atan2(dz, dx), 0])
            # Each plane's visual is just its own segment, a slab under it --
            # without one PyBullet draws the infinite plane itself, 200 of
            # them overlapping.
            shade = 0.70 + 0.07 * (int(round(xs[i] / 0.25)) % 2)   # bands every 0.25m so the hills read on screen
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[length / 2, FLOOR_Y_HALF, SLAB_THICKNESS / 2],
                                      rgbaColor=[shade, shade + 0.03, shade + 0.06, 1],
                                      visualFramePosition=[length / 2, 0, -SLAB_THICKNESS / 2])
            plane = p.createMultiBody(0, plane_col, vis, [xs[i], 0.0, hs[i]], quat)
            # Same contact properties as plane.urdf: lateral friction 1.0, and
            # contacts only once the ball actually touches. PyBullet's default
            # for a created body also reports contacts slightly *before*
            # touching, and its solver then takes that gap out of the rebound
            # -- restitution 0.69 +- 0.09 instead of plane.urdf's 0.76 +- 0.03.
            p.changeDynamics(plane, -1, restitution=FLOOR_E, lateralFriction=1.0, contactProcessingThreshold=0.0)
            p.setCollisionFilterGroupMask(plane, -1, 0, 0)
            self.planes.append(plane)
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
        self.active = None
        return self.planes

    def segment_at(self, x):
        xs = self.knots[0]
        return min(max(int((x - xs[0]) // SEGMENT), 0), len(xs) - 2)

    def follow(self, body, pos):
        """Switches collisions with `body` (the ball) to the floor plane under
        its lowest point -- its contact point with the floor, which sits a
        little uphill of its center on a slope. Call every step."""
        if self.knots is None:
            return
        s = self.slope(pos[0])
        i = self.segment_at(pos[0] + BALL_RADIUS * s / math.sqrt(1 + s * s))
        if i != self.active:
            if self.active is not None:
                p.setCollisionFilterPair(body, self.planes[self.active], -1, -1, 0)
            p.setCollisionFilterPair(body, self.planes[i], -1, -1, 1)
            self.active = i

    def touching(self, body):
        """Whether `body` (the ball) is touching the floor. Only the plane
        follow() has switched on can touch it, so only that one is asked:
        asking all ~200 planes every step took 200 PyBullet calls per step,
        which in the GUI (where each call is a round trip to the window's
        process) slowed hill runs to slow motion."""
        if self.knots is None:
            return bool(p.getContactPoints(body, self.planes[0]))
        return self.active is not None and bool(p.getContactPoints(body, self.planes[self.active]))

    def tilt_quat(self, x, y, yaw):
        """Orientation for something sitting on the floor at (x, y), facing
        yaw: its up axis along the floor's normal."""
        yaw_q = p.getQuaternionFromEuler([0, 0, yaw])
        n = self.normal(x, y)
        axis = np.cross([0.0, 0.0, 1.0], n)
        s = float(np.linalg.norm(axis))
        if s < 1e-9:
            return yaw_q
        half = math.atan2(s, n[2]) / 2
        tilt = [*(axis / s * math.sin(half)), math.cos(half)]
        return p.multiplyTransforms([0, 0, 0], tilt, [0, 0, 0], yaw_q)[1]


FLAT = Terrain("flat")


# --- One flight, predicted --------------------------------------------------

@dataclass
class Flight:
    xy: np.ndarray          # where the ball reaches the next contact plane
    t: float                # how long after the push
    v: np.ndarray           # its velocity there
    bounce_xy: np.ndarray   # where it hits the floor
    kick: np.ndarray        # horizontal velocity the floor bounce added (m/s)


def _crossing(f, t_hi, steps=40):
    """First root of f on (0, t_hi], assuming f > 0 just after 0: a coarse
    scan, then bisection."""
    prev_t, prev_f = 0.0, f(1e-6)
    for k in range(1, steps + 1):
        t = t_hi * k / steps
        ft = f(t)
        if (ft <= 0) != (prev_f <= 0):
            lo, hi = prev_t, t
            for _ in range(40):
                mid = (lo + hi) / 2
                if (f(mid) <= 0) == (prev_f <= 0):
                    lo = mid
                else:
                    hi = mid
            return (lo + hi) / 2
        prev_t, prev_f = t, ft
    return None


def floor_bounce(v, w, n, e=E_EFF, mu=MU_FLOOR):
    """Ball velocity v and spin w after hitting a floor with unit normal n:
    restitution e on the normal, and a friction impulse that stops the
    contact point slipping (capped at mu times the normal impulse, though
    on this floor it never comes close)."""
    vn = float(v @ n)
    if vn >= 0:
        return v, w
    jn = -(1 + e) * vn                       # per unit mass
    r_c = -BALL_RADIUS * n                   # center -> contact point
    vc = v + np.cross(w, r_c)                # contact point velocity
    vct = vc - float(vc @ n) * n
    k = 1.0 / (1.0 + 1.0 / SPIN_INERTIA_COEFF)   # 2/7: share of slip one impulse removes
    jt = -k * vct
    jt_mag = float(np.linalg.norm(jt))
    if jt_mag > mu * jn:
        jt *= mu * jn / jt_mag
    v_out = v + jn * n + jt
    w_out = w + np.cross(r_c, jt) / (SPIN_INERTIA_COEFF * BALL_RADIUS ** 2)
    return v_out, w_out


def predict_flight(p0, v0, w0, terrain, contact_z=CONTACT_Z):
    """One push-to-contact flight from p0 (3D) with velocity v0 and spin w0:
    fall to the floor, bounce off its local tangent plane, rise to the next
    contact plane (contact_z above the floor under the ball). None if it
    never gets back up that high."""
    p0, v0, w0 = (np.asarray(a, dtype=float) for a in (p0, v0, w0))
    gvec = np.array([0.0, 0.0, -G])

    def pos(p_, v_, t):
        return p_ + v_ * t + 0.5 * gvec * t * t

    def gap_floor(t):
        q = pos(p0, v0, t)
        s = terrain.slope(q[0])
        return q[2] - terrain.height(q[0], q[1]) - BALL_RADIUS * math.sqrt(1 + s * s)

    t1 = _crossing(gap_floor, 2.0, steps=80)
    if t1 is None:
        return None
    pb = pos(p0, v0, t1)
    vb = v0 + gvec * t1
    n = terrain.normal(pb[0], pb[1])
    v1, _w1 = floor_bounce(vb, w0, n)
    if v1[2] <= 0:
        return None
    t_apex = v1[2] / G

    def gap_contact(t):
        q = pos(pb, v1, t)
        return terrain.height(q[0], q[1]) + contact_z - q[2]   # > 0 while below the contact plane

    if gap_contact(t_apex) > 0:
        return None
    t2 = _crossing(gap_contact, t_apex, steps=20)
    if t2 is None:
        return None
    pc = pos(pb, v1, t2)
    return Flight(xy=pc[:2], t=t1 + t2, v=v1 + gvec * t2, bounce_xy=pb[:2],
                  kick=(v1 - vb)[:2])   # horizontal velocity change at the bounce


# How fast the slope-aware push has the ball arrive at the contact plane
# (upward). Under the flat-floor mirror law it arrives at about 0.52 m/s,
# peaking only ~1.4cm above the plane -- enough on flat ground, where
# every bounce is the same, but on a slope single bounces scatter around
# the prediction by up to ~0.25 m/s (restitution varies with where in a
# 1/240s step contact lands), and one that stops short of the paddle loses
# the dribble. A 3cm peak lost 2 of 30 runs on a 3-degree decline that way
# (by as little as 1mm); 5cm still lost 4 of 30 on 10-degree hills (by up
# to 2cm, once BounceAdapter took out the model's average bias). 7cm
# covers the worst bounces seen, for a little more push down (2.2-2.9 m/s
# vs. the mirror law's fixed 2.2).
APEX_MARGIN = 0.07   # m above the contact plane
VZ_ARRIVE_REF = math.sqrt(2 * G * APEX_MARGIN)
VZ_ARRIVE_MIN = math.sqrt(2 * G * 0.03)   # the adaptive aim below never goes under a 3cm peak


class BounceAdapter:
    """Learns, contact by contact, how far the real bounce falls short of
    (or beats) the model, and raises (or lowers) the arrival speed the push
    aims for to match -- the robot finding out how lively this floor is.
    Over whole dribbles PyBullet's bounces come back ~0.07-0.1 m/s slower
    than the model on slopes (harder pushes hit the floor faster, and its
    effective restitution there runs a little lower), which costs about half
    of APEX_MARGIN; a fixed margin can't know that, this can. Works on
    squared speeds (the peak height is v^2 / 2g), through an exponential
    moving average so one odd bounce doesn't swing it."""

    def __init__(self, gain=0.2):
        self.gain = gain
        self.bias = 0.0      # mean (predicted^2 - actual^2) arrival speed, m^2/s^2
        self.predicted = None

    def target(self):
        return math.sqrt(max(VZ_ARRIVE_REF ** 2 + self.bias, VZ_ARRIVE_MIN ** 2))

    def observe(self, vz_actual):
        """At a contact: the ball's real upward speed vs. what the previous
        push predicted."""
        if self.predicted is not None and vz_actual > 0:
            self.bias += self.gain * (self.predicted ** 2 - vz_actual ** 2 - self.bias)
        self.predicted = None

    def planned(self, solution):
        self.predicted = float(solution.flight.v[2]) if solution.flight is not None else None
_flat_ref = predict_flight([0, 0, CONTACT_Z], [0, 0, -V_PUSH], [0, 0, 0], FLAT)
VZ_ARRIVE_MIRROR = float(_flat_ref.v[2])   # what the mirror law gets, for comparison
FLIGHT_TIME_REF = _flat_ref.t

V_DOWN_RANGE = (0.8, 4.0)   # m/s, bounds on the downward push the solver may choose


@dataclass
class PushSolution:
    v_xy: np.ndarray        # horizontal push velocity
    v_down: float           # downward push speed (replaces the mirror law's fixed V_PUSH)
    flight: Flight          # the predicted flight with that push (None if unsolved)
    miss: float             # predicted landing error at the target (m)
    iterations: int


def solve_push(ball_pos, ball_w, target_xy, terrain, v_xy_guess, contact_z=CONTACT_Z,
               vz_ref=VZ_ARRIVE_REF, tol=1e-3, max_iter=8):
    """The push (horizontal velocity and downward speed) that lands the
    ball's next contact at target_xy arriving at vz_ref upward, by Newton's
    method on predict_flight with a finite-difference Jacobian. Starts from
    the flat-ground push (v_xy_guess, V_PUSH)."""
    p0 = np.asarray(ball_pos, dtype=float)
    target = np.asarray(target_xy, dtype=float)
    # Start from the push that would arrive at vz_ref on flat ground (not
    # the mirror law's V_PUSH, which on a slope can leave the ball only just
    # reaching the paddle -- right where small changes to the push make it
    # stop reaching altogether and the Newton step has nothing to work
    # with; one solve in a run on 10-degree hills gave up that way and
    # lost the dribble).
    drop = CONTACT_Z - BALL_RADIUS
    v_impact = math.sqrt(vz_ref ** 2 + 2 * G * drop) / E_EFF
    q = np.array([v_xy_guess[0], v_xy_guess[1], math.sqrt(max(v_impact ** 2 - 2 * G * drop, V_PUSH ** 2))])

    def residual(q_):
        fl = predict_flight(p0, [q_[0], q_[1], -q_[2]], ball_w, terrain, contact_z)
        if fl is None:
            return None, None
        return np.array([*(fl.xy - target), fl.v[2] - vz_ref]), fl

    r, fl = residual(q)
    bump = 0
    while r is None and bump < 10:    # too weak to come back up: push harder until it does
        q[2] = min(q[2] + 0.2, V_DOWN_RANGE[1])
        r, fl = residual(q)
        bump += 1
    if r is None:
        return PushSolution(q[:2], q[2], None, float("inf"), 0)
    it = 0
    for it in range(1, max_iter + 1):
        if np.linalg.norm(r[:2]) < tol and abs(r[2]) < 0.01:
            break
        jac = np.zeros((3, 3))
        ok = True
        for k in range(3):
            for h in (1e-3, -1e-3):     # the other side if this one stops reaching the paddle
                dq = q.copy()
                dq[k] += h
                rk, _ = residual(dq)
                if rk is not None:
                    jac[:, k] = (rk - r) / h
                    break
            else:
                ok = False
                break
        if not ok:
            break
        try:
            step = np.linalg.solve(jac, -r)
        except np.linalg.LinAlgError:
            break
        # Damped: never more than 1 m/s per iteration on any component.
        step *= min(1.0, 1.0 / max(np.max(np.abs(step)), 1e-9))
        for scale in (1.0, 0.5, 0.25, 0.1):
            q_new = q + scale * step
            q_new[2] = min(max(q_new[2], V_DOWN_RANGE[0]), V_DOWN_RANGE[1])
            r_new, fl_new = residual(q_new)
            if r_new is not None and np.linalg.norm(r_new) < np.linalg.norm(r):
                q, r, fl = q_new, r_new, fl_new
                break
        else:
            break
    return PushSolution(q[:2].copy(), float(q[2]), fl, float(np.linalg.norm(r[:2])), it)