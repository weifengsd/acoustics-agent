"""Physical reflection roots of the accepted modified-midpoint trajectory."""
import numpy as np
from numba import njit


@njit(fastmath=False)
def _roots(a, b, c):
    if a == 0.:
        return (-c / b, -1.) if b != 0. else (-1., -1.)
    discriminant = b * b - 4. * a * c
    if discriminant < 0.: return -1., -1.
    q = -.5 * (b + np.copysign(np.sqrt(discriminant), b))
    if q == 0.: return -b / (2. * a), -1.
    return q / a, c / q


@njit(fastmath=False)
def _swept_interval(position, b, a, step):
    end = position + step * b + step * step * a
    low, high = min(position, end), max(position, end)
    if a != 0.:
        turning = -b / (2. * a)
        if 0. < turning < step:
            point = position + turning * b + turning * turning * a
            low, high = min(low, point), max(high, point)
    return low, high


@njit(fastmath=False)
def _surface_root(position, velocity, acceleration, step, direction, flat, gx, gy, gz):
    """Search only swept cells; each triangular height is an affine plane."""
    best = step
    found = False
    gridded = len(gx) > 1 and len(gy) > 1
    if gridded:
        xmin, xmax = _swept_interval(position[0], velocity[0], acceleration[0], step)
        ymin, ymax = _swept_interval(position[1], velocity[1], acceleration[1], step)
        ix0 = max(0, min(np.searchsorted(gx, xmin) - 1, len(gx) - 2))
        ix1 = max(0, min(np.searchsorted(gx, xmax), len(gx) - 2))
        iy0 = max(0, min(np.searchsorted(gy, ymin) - 1, len(gy) - 2))
        iy1 = max(0, min(np.searchsorted(gy, ymax), len(gy) - 2))
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 2048:
            raise FloatingPointError("Physical reflection sweep exceeds 2048 boundary cells")
    else:
        ix0 = ix1 = iy0 = iy1 = 0
    for iy in range(iy0, iy1 + 1):
        for ix in range(ix0, ix1 + 1):
            triangles = 2 if gridded else 1
            for triangle in range(triangles):
                x1 = y1 = sx = sy = 0.
                z1 = flat
                dx = dy = 1.
                if gridded:
                    x1, y1 = gx[ix], gy[iy]
                    dx, dy = gx[ix + 1] - x1, gy[iy + 1] - y1
                    z1 = gz[iy, ix]
                    if triangle == 0:
                        sx = (gz[iy, ix + 1] - z1) / dx
                        sy = (gz[iy + 1, ix + 1] - gz[iy, ix + 1]) / dy
                    else:
                        sx = (gz[iy + 1, ix + 1] - gz[iy + 1, ix]) / dx
                        sy = (gz[iy + 1, ix] - z1) / dy
                c = position[2] - (z1 + sx * (position[0] - x1) + sy * (position[1] - y1))
                b = velocity[2] - sx * velocity[0] - sy * velocity[1]
                a = acceleration[2] - sx * acceleration[0] - sy * acceleration[1]
                r0, r1 = _roots(a, b, c)
                if c == 0. and direction * b > 0.: r0 = 0.
                tangent = c == 0. and b == 0. and direction * a > 0.
                if tangent: r0 = 0.
                for root in (r0, r1):
                    if root < 0. or root > best: continue
                    if direction * (b + 2. * a * root) <= 0. and not (root == 0. and tangent): continue
                    if gridded:
                        px = position[0] + root * velocity[0] + root * root * acceleration[0]
                        py = position[1] + root * velocity[1] + root * root * acceleration[1]
                        xtol = 8. * np.spacing(max(abs(x1), abs(gx[ix + 1]), abs(px), 1.))
                        ytol = 8. * np.spacing(max(abs(y1), abs(gy[iy + 1]), abs(py), 1.))
                        if px < x1 - xtol or px > gx[ix + 1] + xtol or py < y1 - ytol or py > gy[iy + 1] + ytol: continue
                        fx, fy = (px - x1) / dx, (py - y1) / dy
                        tol = 32. * np.finfo(np.float64).eps * max(abs(fx), abs(fy), 1.)
                        if (triangle == 0 and fx < fy - tol) or (triangle == 1 and fx > fy + tol): continue
                    if tangent and root == 0.:
                        raise FloatingPointError("Unresolved tangential contact with physical boundary")
                    best, found = root, True
    return best, found


@njit(fastmath=False)
def reflection_accepted_step(position, rhs0, rhs1, predictor_h, accepted_h,
                             surface, ati_x, ati_y, ati_z, bottom, bty_x, bty_y, bty_z):
    velocity = np.array([rhs0[0], rhs0[1], rhs0[2]])
    acceleration = np.array([(rhs1[i] - rhs0[i]) / predictor_h for i in range(3)])
    top_h, top = _surface_root(position, velocity, acceleration, accepted_h, -1., surface, ati_x, ati_y, ati_z)
    bottom_h, bot = _surface_root(position, velocity, acceleration, accepted_h, 1., bottom, bty_x, bty_y, bty_z)
    if top and (not bot or top_h <= bottom_h): return top_h, 1
    if bot: return bottom_h, -1
    return accepted_h, 0


@njit(fastmath=False)
def reflection_predictor_step(position, rhs, step, surface, ati_x, ati_y, ati_z, bottom, bty_x, bty_y, bty_z):
    # The Euler midpoint must remain inside water even when an internal grid
    # event has just occurred less than h_min away from the next reflection.
    crossing, hit = reflection_accepted_step(position, rhs, rhs, step, .5 * step,
        surface, ati_x, ati_y, ati_z, bottom, bty_x, bty_y, bty_z)
    if hit and crossing == 0.: return step, hit
    return min(step, 2. * crossing) if hit else step, 0
