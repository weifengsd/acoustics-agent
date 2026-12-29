import numpy as np
from numba import njit
from pyacoustics.environment import evaluate_hexahedral_ssp_3d, evaluate_linear_ssp, evaluate_spline_ssp, evaluate_n2linear_ssp


@njit(fastmath=True)
def initialize_ray_3d(x_0, y_0, z_0, alpha_elev_deg, alpha_azim_deg, c_0):
    elev = np.radians(alpha_elev_deg)
    azim = np.radians(alpha_azim_deg)
    return (x_0, y_0, z_0, np.cos(elev) * np.cos(azim) / c_0,
            np.cos(elev) * np.sin(azim) / c_0, np.sin(elev) / c_0, 0.0)


@njit(fastmath=True)
def evaluate_ssp_3d(x, y, z, ssp_type, z_arr, c_arr, c_coeffs,
                    ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c):
    """Return c, its gradient and czz using the existing AT interpolation rules."""
    if ssp_type == 0:
        c, cz, czz = evaluate_linear_ssp(z, z_arr, c_arr)
    elif ssp_type == 1:
        c, cz, czz = evaluate_spline_ssp(z, z_arr, c_coeffs)
    elif ssp_type == 2:
        c, cz, czz = evaluate_n2linear_ssp(z, z_arr, c_arr)
    else:
        # AT's H evaluator sets all Hessian entries to zero inside a cell.
        return evaluate_hexahedral_ssp_3d(x, y, z, ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c)
    return c, 0.0, 0.0, cz, czz


@njit(fastmath=True)
def ray_rhs_3d(state, medium):
    """Eikonal, real travel-time and ray-frame rotation derivatives."""
    x, y, z, xi, eta, zeta, tau, phi = state
    c, cx, cy, cz, _ = medium
    denom = xi * xi + eta * eta
    dphi = zeta * (eta * cx - xi * cy) / (c * denom) if denom > 1e-20 else 0.0
    return c * xi, c * eta, c * zeta, -cx / c**2, -cy / c**2, -cz / c**2, 1.0 / c, dphi


@njit(fastmath=True)
def euler_midpoint_3d(state, rhs, predictor_h):
    halfh = 0.5 * predictor_h
    return (state[0] + halfh * rhs[0], state[1] + halfh * rhs[1],
            state[2] + halfh * rhs[2], state[3] + halfh * rhs[3],
            state[4] + halfh * rhs[4], state[5] + halfh * rhs[5],
            state[6] + halfh * rhs[6], state[7] + halfh * rhs[7])


@njit(fastmath=True)
def finish_step_3d(state, rhs0, rhs1, predictor_h, accepted_h):
    """AT modified midpoint: preserve the predictor after second-stage reduction."""
    hw1 = accepted_h * accepted_h / predictor_h
    hw0 = accepted_h - hw1
    return (state[0] + hw0 * rhs0[0] + hw1 * rhs1[0],
            state[1] + hw0 * rhs0[1] + hw1 * rhs1[1],
            state[2] + hw0 * rhs0[2] + hw1 * rhs1[2],
            state[3] + hw0 * rhs0[3] + hw1 * rhs1[3],
            state[4] + hw0 * rhs0[4] + hw1 * rhs1[4],
            state[5] + hw0 * rhs0[5] + hw1 * rhs1[5],
            state[6] + hw0 * rhs0[6] + hw1 * rhs1[6],
            state[7] + hw0 * rhs0[7] + hw1 * rhs1[7])


@njit(fastmath=True)
def step3d_kinematic(h, x, y, z, xi, eta, zeta, tau, phi,
                     ssp_type, z_arr, c_arr, c_coeffs,
                     ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c, predictor_h=None):
    """Advance a full or second-stage-shortened AT modified-midpoint step.

    h is the accepted step. predictor_h is the first-stage reduced step, when
    different. Boundary/grid event detection belongs to the tracer.
    """
    initial_h = h if predictor_h is None else predictor_h
    state = (x, y, z, xi, eta, zeta, tau, phi)
    medium0 = evaluate_ssp_3d(x, y, z, ssp_type, z_arr, c_arr, c_coeffs,
                              ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c)
    rhs0 = ray_rhs_3d(state, medium0)
    mid = euler_midpoint_3d(state, rhs0, initial_h)
    medium1 = evaluate_ssp_3d(mid[0], mid[1], mid[2], ssp_type, z_arr, c_arr, c_coeffs,
                              ssp3d_x, ssp3d_y, ssp3d_z, ssp3d_c)
    return finish_step_3d(state, rhs0, ray_rhs_3d(mid, medium1), initial_h, h)


@njit(fastmath=True)
def normal_curvature_3d(state, medium):
    """Project the supported SSP Hessian into the transported ray frame."""
    c, _, _, _, czz = medium
    rl = c * np.sqrt(state[3]**2 + state[4]**2)
    e1z = -rl * np.cos(state[7])
    e2z = -rl * np.sin(state[7])
    return czz * e1z**2, czz * e1z * e2z, czz * e1z * e2z, czz * e2z**2


@njit(fastmath=True)
def step3d_dynamic(h, c, q11, q12, q21, q22, p11, p12, p21, p22,
                   c_nn11, c_nn12, c_nn21, c_nn22,
                   predictor_h=None, midpoint_medium=None):
    """Advance Q/P with the same AT stages and accepted step as the ray.

    midpoint_medium is (c, cnn11, cnn12, cnn21, cnn22). The optional constant
    medium default preserves the standalone helper's existing calling API.
    """
    initial_h = h if predictor_h is None else predictor_h
    halfh = 0.5 * initial_h
    c1, a11, a12, a21, a22 = (c, c_nn11, c_nn12, c_nn21, c_nn22) if midpoint_medium is None else midpoint_medium
    coef = -1.0 / c**2
    coef1 = -1.0 / c1**2
    q11m, q12m = q11 + halfh * c * p11, q12 + halfh * c * p12
    q21m, q22m = q21 + halfh * c * p21, q22 + halfh * c * p22
    p11m = p11 + halfh * coef * (c_nn11 * q11 + c_nn12 * q21)
    p12m = p12 + halfh * coef * (c_nn11 * q12 + c_nn12 * q22)
    p21m = p21 + halfh * coef * (c_nn21 * q11 + c_nn22 * q21)
    p22m = p22 + halfh * coef * (c_nn21 * q12 + c_nn22 * q22)
    hw1 = h * h / initial_h
    hw0 = h - hw1
    return (
        q11 + hw0 * c * p11 + hw1 * c1 * p11m,
        q12 + hw0 * c * p12 + hw1 * c1 * p12m,
        q21 + hw0 * c * p21 + hw1 * c1 * p21m,
        q22 + hw0 * c * p22 + hw1 * c1 * p22m,
        p11 + hw0 * coef * (c_nn11 * q11 + c_nn12 * q21) + hw1 * coef1 * (a11 * q11m + a12 * q21m),
        p12 + hw0 * coef * (c_nn11 * q12 + c_nn12 * q22) + hw1 * coef1 * (a11 * q12m + a12 * q22m),
        p21 + hw0 * coef * (c_nn21 * q11 + c_nn22 * q21) + hw1 * coef1 * (a21 * q11m + a22 * q21m),
        p22 + hw0 * coef * (c_nn21 * q12 + c_nn22 * q22) + hw1 * coef1 * (a21 * q12m + a22 * q22m),
    )
