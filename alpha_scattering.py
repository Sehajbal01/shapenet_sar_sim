'''
The directional scattering lobe cos(theta/2)^alpha and its per-triangle exponent alpha.

alpha rides as the 6th material column, r a i d s alpha: a 6-column .mp sets it per triangle, a
5-column one gets DEFAULT_ALPHA, and obj_raidsa / ground_raidsa end in it. Each alpha needs its
own f_alpha,poly(u_r . n), the polynomial fit to the hemisphere integral that normalizes the lobe
so it conserves energy (paper eq:big-int). The fit is the lowest order within MAX_REL_ERROR, and
is cached in alpha_polynomials.json as {alpha: coefficients}, highest power first as np.polyval
takes them. load_mesh fits any alpha the file does not have yet.

The alpha 5 entry is the published f_5,poly, fitted to the paper figure's Riemann sum
(directional_lobe_integral); every other alpha is fitted to the exact lobe_integral.

    python alpha_scattering.py                  paper fig:angular-response panels
    python alpha_scattering.py -alphas 20 100   fit any new alphas, plot each fit against the integral
'''
import argparse
import fcntl
import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch


DEFAULT_ALPHA = 5.0
POLYNOMIALS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'alpha_polynomials.json')
MAX_REL_ERROR = 0.01  # of the float32 polynomial against lobe_integral, anywhere in 0 <= u_r . n <= 1
MAX_ORDER = 20


def alpha_key(alpha):
    '''the alpha_polynomials.json key of alpha; float32 alphas from a .mp map back to the decimal written there'''
    return '%.6g' % float(alpha)


def with_alpha(raids):
    '''(..., 5) r a i d s -> (..., 6) r a i d s alpha with DEFAULT_ALPHA appended; (..., 6) passes through'''
    if raids.shape[-1] == 5:
        raids = torch.cat((raids, torch.full_like(raids[..., :1], DEFAULT_ALPHA)), dim=-1)
    assert raids.shape[-1] == 6, 'material properties are r a i d s [alpha], got %d columns' % raids.shape[-1]
    return raids


def lobe_integral(alpha, x, n_gamma=20001):
    '''
    hemisphere integral of cos(theta/2)^alpha d Omega (paper eq:big-int) at each x = u_r . n

    Integrates over the angle gamma from the reflected ray u_r rather than over the hemisphere: the
    ring of directions at gamma lies above the surface where cos(phi) >= -cot(gamma) tan(e_r), so
    the hemisphere cut is analytic and the integral is 1-D. Exact at e_r = 0 and 90 deg, where it
    has closed forms, and within 3e-5 of a 4000^2 midpoint sum of the 2-D integral in between.
    '''
    gamma = np.linspace(0, np.pi, n_gamma)[:, None]                # (G,1)
    lobe = 2 * np.pi * np.cos(gamma / 2) ** alpha * np.sin(gamma)  # (G,1)
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    total = np.empty(x.shape)
    for start in range(0, x.size, 64):
        sin_e = x[None, start:start + 64]                          # (1,C)
        with np.errstate(divide='ignore', invalid='ignore'):
            edge = -np.cos(gamma) * sin_e / (np.sin(gamma) * np.sqrt(1 - sin_e ** 2))  # (G,C)
        above = np.arccos(np.clip(np.nan_to_num(edge), -1, 1)) / np.pi  # fraction of each ring above the surface
        total[start:start + 64] = np.trapz(lobe * above, gamma[:, 0], axis=0)
    return total


def _polyval_float32(coefficients, x):
    '''Horner's rule in float32, as evaluate_polynomials runs it on the ray tracer's tensors'''
    coefficients, x = np.float32(coefficients), np.float32(x)
    value = np.full_like(x, coefficients[0])
    for c in coefficients[1:]:
        value = value * x + c
    return value


def fit_polynomial(alpha, n_x=1001):
    '''
    the lowest order f_alpha,poly(x), x = u_r . n, within MAX_REL_ERROR of lobe_integral over 0 <= x <= 1

    The error is that of the polynomial evaluated in float32, as the ray tracer evaluates it, which
    is what limits alpha to about 1000: past that the high orders cancel catastrophically.

    outputs:
        coefficients (list): highest power first
        max_rel_error (float): of those coefficients over the x grid
    '''
    if not alpha >= 0:
        raise ValueError('alpha must be >= 0, got %r' % alpha)
    x = np.linspace(0, 1, n_x)
    integral = lobe_integral(alpha, x)
    best = None
    for order in range(MAX_ORDER + 1):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # high orders warn of poor conditioning; the error check decides
            coefficients = np.polyfit(x, integral, order, w=1 / integral)  # least squares in relative error
        error = np.max(np.abs(_polyval_float32(coefficients, x) / integral - 1))
        if best is None or error < best[1]:
            best = (coefficients, error)
        if error <= MAX_REL_ERROR:
            break
    else:
        print('WARNING: alpha_scattering: no polynomial up to order %d is within %g%% for alpha %g; '
              'using order %d at %.2f%%' % (MAX_ORDER, 100 * MAX_REL_ERROR, alpha, len(best[0]) - 1, 100 * best[1]))
    return [float(c) for c in best[0]], float(best[1])


def _read_or_update(new=None):
    '''POLYNOMIALS_PATH under a file lock, as parallel dataset jobs share it, with new merged in and written back'''
    fd = os.open(POLYNOMIALS_PATH, os.O_RDWR | os.O_CREAT, 0o644)
    with os.fdopen(fd, 'r+') as f:
        fcntl.flock(f, fcntl.LOCK_EX if new else fcntl.LOCK_SH)
        text = f.read()
        table = json.loads(text) if text.strip() else {}
        if new:
            table.update(new)
            f.seek(0)
            f.truncate()
            f.write('{\n' + ',\n'.join('    "%s": %s' % (k, json.dumps(table[k]))
                                       for k in sorted(table, key=float)) + '\n}\n')
    return table


_polynomials = {}  # alpha key -> coefficients, as last read from POLYNOMIALS_PATH


def polynomial_coefficients(alphas):
    '''the f_alpha,poly coefficients of each alpha, fitting and saving any POLYNOMIALS_PATH does not have yet'''
    global _polynomials
    keys = [alpha_key(a) for a in alphas]
    if not all(k in _polynomials for k in keys):
        _polynomials = _read_or_update()
        missing = sorted(set(k for k in keys if k not in _polynomials), key=float)
        if missing:
            fits = {}
            for k in missing:
                fits[k], error = fit_polynomial(float(k))
                print('alpha_scattering: alpha %s -> order %d polynomial, max error %.2f%%, saved to %s'
                      % (k, len(fits[k]) - 1, 100 * error, os.path.basename(POLYNOMIALS_PATH)))
            _polynomials = _read_or_update(fits)
    return [_polynomials[k] for k in keys]


def face_polynomials(material_properties):
    '''(F, K+1) f_alpha,poly coefficients of each face, zero padded to the highest order K among them'''
    alphas, face_alpha = torch.unique(material_properties[:, 5], return_inverse=True)
    coefficients = polynomial_coefficients(alphas.tolist())
    width = max(len(c) for c in coefficients)
    table = torch.tensor([[0.0] * (width - len(c)) + list(c) for c in coefficients],
                         dtype=material_properties.dtype, device=material_properties.device)  # (U, K+1)
    return table[face_alpha]


def evaluate_polynomials(coefficients, x):
    '''each row's polynomial at its x, by Horner's rule; coefficients (N, K+1) highest power first, x (N,)'''
    value = coefficients[:, 0]
    for k in range(1, coefficients.shape[1]):
        value = value * x + coefficients[:, k]
    return value


# paper fig:angular-response panels: same height and margins so they line up as (a) (b) (c) in one row
PAPER_PANEL_RC = {'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5}
PAPER_PANEL_HEIGHT_IN = 2.0
LOBE_INTEGRAL_YLABEL = '$\\oiint_H \\cos(\\theta/2)^\\alpha \\, d\\Omega$'


def _paper_panel(width_in, left_in, right_in, bottom_in=0.4, top_in=0.08):
    '''figure with one axes placed in inches, so panels of different width keep the same axes height'''
    fig = plt.figure(figsize=(width_in, PAPER_PANEL_HEIGHT_IN))
    ax = fig.add_axes([left_in / width_in, bottom_in / PAPER_PANEL_HEIGHT_IN,
                       (width_in - left_in - right_in) / width_in,
                       (PAPER_PANEL_HEIGHT_IN - bottom_in - top_in) / PAPER_PANEL_HEIGHT_IN])
    return fig, ax


def plot_angular_response(path='figures/angular_response.png', alphas=(.2, .5, 1, 2, 5, 10, 20, 50, 100), chosen_alpha=5):
    '''
    directional lobe cos(theta/2)^alpha vs the angle theta between the reflected ray and the line of sight (paper fig:angular-response a)
    '''
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap

    theta_deg = np.linspace(0, 180, 1000)
    theta = theta_deg * np.pi / 180
    colors = list(plt.cm.Blues(np.linspace(0.35, 1.0, len(alphas))))  # light = wide lobe, dark = narrow
    colors[list(alphas).index(chosen_alpha)] = plt.matplotlib.colors.to_rgba('tab:orange')

    with plt.rc_context(PAPER_PANEL_RC):
        fig, ax = _paper_panel(2.35, left_in=0.52, right_in=0.5)
        for alpha, color in zip(alphas, colors):
            chosen = alpha == chosen_alpha
            ax.plot(theta_deg, np.cos(theta / 2) ** alpha, color=color, lw=1.8 if chosen else 1.1, zorder=3 if chosen else 2)
        ax.set_xlabel('$\\theta$ (degrees)')
        ax.set_ylabel('$\\cos(\\theta/2)^\\alpha$')
        ax.set_xlim(0, 180)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(np.arange(0, 181, 45))
        ax.grid(alpha=0.3)

        # discrete colorbar as the alpha legend, one cell per curve
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + 0.06 / 2.35, pos.y0, 0.07 / 2.35, pos.height])
        sm = ScalarMappable(norm=BoundaryNorm(np.arange(len(alphas) + 1), len(alphas)), cmap=ListedColormap(colors))
        cb = fig.colorbar(sm, cax=cax, ticks=np.arange(len(alphas)) + 0.5)
        cb.set_ticklabels(['%g' % a for a in alphas])
        cb.ax.tick_params(which='both', length=0, labelsize=6.5)
        cb.ax.minorticks_off()
        cb.set_label('$\\alpha$', labelpad=1)
        fig.savefig(path, dpi=300)
    plt.close(fig)
    print('saved %s' % path)


def directional_lobe_integral(alpha, n_numer=1000, n_r=100):
    '''
    numerical hemisphere integral of cos(theta/2)^alpha d Omega (paper eq:big-int) for n_r reflected-ray elevations e_r
    The Riemann sum behind the paper's fig:angular-response and its f_5,poly numbers, kept as published;
    lobe_integral is the exact version the polynomial fits use.
    Output:
        el_r (n_r,): e_r in radians, measured up from the surface
        total_energy (n_r,): the integral at each e_r
    '''
    # integrate over many small rays in the hemisphere
    az = np.linspace(0,2*np.pi,n_numer).reshape(-1, 1, 1) # (n_numer, 1, 1)
    el = np.linspace(0,np.pi/2,n_numer).reshape( 1,-1, 1) # (1, n_numer, 1)

    # the azimuth of the reflected ray doesn't matter, so fix it and sweep its elevation
    az_r = 0
    el_r = np.linspace(0,np.pi/2,n_r).reshape( 1, 1,-1) # (1, 1, n_r)

    # useful intermediate function to convert azimuth and elevation to a unit vector
    def vec(azimuth, elevation):
        x = np.cos(elevation) * np.cos(azimuth)
        y = np.cos(elevation) * np.sin(azimuth)
        z = np.sin(elevation) + np.zeros_like(azimuth)  # add zeros to ensure the shape is correct for broadcasting
        return np.stack((x, y, z), axis=-1)

    # (n_r,)
    total_energy =  np.sum(
                        np.sum(
                            np.sqrt((1+
                                np.sum( vec(az,el) * vec(az_r,el_r),axis=-1) # (n_numer, n_numer, n_r)
                            )/2)**alpha * np.cos(el)
                            , axis= 0
                        )
                        ,axis=0
                    ) * (2*np.pi/n_numer) * (np.pi/2/n_numer) # need to multiply by the width of each tiny rectangle of integration
    return el_r[0, 0, :], total_energy


def directional_scattering_paper_figure(alpha=5, dir='figures'):
    '''
    paper fig:angular-response: (a) the lobe for several alpha, (b) the lobe integral vs e_r, (c) the same vs u_r . n
    '''
    plot_angular_response(os.path.join(dir, 'angular_response.png'), chosen_alpha=alpha)
    el_r, total_energy = directional_lobe_integral(alpha)
    for name, x, xlabel, xticks in [('total_returned_energy_el', np.degrees(el_r), '$e_r$ (degrees)', np.arange(0, 91, 30)),
                                    ('total_returned_energy_dot', np.sin(el_r), '$\\vec{u}_r \\cdot \\vec{n}$', np.arange(0, 1.01, 0.5))]:
        with plt.rc_context(PAPER_PANEL_RC):
            fig, ax = _paper_panel(2.0, left_in=0.55, right_in=0.15)
            ax.plot(x, total_energy, color='tab:orange', lw=1.8)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(LOBE_INTEGRAL_YLABEL)
            ax.set_xlim(x[0], x[-1])
            ax.set_xticks(xticks)
            ax.grid(alpha=0.3)
            path = os.path.join(dir, name + '.png')
            fig.savefig(path, dpi=300)
        plt.close(fig)
        print('saved %s' % path)

    # linear fit quality, quoted in the paper text
    coeffs = np.polyfit(np.sin(el_r), total_energy, 1)
    rel_err = np.abs(np.polyval(coeffs, np.sin(el_r)) / total_energy - 1)
    print('alpha %g: integral %.3f..%.3f, linear fit %s, max rel err %.2f%%' % (alpha, total_energy.min(), total_energy.max(), coeffs, 100 * rel_err.max()))


def plot_polynomial_fits(alphas, path='figures/alpha_polynomial_fits.png'):
    '''each alpha's cached f_alpha,poly against lobe_integral (left), and its relative error (right)'''
    x = np.linspace(0, 1, 1001)
    fig, (ax_value, ax_error) = plt.subplots(1, 2, figsize=(10, 4))
    for alpha, coefficients in zip(alphas, polynomial_coefficients(alphas)):
        integral = lobe_integral(alpha, x)
        polynomial = _polyval_float32(coefficients, x)
        error = 100 * (polynomial / integral - 1)
        line, = ax_value.plot(x, integral, label='$\\alpha$ = %g, order %d' % (alpha, len(coefficients) - 1))
        ax_value.plot(x, polynomial, '--', color=line.get_color())
        ax_error.plot(x, error, color=line.get_color())
        print('alpha %g: order %d, max error %.3f%%, coefficients %s' % (alpha, len(coefficients) - 1, np.abs(error).max(), coefficients))
    ax_value.set_yscale('log')
    ax_value.set_ylabel(LOBE_INTEGRAL_YLABEL + ' (solid), polynomial (dashed)')
    ax_value.legend()
    for limit in (-100 * MAX_REL_ERROR, 100 * MAX_REL_ERROR):
        ax_error.axhline(limit, color='k', ls=':', lw=1)
    ax_error.set_ylabel('polynomial error (%)')
    for ax in (ax_value, ax_error):
        ax.set_xlabel('$\\vec{u}_r \\cdot \\vec{n}$')
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print('saved %s' % path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-alphas', type=float, nargs='+',
                        help='fit any of these alphas %s lacks, and plot every fit against the integral'
                             % os.path.basename(POLYNOMIALS_PATH))
    args = parser.parse_args()
    if args.alphas:
        plot_polynomial_fits(args.alphas)
    else:
        directional_scattering_paper_figure(alpha=5)
