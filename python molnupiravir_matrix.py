import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.integrate import odeint


def molnupiravir_model(y, t, beta, k, delta, p, c, alpha, gamma, epsilon, epsilon_1, epsilon_2):
    T, E, I, V_wt, V_mu, F = y


    infection_reduction = 1 + epsilon_1 * F
    production_reduction = 1 + epsilon_2 * F


    dT_dt = -beta / infection_reduction * T * V_wt
    dE_dt = beta / infection_reduction * T * V_wt - k * E
    dI_dt = k * E - delta * I
    dV_wt_dt = (1 - epsilon) * p / production_reduction * I - c * V_wt
    dV_mu_dt = epsilon * p / production_reduction * I - c * V_mu
    dF_dt = alpha * V_wt - gamma * F


    return [dT_dt, dE_dt, dI_dt, dV_wt_dt, dV_mu_dt, dF_dt]


def analyze_viral_curve(t_points, V_total, threshold=1e2):
    results = {}


    max_idx = np.argmax(V_total)
    results['peak_viral_load'] = V_total[max_idx]
    results['time_of_peak'] = t_points[max_idx]
    results['auc'] = np.trapz(V_total, t_points)


    above_threshold = V_total > threshold
    if np.any(above_threshold):
        duration_indices = np.where(above_threshold)[0]
        results['infection_duration'] = t_points[duration_indices[-1]] - t_points[duration_indices[0]]
    else:
        results['infection_duration'] = 0


    early_mask = (t_points <= 1.0) & (V_total > 0)
    if np.sum(early_mask) > 2:
        early_t = t_points[early_mask]
        early_V = V_total[early_mask]
        log_V = np.log(early_V)
        coeffs = np.polyfit(early_t, log_V, 1)
        results['viral_upslope'] = coeffs[0]
    else:
        results['viral_upslope'] = np.nan


    post_peak_mask = (t_points > results['time_of_peak']) & (V_total > 0)
    if np.sum(post_peak_mask) > 2:
        post_t = t_points[post_peak_mask]
        post_V = V_total[post_peak_mask]
        log_V = np.log(post_V)
        coeffs = np.polyfit(post_t, log_V, 1)
        results['viral_downslope'] = abs(coeffs[0])
    else:
        results['viral_downslope'] = np.nan


    return results


def solve_model(params, t_points, initial_conditions):
    solution = odeint(molnupiravir_model, initial_conditions, t_points,
                     args=(params['beta'], params['k'], params['delta'], params['p'],
                           params['c'], params['alpha'], params['gamma'], params['epsilon'],
                           params['epsilon_1'], params['epsilon_2']))
    return solution


def run_epsilon_1_analysis(alpha, show_plots=False):
    params_base = {
        'beta': 2.32e-4, 'k': 4.08, 'delta': 38.1, 'p': 4.78e5, 'c': 0.117,
        'alpha': alpha, 'gamma': 1.9, 'epsilon_2': 0.0
    }


    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    epsilon_drug = np.arange(0.01, 1.00, 0.01)
    epsilon_1_values = np.logspace(-5, 1, 25)


    results = {
        'peak_loads': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'durations': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'aucs': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'time_peaks': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'viral_upslopes': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'viral_downslopes': np.zeros((len(epsilon_drug), len(epsilon_1_values)))
    }


    print(f"Running ε₁ analysis with alpha={alpha:.3e}...")


    for i, eps_drug in enumerate(epsilon_drug):
        for j, eps1 in enumerate(epsilon_1_values):
            params = params_base.copy()
            params['epsilon'] = eps_drug
            params['epsilon_1'] = eps1


            try:
                solution = solve_model(params, t_points, initial_conditions)
                V_wt = solution[:, 3]
                analysis = analyze_viral_curve(t_points, V_wt)


                results['peak_loads'][i, j] = analysis['peak_viral_load']
                results['durations'][i, j] = analysis['infection_duration']
                results['aucs'][i, j] = analysis['auc']
                results['time_peaks'][i, j] = analysis['time_of_peak']
                results['viral_upslopes'][i, j] = analysis['viral_upslope'] if not np.isnan(analysis['viral_upslope']) else 0
                results['viral_downslopes'][i, j] = analysis['viral_downslope'] if not np.isnan(analysis['viral_downslope']) else 0
            except:
                results['peak_loads'][i, j] = 1e-10
                results['durations'][i, j] = 0
                results['aucs'][i, j] = 1e-10
                results['time_peaks'][i, j] = 0
                results['viral_upslopes'][i, j] = 0
                results['viral_downslopes'][i, j] = 0


    return results


def run_epsilon_2_analysis(alpha, show_plots=False):
    params_base = {
        'beta': 2.32e-4, 'k': 4.08, 'delta': 38.1, 'p': 4.78e5, 'c': 0.117,
        'alpha': alpha, 'gamma': 1.9, 'epsilon_1': 0.0
    }


    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    epsilon_drug = np.arange(0.01, 1.00, 0.01)
    epsilon_2_values = np.logspace(-5, 1, 25)


    results = {
        'peak_loads': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'durations': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'aucs': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'time_peaks': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'viral_upslopes': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'viral_downslopes': np.zeros((len(epsilon_drug), len(epsilon_2_values)))
    }


    print(f"Running ε₂ analysis with alpha={alpha:.3e}...")


    for i, eps_drug in enumerate(epsilon_drug):
        for j, eps2 in enumerate(epsilon_2_values):
            params = params_base.copy()
            params['epsilon'] = eps_drug
            params['epsilon_2'] = eps2


            try:
                solution = solve_model(params, t_points, initial_conditions)
                V_wt = solution[:, 3]
                analysis = analyze_viral_curve(t_points, V_wt)


                results['peak_loads'][i, j] = analysis['peak_viral_load']
                results['durations'][i, j] = analysis['infection_duration']
                results['aucs'][i, j] = analysis['auc']
                results['time_peaks'][i, j] = analysis['time_of_peak']
                results['viral_upslopes'][i, j] = analysis['viral_upslope'] if not np.isnan(analysis['viral_upslope']) else 0
                results['viral_downslopes'][i, j] = analysis['viral_downslope'] if not np.isnan(analysis['viral_downslope']) else 0
            except:
                results['peak_loads'][i, j] = 1e-10
                results['durations'][i, j] = 0
                results['aucs'][i, j] = 1e-10
                results['time_peaks'][i, j] = 0
                results['viral_upslopes'][i, j] = 0
                results['viral_downslopes'][i, j] = 0


    return results


def plot_ratio_comparison(eps1_results, eps2_results, alpha, outdir='ratio_plots'):
    """Generate compact ratio-only comparison plots for poster"""


    os.makedirs(outdir, exist_ok=True)


    metrics = ['peak_loads', 'durations', 'aucs', 'time_peaks', 'viral_upslopes', 'viral_downslopes']
    titles = {
        'peak_loads': 'Peak Viral Load',
        'durations': 'Infection Duration',
        'aucs': 'Area Under Curve',
        'time_peaks': 'Time of Peak',
        'viral_upslopes': 'Viral Upslope',
        'viral_downslopes': 'Viral Downslope'
    }


    fig, axs = plt.subplots(3, 2, figsize=(9, 12))


    for idx, metric in enumerate(metrics):
        row = idx // 2
        col = idx % 2
        ax = axs[row, col]


        mat1 = eps1_results[metric]
        mat2 = eps2_results[metric]


        # Calculate ratio avoiding division by zero
        ratio = np.divide(mat1, mat2, out=np.ones_like(mat1)*np.nan, where=(mat2!=0))
        log2_ratio = np.log2(ratio)


        # Get valid data for color limits
        valid_data = log2_ratio[np.isfinite(log2_ratio)]
        if len(valid_data) > 0:
            vmin, vmax = np.percentile(valid_data, [2, 98])
            clim = max(abs(vmin), abs(vmax), 0.1)
        else:
            clim = 1.0


        im = ax.imshow(log2_ratio, origin='lower', aspect='auto',
                      cmap='bwr', vmin=-clim, vmax=clim)


        ax.set_title(titles[metric], fontsize=22, fontweight='bold', pad=15)
        ax.set_xlabel('IFN strength', fontsize=18, labelpad=12, fontweight='bold')
        ax.set_ylabel('Drug efficacy (ε)', fontsize=18, labelpad=12, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=14)


        cbar = plt.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label('log₂(ε₁/ε₂)', rotation=270, labelpad=25, fontsize=18, fontweight='bold')
        cbar.ax.tick_params(labelsize=14)


    plt.suptitle(f'IFN Mechanism Comparison: infection rate vs production rate (α = {alpha:.2e})',
                fontsize=22, fontweight='bold', y=0.996)
    plt.tight_layout(rect=[0, 0, 1, 0.99])


    filename = os.path.join(outdir, f'ratio_comparison_alpha_{alpha:.2e}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.show()


def main():
    """Run analysis for three alpha values and generate ratio plots"""


    base_alpha = 9e-2
    alpha_factors = [0.1, 1.0, 10.0]


    for factor in alpha_factors:
        alpha = base_alpha * factor


        print(f"\n{'='*60}")
        print(f"Processing alpha = {alpha:.3e} (factor {factor})")
        print('='*60)


        eps1_results = run_epsilon_1_analysis(alpha)
        eps2_results = run_epsilon_2_analysis(alpha)


        plot_ratio_comparison(eps1_results, eps2_results, alpha)


    print("\n" + "="*60)
    print("COMPLETE! Generated 3 ratio comparison plots.")
    print("="*60)


if __name__ == "__main__":
    main()
