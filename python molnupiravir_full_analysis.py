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
    """
    Analyze viral curve features as described in Figure 1:
    - Time of viral peak (ARGMAX position)
    - Viral upslope (exponential growth rate using polyfit)
    - Viral downslope (exponential decay rate using polyfit)
    - Area under the curve (AUC)
    - Infection duration (time above threshold)
    """
    results = {}


    # 1. PEAK VIRAL LOAD AND TIME (ARGMAX)
    max_idx = np.argmax(V_total)
    results['peak_viral_load'] = V_total[max_idx]
    results['time_of_peak'] = t_points[max_idx]
    results['peak_index'] = max_idx


    # 2. AREA UNDER THE CURVE (AUC)
    results['auc'] = np.trapz(V_total, t_points)


    # 3. INFECTION DURATION (time above threshold, default 10^2)
    above_threshold = V_total > threshold
    if np.any(above_threshold):
        duration_indices = np.where(above_threshold)[0]
        results['infection_duration'] = t_points[duration_indices[-1]] - t_points[duration_indices[0]]
        results['infection_start_time'] = t_points[duration_indices[0]]
        results['infection_end_time'] = t_points[duration_indices[-1]]
    else:
        results['infection_duration'] = 0
        results['infection_start_time'] = np.nan
        results['infection_end_time'] = np.nan


    # 4. VIRAL UPSLOPE (exponential growth rate in first ~1 day using polyfit)
    early_mask = (t_points <= 1.0) & (V_total > 0)
    if np.sum(early_mask) > 2:
        early_t = t_points[early_mask]
        early_V = V_total[early_mask]
        # Fit exponential growth: log(V) = log(V0) + r*t
        log_V = np.log(early_V)
        coeffs = np.polyfit(early_t, log_V, 1)
        results['viral_upslope'] = coeffs[0]  # growth rate (d^-1)
        results['upslope_r2'] = np.corrcoef(early_t, log_V)[0, 1]**2
    else:
        results['viral_upslope'] = np.nan
        results['upslope_r2'] = np.nan


    # 5. VIRAL DOWNSLOPE (decay rate after peak using polyfit)
    post_peak_mask = (t_points > results['time_of_peak']) & (V_total > 0)
    if np.sum(post_peak_mask) > 2:
        post_t = t_points[post_peak_mask]
        post_V = V_total[post_peak_mask]
        log_V = np.log(post_V)
        coeffs = np.polyfit(post_t, log_V, 1)
        results['viral_downslope'] = abs(coeffs[0])  # decay rate (positive, d^-1)
        results['downslope_r2'] = np.corrcoef(post_t, log_V)[0, 1]**2
    else:
        results['viral_downslope'] = np.nan
        results['downslope_r2'] = np.nan


    return results


def solve_molnupiravir_model(params, t_points, initial_conditions=None):


    if initial_conditions is None:
        # Default initial conditions from the paper
        initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]  # T=1, E=0, I=0, V_wt=1, V_μ=0, F=0


    # Extract parameters
    beta = params['beta']
    k = params['k']
    delta = params['delta']
    p = params['p']
    c = params['c']
    alpha = params['alpha']
    gamma = params['gamma']
    epsilon = params['epsilon']
    epsilon_1 = params['epsilon_1']
    epsilon_2 = params['epsilon_2']


    # Solve the ODE system
    solution = odeint(molnupiravir_model, initial_conditions, t_points,
                     args=(beta, k, delta, p, c, alpha, gamma, epsilon, epsilon_1, epsilon_2))


    return solution


def plot_viral_curve_analysis(t_points, V_total, analysis, title="Viral Curve Analysis"):
    """Plot viral curve with annotated features from Figure 1"""


    # Much larger figure size (doubled)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(32, 24))


    # Plot 1: Linear scale
    ax1.plot(t_points, V_total, 'b-', linewidth=5, label='Total Viral Load')


    # Mark peak
    ax1.plot(analysis['time_of_peak'], analysis['peak_viral_load'], 'ro',
             markersize=20, label=f'Peak: {analysis["peak_viral_load"]:.2e} at t={analysis["time_of_peak"]:.2f}d')


    # Mark infection duration (above threshold)
    if not np.isnan(analysis['infection_start_time']):
        ax1.axhline(y=1e4, color='gray', linestyle='--', alpha=0.7, linewidth=3, label='Threshold (10^4)')
        ax1.axvspan(analysis['infection_start_time'], analysis['infection_end_time'],
                   alpha=0.2, color='red', label=f'Infection Duration: {analysis["infection_duration"]:.2f}d')


    ax1.set_xlabel('Time (days)', fontsize=24, fontweight='bold')
    ax1.set_ylabel('Viral Titer (PFU/mL)', fontsize=24, fontweight='bold')
    ax1.set_title(f'{title} - Linear Scale', fontsize=28, fontweight='bold', pad=30)
    ax1.legend(fontsize=18, loc='best', framealpha=0.95)
    ax1.grid(True, alpha=0.3, linewidth=1.5)
    ax1.tick_params(labelsize=18)


    # Plot 2: Log scale with slope analysis
    ax2.semilogy(t_points, V_total, 'b-', linewidth=5, label='Total Viral Load')


    # Mark peak
    ax2.semilogy(analysis['time_of_peak'], analysis['peak_viral_load'], 'ro',
                markersize=20, label=f'Peak at t={analysis["time_of_peak"]:.2f}d')


    # Show upslope fit
    if not np.isnan(analysis['viral_upslope']):
        early_mask = (t_points <= 1.0) & (V_total > 0)
        if np.sum(early_mask) > 2:
            early_t = t_points[early_mask]
            early_V = V_total[early_mask]
            # Fit line for visualization
            fit_V = early_V[0] * np.exp(analysis['viral_upslope'] * (early_t - early_t[0]))
            ax2.semilogy(early_t, fit_V, 'g--', linewidth=5, alpha=0.8,
                        label=f'Upslope: {analysis["viral_upslope"]:.2f} d⁻¹')


    # Show downslope fit
    if not np.isnan(analysis['viral_downslope']):
        post_peak_mask = (t_points > analysis['time_of_peak']) & (V_total > 0)
        if np.sum(post_peak_mask) > 2:
            post_t = t_points[post_peak_mask]
            post_V = V_total[post_peak_mask]
            # Fit line for visualization
            fit_V = post_V[0] * np.exp(-analysis['viral_downslope'] * (post_t - post_t[0]))
            ax2.semilogy(post_t, fit_V, 'r--', linewidth=5, alpha=0.8,
                        label=f'Downslope: {analysis["viral_downslope"]:.2f} d⁻¹')


    # Mark infection threshold
    if not np.isnan(analysis['infection_start_time']):
        ax2.axhline(y=1e4, color='gray', linestyle='--', alpha=0.7, linewidth=3, label='Threshold (10^4)')


    ax2.set_xlabel('Time (days)', fontsize=24, fontweight='bold')
    ax2.set_ylabel('Viral Titer (log scale)', fontsize=24, fontweight='bold')
    ax2.set_title(f'{title} - Log Scale with Slope Analysis', fontsize=28, fontweight='bold', pad=30)
    ax2.legend(fontsize=18, loc='best', framealpha=0.95)
    ax2.grid(True, alpha=0.3, linewidth=1.5, which='both')
    ax2.tick_params(labelsize=18)


    plt.tight_layout()


    # Save the figure
    plt.savefig('viral_curve_analysis.png', dpi=300, bbox_inches='tight')


    plt.show()


    return fig




def epsilon_1_vs_epsilon_2_heatmap():
    """Generate heat maps for epsilon_1 vs epsilon_2 analysis"""


    # Base parameters
    params_base = {
        'beta': 2.32e-4,    # viral infection rate (PFU/mL)⁻¹·d⁻¹
        'k': 4.08,          # transition rate from E to I (d⁻¹)
        'delta': 38.1,      # death rate of infectious cells (d⁻¹)
        'p': 4.78e5,        # viral production rate (PFU/mL)·d⁻¹
        'c': 0.117,         # viral clearance rate (d⁻¹)
        'alpha': 9e-2,   # interferon production rate (updated)
        'gamma': 1.9,       # interferon clearance rate (updated)
        'epsilon': 0.5,     # molnupiravir efficacy (fraction of mutations)
        'epsilon_1': 1.0,   # IFN needed to reduce infection rate by half
        'epsilon_2': 1.0,   # IFN needed to reduce production rate by half
    }


    # Time points
    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    # Epsilon values to test (log space)
    epsilon_values = np.logspace(-5, 1, 30)  # updated range [1e-5, 1e1]


    # Storage for results
    peak_loads = np.zeros((len(epsilon_values), len(epsilon_values)))
    time_peaks = np.zeros((len(epsilon_values), len(epsilon_values)))
    durations = np.zeros((len(epsilon_values), len(epsilon_values)))
    aucs = np.zeros((len(epsilon_values), len(epsilon_values)))
    upslopes = np.zeros((len(epsilon_values), len(epsilon_values)))
    downslopes = np.zeros((len(epsilon_values), len(epsilon_values)))


    print("Running ε₁ vs ε₂ analysis (this may take a while)...")


    # Double for loop
    for i, eps1 in enumerate(epsilon_values):
        for j, eps2 in enumerate(epsilon_values):
            params = params_base.copy()
            params['epsilon_1'] = eps1
            params['epsilon_2'] = eps2


            try:
                solution = solve_molnupiravir_model(params, t_points, initial_conditions)
                V_wt = solution[:, 3]
                analysis = analyze_viral_curve(t_points, V_wt)


                peak_loads[i, j] = analysis['peak_viral_load']
                time_peaks[i, j] = analysis['time_of_peak']
                durations[i, j] = analysis['infection_duration']
                aucs[i, j] = analysis['auc']
                upslopes[i, j] = analysis['viral_upslope'] if not np.isnan(analysis['viral_upslope']) else 0
                downslopes[i, j] = analysis['viral_downslope'] if not np.isnan(analysis['viral_downslope']) else 0


            except:
                # Handle numerical issues
                peak_loads[i, j] = 1e-10
                time_peaks[i, j] = 0
                durations[i, j] = 0
                aucs[i, j] = 1e-10
                upslopes[i, j] = 0
                downslopes[i, j] = 0


        if (i + 1) % 5 == 0:
            print(f"Completed {i + 1}/{len(epsilon_values)} rows")


    # Create heat maps
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))


    # Define metrics and titles
    metrics = [peak_loads, time_peaks, durations, aucs, upslopes, downslopes]
    titles = ['Peak Viral Load', 'Time of Peak (days)', 'Infection Duration (days)',
              'Area Under Curve', 'Viral Upslope (d⁻¹)', 'Viral Downslope (d⁻¹)']
    cmaps = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'turbo']


    for idx, (metric, title, cmap) in enumerate(zip(metrics, titles, cmaps)):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]


        # Use log scale for better visualization where appropriate
        if title in ['Peak Viral Load', 'Area Under Curve']:
            metric_plot = np.log10(metric + 1e-10)
            cbar_label = f'log₁₀({title})'
        else:
            metric_plot = metric
            cbar_label = title


        # Create heat map
        im = ax.imshow(metric_plot, extent=[np.log10(epsilon_values.min()), np.log10(epsilon_values.max()),
                                          np.log10(epsilon_values.min()), np.log10(epsilon_values.max())],
                      origin='lower', cmap=cmap, aspect='auto')


        ax.set_xlabel('log₁₀(ε₂) - Production Reduction')
        ax.set_ylabel('log₁₀(ε₁) - Infection Reduction')
        ax.set_title(title)


        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(cbar_label, rotation=270, labelpad=20)


        # Add contour lines for better visualization
        contour_levels = 10
        ax.contour(np.linspace(np.log10(epsilon_values.min()), np.log10(epsilon_values.max()), len(epsilon_values)),
                  np.linspace(np.log10(epsilon_values.min()), np.log10(epsilon_values.max()), len(epsilon_values)),
                  metric_plot, levels=contour_levels, colors='white', alpha=0.3, linewidths=0.5)


    plt.tight_layout()
    plt.suptitle('ε₁ vs ε₂ Heat Map Analysis (Drug Efficacy ε = 0.5)', fontsize=20, y=1.02)
    plt.show()


    return epsilon_values, metrics


def drug_efficacy_vs_interferon_heatmaps():
    """Generate heat maps for drug efficacy vs interferon parameters"""


    # Base parameters
    params_base = {
        'beta': 2.32e-4,    # viral infection rate (PFU/mL)⁻¹·d⁻¹
        'k': 4.08,          # transition rate from E to I (d⁻¹)
        'delta': 38.1,      # death rate of infectious cells (d⁻¹)
        'p': 4.78e5,        # viral production rate (PFU/mL)·d⁻¹
        'c': 0.117,         # viral clearance rate (d⁻¹)
        'alpha': 9e-2,   # interferon production rate (updated)
        'gamma': 1.9,       # interferon clearance rate (updated)
        'epsilon': 0.5,     # molnupiravir efficacy (fraction of mutations)
        'epsilon_1': 1.0,   # IFN needed to reduce infection rate by half
        'epsilon_2': 1.0,   # IFN needed to reduce production rate by half
    }


    # Time points
    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    # Parameter ranges
    epsilon_drug = np.linspace(0.01, 0.99, 25)  # Drug efficacy
    epsilon_ifn = np.logspace(-5, 1, 25)  # Interferon effect updated range [1e-5, 1e1]


    # Storage for results
    results_drug_eps1 = {'peak_loads': np.zeros((len(epsilon_drug), len(epsilon_ifn))),
                        'durations': np.zeros((len(epsilon_drug), len(epsilon_ifn))),
                        'aucs': np.zeros((len(epsilon_drug), len(epsilon_ifn))),
                        'time_peaks': np.zeros((len(epsilon_drug), len(epsilon_ifn)))}


    results_drug_eps2 = {'peak_loads': np.zeros((len(epsilon_drug), len(epsilon_ifn))),
                        'durations': np.zeros((len(epsilon_drug), len(epsilon_ifn))),
                        'aucs': np.zeros((len(epsilon_drug), len(epsilon_ifn))),
                        'time_peaks': np.zeros((len(epsilon_drug), len(epsilon_ifn)))}


    print("Running drug efficacy vs interferon analysis...")


    # Drug efficacy vs epsilon_1
    for i, eps_drug in enumerate(epsilon_drug):
        for j, eps1 in enumerate(epsilon_ifn):
            params = params_base.copy()
            params['epsilon'] = eps_drug
            params['epsilon_1'] = eps1


            solution = solve_molnupiravir_model(params, t_points, initial_conditions)
            V_wt = solution[:, 3]
            analysis = analyze_viral_curve(t_points, V_wt)


            results_drug_eps1['peak_loads'][i, j] = analysis['peak_viral_load']
            results_drug_eps1['durations'][i, j] = analysis['infection_duration']
            results_drug_eps1['aucs'][i, j] = analysis['auc']
            results_drug_eps1['time_peaks'][i, j] = analysis['time_of_peak']


    # Drug efficacy vs epsilon_2
    for i, eps_drug in enumerate(epsilon_drug):
        for j, eps2 in enumerate(epsilon_ifn):
            params = params_base.copy()
            params['epsilon'] = eps_drug
            params['epsilon_2'] = eps2


            solution = solve_molnupiravir_model(params, t_points, initial_conditions)
            V_wt = solution[:, 3]
            analysis = analyze_viral_curve(t_points, V_wt)


            results_drug_eps2['peak_loads'][i, j] = analysis['peak_viral_load']
            results_drug_eps2['durations'][i, j] = analysis['infection_duration']
            results_drug_eps2['aucs'][i, j] = analysis['auc']
            results_drug_eps2['time_peaks'][i, j] = analysis['time_of_peak']


    # Create comprehensive heat map plots
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))


    metrics = ['peak_loads', 'durations', 'aucs', 'time_peaks']
    titles = ['Peak Viral Load', 'Infection Duration (days)', 'Area Under Curve', 'Time of Peak (days)']
    cmaps = ['viridis', 'plasma', 'inferno', 'magma']


    # Plot Drug vs epsilon_1
    for i, (metric, title, cmap) in enumerate(zip(metrics, titles, cmaps)):
        ax = axes[0, i]
        data = results_drug_eps1[metric]


        if metric in ['peak_loads', 'aucs']:
            data_plot = np.log10(data + 1e-10)
            cbar_label = f'log₁₀({title})'
        else:
            data_plot = data
            cbar_label = title


        im = ax.imshow(data_plot,
                      extent=[np.log10(epsilon_ifn.min()), np.log10(epsilon_ifn.max()),
                             epsilon_drug.min(), epsilon_drug.max()],
                      origin='lower', cmap=cmap, aspect='auto')


        ax.set_xlabel('log₁₀(ε₁) - Infection Reduction')
        ax.set_ylabel('ε - Drug Efficacy')
        ax.set_title(f'{title}: Drug vs ε₁')


        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(cbar_label, rotation=270, labelpad=20)


    # Plot Drug vs epsilon_2
    for i, (metric, title, cmap) in enumerate(zip(metrics, titles, cmaps)):
        ax = axes[1, i]
        data = results_drug_eps2[metric]


        if metric in ['peak_loads', 'aucs']:
            data_plot = np.log10(data + 1e-10)
            cbar_label = f'log₁₀({title})'
        else:
            data_plot = data
            cbar_label = title


        im = ax.imshow(data_plot,
                      extent=[np.log10(epsilon_ifn.min()), np.log10(epsilon_ifn.max()),
                             epsilon_drug.min(), epsilon_drug.max()],
                      origin='lower', cmap=cmap, aspect='auto')


        ax.set_xlabel('log₁₀(ε₂) - Production Reduction')
        ax.set_ylabel('ε - Drug Efficacy')
        ax.set_title(f'{title}: Drug vs ε₂')


        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(cbar_label, rotation=270, labelpad=20)


    plt.tight_layout()
    plt.suptitle('Drug Efficacy vs Interferon Effects Heat Maps', fontsize=18, y=1.02)
    plt.show()


def comprehensive_epsilon_heatmap():
    """Generate a comprehensive heat map showing all three epsilon parameters"""


    # Base parameters
    params_base = {
        'beta': 2.32e-4,    # viral infection rate (PFU/mL)⁻¹·d⁻¹
        'k': 4.08,          # transition rate from E to I (d⁻¹)
        'delta': 38.1,      # death rate of infectious cells (d⁻¹)
        'p': 4.78e5,        # viral production rate (PFU/mL)·d⁻¹
        'c': 0.117,         # viral clearance rate (d⁻¹)
        'alpha': 9e-2,   # interferon production rate (updated)
        'gamma': 1.9,       # interferon clearance rate (updated)
        'epsilon': 0.5,     # molnupiravir efficacy (fraction of mutations)
        'epsilon_1': 1.0,   # IFN needed to reduce infection rate by half
        'epsilon_2': 1.0,   # IFN needed to reduce production rate by half
    }


    # Time points
    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    # Different epsilon values for comparison
    epsilon_values = [0.1, 0.3, 0.5, 0.7, 0.9]
    epsilon_ifn_values = np.logspace(-5, 1, 20)  # updated range [1e-5, 1e1]


    fig, axes = plt.subplots(len(epsilon_values), 2, figsize=(16, 20))


    print("Running comprehensive epsilon analysis...")


    for row, eps_drug in enumerate(epsilon_values):
        # Storage for this drug efficacy level
        peak_loads_1 = np.zeros((len(epsilon_ifn_values), len(epsilon_ifn_values)))
        peak_loads_2 = np.zeros((len(epsilon_ifn_values), len(epsilon_ifn_values)))


        # epsilon_1 vs epsilon_2 for fixed drug efficacy
        for i, eps1 in enumerate(epsilon_ifn_values):
            for j, eps2 in enumerate(epsilon_ifn_values):
                params = params_base.copy()
                params['epsilon'] = eps_drug
                params['epsilon_1'] = eps1
                params['epsilon_2'] = eps2


                solution = solve_molnupiravir_model(params, t_points, initial_conditions)
                V_wt = solution[:, 3]
                analysis = analyze_viral_curve(t_points, V_wt)


                peak_loads_1[i, j] = analysis['peak_viral_load']


        # Plot for current drug efficacy
        ax1 = axes[row, 0]
        im1 = ax1.imshow(np.log10(peak_loads_1 + 1e-10),
                        extent=[np.log10(epsilon_ifn_values.min()), np.log10(epsilon_ifn_values.max()),
                               np.log10(epsilon_ifn_values.min()), np.log10(epsilon_ifn_values.max())],
                        origin='lower', cmap='viridis', aspect='auto')


        ax1.set_xlabel('log₁₀(ε₂) - Production Reduction')
        ax1.set_ylabel('log₁₀(ε₁) - Infection Reduction')
        ax1.set_title(f'Peak Viral Load (ε = {eps_drug})')


        cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
        cbar1.set_label('log₁₀(Peak Viral Load)', rotation=270, labelpad=20)


        # Duration analysis for same parameters
        durations = np.zeros((len(epsilon_ifn_values), len(epsilon_ifn_values)))
        for i, eps1 in enumerate(epsilon_ifn_values):
            for j, eps2 in enumerate(epsilon_ifn_values):
                params = params_base.copy()
                params['epsilon'] = eps_drug
                params['epsilon_1'] = eps1
                params['epsilon_2'] = eps2


                solution = solve_molnupiravir_model(params, t_points, initial_conditions)
                V_wt = solution[:, 3]
                analysis = analyze_viral_curve(t_points, V_wt)


                durations[i, j] = analysis['infection_duration']


        ax2 = axes[row, 1]
        im2 = ax2.imshow(durations,
                        extent=[np.log10(epsilon_ifn_values.min()), np.log10(epsilon_ifn_values.max()),
                               np.log10(epsilon_ifn_values.min()), np.log10(epsilon_ifn_values.max())],
                        origin='lower', cmap='plasma', aspect='auto')


        ax2.set_xlabel('log₁₀(ε₂) - Production Reduction')
        ax2.set_ylabel('log₁₀(ε₁) - Infection Reduction')
        ax2.set_title(f'Infection Duration (ε = {eps_drug})')


        cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
        cbar2.set_label('Infection Duration (days)', rotation=270, labelpad=20)


        print(f"Completed drug efficacy ε = {eps_drug}")


    plt.tight_layout()
    plt.suptitle('Comprehensive Epsilon Analysis: Different Drug Efficacy Levels', fontsize=20, y=1.001)
    plt.show()


def print_analysis_results(analysis):
    """Print formatted analysis results"""
    print("\n" + "="*60)
    print("VIRAL CURVE ANALYSIS - Figure 1 Features")
    print("="*60)
    print(f"Peak Viral Load:     {analysis['peak_viral_load']:.2e} PFU/mL")
    print(f"Time of Peak:        {analysis['time_of_peak']:.2f} days")
    print(f"Viral Upslope:       {analysis['viral_upslope']:.2f} d⁻¹ (R²={analysis['upslope_r2']:.3f})")
    print(f"Viral Downslope:     {analysis['viral_downslope']:.2f} d⁻¹ (R²={analysis['downslope_r2']:.3f})")
    print(f"Area Under Curve:    {analysis['auc']:.2e}")
    print(f"Infection Duration:  {analysis['infection_duration']:.2f} days")
    if not np.isnan(analysis['infection_start_time']):
        print(f"  - Start time:      {analysis['infection_start_time']:.2f} days")
        print(f"  - End time:        {analysis['infection_end_time']:.2f} days")
    print("="*60)


def plot_molnupiravir_results(t_points, solution, params, title="Molnupiravir-Interferon Model"):


    T, E, I, V_wt, V_mu, F = solution[:, 0], solution[:, 1], solution[:, 2], solution[:, 3], solution[:, 4], solution[:, 5]
    V_total = V_wt + V_mu


    fig, axes = plt.subplots(2, 2, figsize=(14, 10))


    # Plot 1: Cell populations
    ax1 = axes[0, 0]
    ax1.plot(t_points, T, 'b-', label='Target cells (T)', linewidth=2)
    ax1.plot(t_points, E, 'orange', label='Eclipse cells (E)', linewidth=2)
    ax1.plot(t_points, I, 'r-', label='Infected cells (I)', linewidth=2)
    ax1.set_xlabel('Time (days)')
    ax1.set_ylabel('Cell count')
    ax1.set_title('Cell Populations')
    ax1.legend()
    ax1.grid(True, alpha=0.3)


    # Plot 2: Viral loads (log scale)
    ax2 = axes[0, 1]
    ax2.semilogy(t_points, V_wt, 'g-', label='Wild-type virus (V_wt)', linewidth=2)
    ax2.semilogy(t_points, V_mu, 'm-', label='Mutated virus (V_μ)', linewidth=2)
    ax2.semilogy(t_points, V_total, 'k--', label='Total virus', linewidth=2)
    ax2.set_xlabel('Time (days)')
    ax2.set_ylabel('Viral titer (log scale)')
    ax2.set_title('Viral Loads')
    ax2.legend()
    ax2.grid(True, alpha=0.3)


    # Plot 3: Interferon response
    ax3 = axes[1, 0]
    ax3.plot(t_points, F, 'purple', label='Interferon (F)', linewidth=2)
    ax3.set_xlabel('Time (days)')
    ax3.set_ylabel('Interferon level')
    ax3.set_title('Interferon Response')
    ax3.legend()
    ax3.grid(True, alpha=0.3)


    # Plot 4: Mutation fraction
    ax4 = axes[1, 1]
    mutation_fraction = V_mu / (V_total + 1e-10)  # Add small value to avoid division by zero
    ax4.plot(t_points, mutation_fraction, 'purple', linewidth=2)
    ax4.set_xlabel('Time (days)')
    ax4.set_ylabel('Mutated virus fraction')
    ax4.set_title('Mutation Fraction')
    ax4.set_ylim(0, 1)
    ax4.grid(True, alpha=0.3)


    plt.suptitle(f'{title}\nε={params["epsilon"]:.3f}, α={params["alpha"]:.2f}, γ={params["gamma"]:.1f}', fontsize=14)
    plt.tight_layout()
    plt.show()


    # Analyze viral curve
    analysis = analyze_viral_curve(t_points, V_wt)
    print_analysis_results(analysis)


    # Plot detailed viral curve analysis
    plot_viral_curve_analysis(t_points, V_wt, analysis, title)


    return analysis


def run_custom_scale(t_max_days=10, viral_scale_factor=1.0, time_resolution=1000):
    """Run model with custom time and viral scale"""
    # SARS-CoV-2 parameters with gamma = 200
    params_base = {
        'beta': 2.32e-4,    # viral infection rate (PFU/mL)⁻¹·d⁻¹
        'k': 4.08,          # transition rate from E to I (d⁻¹)
        'delta': 38.1,      # death rate of infectious cells (d⁻¹)
        'p': 4.78e5,        # viral production rate (PFU/mL)·d⁻¹
        'c': 0.117,         # viral clearance rate (d⁻¹)
        'alpha': 9e-2,   # interferon production rate (updated)
        'gamma': 1.9,       # interferon clearance rate (updated)
        'epsilon': 0.5,     # molnupiravir efficacy (fraction of mutations)
        'epsilon_1': 1.0,   # IFN needed to reduce infection rate by half
        'epsilon_2': 1.0,   # IFN needed to reduce production rate by half
    }


    t_points_custom = np.linspace(0, t_max_days, time_resolution)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    # Scale viral parameters
    params_custom = params_base.copy()
    params_custom['p'] = params_base['p'] * viral_scale_factor


    solution_custom = solve_molnupiravir_model(params_custom, t_points_custom, initial_conditions)
    analysis_custom = plot_molnupiravir_results(t_points_custom, solution_custom, params_custom,
                                               f"Custom Scale (t_max={t_max_days}d, viral_scale={viral_scale_factor}x)")
    return analysis_custom


def epsilon_1_varied_heatmap(alpha=9e-2, show_plots=True):
    """Generate heat maps with epsilon_1 varied and epsilon_2 fixed at base value.
       alpha: IFN production rate to use in this run (so we can scale it).
    """


    # Base parameters (same as yours) but use the provided alpha
    params_base = {
        'beta': 2.32e-4,    # viral infection rate (PFU/mL)⁻¹·d⁻¹
        'k': 4.08,          # transition rate from E to I (d⁻¹)
        'delta': 38.1,      # death rate of infectious cells (d⁻¹)
        'p': 4.78e5,        # viral production rate (PFU/mL)·d⁻¹
        'c': 0.117,         # viral clearance rate (d⁻¹)
        'alpha': alpha,      # interferon production rate (passed as argument)
        'gamma': 1.9,       # interferon clearance rate (updated)
        'epsilon_2': 0.0,   # Fixed at 0.0
    }


    # Time points
    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    # Parameter ranges as specified
    epsilon_drug = np.arange(0.01, 1.00, 0.01)  # Drug efficacy (epsilon) in steps of 0.01
    epsilon_1_values = np.logspace(-5, 1, 25)  # updated range [1e-5, 1e1]


    # Storage for results - now including viral slopes
    results = {
        'peak_loads': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'durations': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'aucs': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'time_peaks': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'viral_upslopes': np.zeros((len(epsilon_drug), len(epsilon_1_values))),
        'viral_downslopes': np.zeros((len(epsilon_drug), len(epsilon_1_values)))
    }


    print(f"Running epsilon_1 varied analysis (epsilon_2 fixed at 0.0) with alpha={alpha:.3e} ...")


    for i, eps_drug in enumerate(epsilon_drug):
        for j, eps1 in enumerate(epsilon_1_values):
            params = params_base.copy()
            params['epsilon'] = eps_drug
            params['epsilon_1'] = eps1


            try:
                solution = solve_molnupiravir_model(params, t_points, initial_conditions)
                V_wt = solution[:, 3]
                analysis = analyze_viral_curve(t_points, V_wt)


                results['peak_loads'][i, j] = analysis['peak_viral_load']
                results['durations'][i, j] = analysis['infection_duration']
                results['aucs'][i, j] = analysis['auc']
                results['time_peaks'][i, j] = analysis['time_of_peak']
                results['viral_upslopes'][i, j] = analysis['viral_upslope'] if not np.isnan(analysis['viral_upslope']) else 0
                results['viral_downslopes'][i, j] = analysis['viral_downslope'] if not np.isnan(analysis['viral_downslope']) else 0
            except:
                # Handle numerical issues
                results['peak_loads'][i, j] = 1e-10
                results['durations'][i, j] = 0
                results['aucs'][i, j] = 1e-10
                results['time_peaks'][i, j] = 0
                results['viral_upslopes'][i, j] = 0
                results['viral_downslopes'][i, j] = 0


        if (i + 1) % 5 == 0:
            print(f"Completed {i + 1}/{len(epsilon_drug)} rows")


    # Create heat maps - now with 6 subplots (3x2 grid)
    fig, axes = plt.subplots(3, 2, figsize=(16, 20))


    metrics = ['peak_loads', 'durations', 'aucs', 'time_peaks', 'viral_upslopes', 'viral_downslopes']
    titles = ['Peak Viral Load', 'Infection Duration (days)', 'Area Under Curve',
              'Time of Peak (days)', 'Viral Upslope (d⁻¹)', 'Viral Downslope (d⁻¹)']
    cmaps = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'turbo']


    for idx, (metric, title, cmap) in enumerate(zip(metrics, titles, cmaps)):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]


        data = results[metric]


        # Use log scale for better visualization where appropriate
        if metric in ['peak_loads', 'aucs']:
            data_plot = np.log10(data + 1e-10)
            cbar_label = f'log₁₀({title})'
        else:
            data_plot = data
            cbar_label = title


        # Create heat map
        im = ax.imshow(data_plot,
                      extent=[np.log10(epsilon_1_values.min()), np.log10(epsilon_1_values.max()),
                             epsilon_drug.min(), epsilon_drug.max()],
                      origin='lower', cmap=cmap, aspect='auto')


        ax.set_xlabel('log₁₀(ε₁) - Infection Reduction')
        ax.set_ylabel('ε - Drug Efficacy')
        ax.set_title(f'{title} (α={alpha:.2e})')


        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(cbar_label, rotation=270, labelpad=20)


        # Add contour lines for better visualization
        contour_levels = 10
        ax.contour(np.linspace(np.log10(epsilon_1_values.min()), np.log10(epsilon_1_values.max()), len(epsilon_1_values)),
                  np.linspace(epsilon_drug.min(), epsilon_drug.max(), len(epsilon_drug)),
                  data_plot, levels=contour_levels, colors='white', alpha=0.3, linewidths=0.5)


    plt.tight_layout()
    plt.suptitle('ε₁ Varied Heat Maps (ε₂ fixed at 0.0)', fontsize=16, y=1.02)
    plt.show()


    return results


def epsilon_2_varied_heatmap(alpha=9e-2, show_plots=True):
    """Generate heat maps with epsilon_2 varied and epsilon_1 fixed at base value.
       alpha: IFN production rate to use in this run (so we can scale it).
    """


    # Base parameters (same as yours) but use the provided alpha
    params_base = {
        'beta': 2.32e-4,    # viral infection rate (PFU/mL)⁻¹·d⁻¹
        'k': 4.08,          # transition rate from E to I (d⁻¹)
        'delta': 38.1,      # death rate of infectious cells (d⁻¹)
        'p': 4.78e5,        # viral production rate (PFU/mL)·d⁻¹
        'c': 0.117,         # viral clearance rate (d⁻¹)
        'alpha': alpha,      # interferon production rate (passed as argument)
        'gamma': 1.9,       # interferon clearance rate (updated)
        'epsilon_1': 0.0,   # Fixed at 0.0
    }


    # Time points
    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    # Parameter ranges as specified
    epsilon_drug = np.arange(0.01, 1.00, 0.01)  # Drug efficacy (epsilon) in steps of 0.01
    epsilon_2_values = np.logspace(-5, 1, 25)  # updated range [1e-5, 1e1]


    # Storage for results - now including viral slopes
    results = {
        'peak_loads': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'durations': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'aucs': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'time_peaks': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'viral_upslopes': np.zeros((len(epsilon_drug), len(epsilon_2_values))),
        'viral_downslopes': np.zeros((len(epsilon_drug), len(epsilon_2_values)))
    }


    print(f"Running epsilon_2 varied analysis (epsilon_1 fixed at 0.0) with alpha={alpha:.3e} ...")


    for i, eps_drug in enumerate(epsilon_drug):
        for j, eps2 in enumerate(epsilon_2_values):
            params = params_base.copy()
            params['epsilon'] = eps_drug
            params['epsilon_2'] = eps2


            try:
                solution = solve_molnupiravir_model(params, t_points, initial_conditions)
                V_wt = solution[:, 3]
                analysis = analyze_viral_curve(t_points, V_wt)


                results['peak_loads'][i, j] = analysis['peak_viral_load']
                results['durations'][i, j] = analysis['infection_duration']
                results['aucs'][i, j] = analysis['auc']
                results['time_peaks'][i, j] = analysis['time_of_peak']
                results['viral_upslopes'][i, j] = analysis['viral_upslope'] if not np.isnan(analysis['viral_upslope']) else 0
                results['viral_downslopes'][i, j] = analysis['viral_downslope'] if not np.isnan(analysis['viral_downslope']) else 0
            except:
                # Handle numerical issues
                results['peak_loads'][i, j] = 1e-10
                results['durations'][i, j] = 0
                results['aucs'][i, j] = 1e-10
                results['time_peaks'][i, j] = 0
                results['viral_upslopes'][i, j] = 0
                results['viral_downslopes'][i, j] = 0


        if (i + 1) % 5 == 0:
            print(f"Completed {i + 1}/{len(epsilon_drug)} rows")


    # Create heat maps - now with 6 subplots (3x2 grid)
    fig, axes = plt.subplots(3, 2, figsize=(16, 20))


    metrics = ['peak_loads', 'durations', 'aucs', 'time_peaks', 'viral_upslopes', 'viral_downslopes']
    titles = ['Peak Viral Load', 'Infection Duration (days)', 'Area Under Curve',
              'Time of Peak (days)', 'Viral Upslope (d⁻¹)', 'Viral Downslope (d⁻¹)']
    cmaps = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'turbo']


    for idx, (metric, title, cmap) in enumerate(zip(metrics, titles, cmaps)):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]


        data = results[metric]


        # Use log scale for better visualization where appropriate
        if metric in ['peak_loads', 'aucs']:
            data_plot = np.log10(data + 1e-10)
            cbar_label = f'log₁₀({title})'
        else:
            data_plot = data
            cbar_label = title


        # Create heat map
        im = ax.imshow(data_plot,
                      extent=[np.log10(epsilon_2_values.min()), np.log10(epsilon_2_values.max()),
                             epsilon_drug.min(), epsilon_drug.max()],
                      origin='lower', cmap=cmap, aspect='auto')


        ax.set_xlabel('log₁₀(ε₂) - Production Reduction')
        ax.set_ylabel('ε - Drug Efficacy')
        ax.set_title(f'{title} (α={alpha:.2e})')


        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(cbar_label, rotation=270, labelpad=20)


        # Add contour lines for better visualization
        contour_levels = 10
        ax.contour(np.linspace(np.log10(epsilon_2_values.min()), np.log10(epsilon_2_values.max()), len(epsilon_2_values)),
                  np.linspace(epsilon_drug.min(), epsilon_drug.max(), len(epsilon_drug)),
                  data_plot, levels=contour_levels, colors='white', alpha=0.3, linewidths=0.5)


    plt.tight_layout()
    plt.suptitle('ε₂ Varied Heat Maps (ε₁ fixed at 0.0)', fontsize=16, y=1.02)
    plt.show()


    return results


# --- Helpers to compare eps1 vs eps2 across alpha factors ---
def safe_divide(numer, denom, eps=1e-12):
    """
    Elementwise numer / denom with safe handling of zeros. Cells where denom≈0 become NaN.
    """
    numer = np.array(numer, dtype=float)
    denom = np.array(denom, dtype=float)
    denom_safe = denom + eps
    ratio = numer / denom_safe
    ratio[denom <= eps] = np.nan
    return ratio


def compute_eps1_over_eps2(all_results, metrics=None):
    """
    all_results: dict like {factor: {'eps1_results': {...}, 'eps2_results': {...}}, ...}
    Returns eps_ratios[factor][metric] = eps1_matrix / eps2_matrix
    """
    if metrics is None:
        metrics = ['peak_loads','durations','aucs','time_peaks','viral_upslopes','viral_downslopes']


    eps_ratios = {}
    for factor, entry in all_results.items():
        eps1_results = entry.get('eps1_results')
        eps2_results = entry.get('eps2_results')
        if eps1_results is None or eps2_results is None:
            raise KeyError(f"Missing eps1_results or eps2_results for alpha factor {factor}")
        eps_ratios[factor] = {}
        for metric in metrics:
            mat1 = eps1_results[metric]
            mat2 = eps2_results[metric]
            if mat1.shape != mat2.shape:
                raise ValueError(f"Shape mismatch for metric {metric} at factor {factor}: {mat1.shape} vs {mat2.shape}")
            eps_ratios[factor][metric] = safe_divide(mat1, mat2)
    return eps_ratios


def plot_eps1_eps2_comparison(all_results, eps_ratios, factor, metric,
                              alpha_fade=0.2, cmap_metric='viridis', cmap_ratio='bwr',
                              save=False, outdir='eps1_eps2_comparisons'):
    """
    Displays side-by-side: faded eps1, faded eps2, and log2(eps1/eps2) for a given alpha factor and metric.
    """
    entry = all_results[factor]
    mat_eps1 = entry['eps1_results'][metric]
    mat_eps2 = entry['eps2_results'][metric]
    ratio = eps_ratios[factor][metric]


    # index-based axes (can be replaced with real epsilon arrays if desired)
    nx, ny = mat_eps1.shape
    xcoords = np.arange(ny)
    ycoords = np.arange(nx)
    extent = [xcoords.min(), xcoords.max(), ycoords.min(), ycoords.max()]


    fig, axs = plt.subplots(1, 3, figsize=(15, 5))


    im0 = axs[0].imshow(np.ma.masked_invalid(mat_eps1), origin='lower', extent=extent,
                        aspect='auto', cmap=cmap_metric, alpha=alpha_fade)
    axs[0].set_title(f'eps1 (α factor={factor}) faded')
    axs[0].set_xlabel('col idx'); axs[0].set_ylabel('row idx')
    plt.colorbar(im0, ax=axs[0], shrink=0.8)


    im1 = axs[1].imshow(np.ma.masked_invalid(mat_eps2), origin='lower', extent=extent,
                        aspect='auto', cmap=cmap_metric, alpha=alpha_fade)
    axs[1].set_title(f'eps2 (α factor={factor}) faded')
    axs[1].set_xlabel('col idx'); axs[1].set_ylabel('row idx')
    plt.colorbar(im1, ax=axs[1], shrink=0.8)


    with np.errstate(invalid='ignore'):
        log2fc = np.log2(ratio)
    v = np.nanpercentile(log2fc, [2, 98])
    clim = max(abs(v[0]), abs(v[1]), 1e-6)
    im2 = axs[2].imshow(np.ma.masked_invalid(log2fc), origin='lower', extent=extent,
                        aspect='auto', cmap=cmap_ratio, vmin=-clim, vmax=clim)
    axs[2].set_title('log2(eps1 / eps2)')
    axs[2].set_xlabel('col idx'); axs[2].set_ylabel('row idx')
    plt.colorbar(im2, ax=axs[2], shrink=0.8)


    plt.suptitle(f'Metric: {metric} — alpha factor {factor}')
    plt.tight_layout(rect=[0, 0, 1, 0.95])


    if save:
        os.makedirs(outdir, exist_ok=True)
        fname = os.path.join(outdir, f'eps1_vs_eps2_{metric}_alpha{factor}.png')
        fig.savefig(fname, dpi=300, bbox_inches='tight')
        print(f"Saved {fname}")


    plt.show()
    return fig


def epsilon_vs_alpha_gamma_heatmaps():
    """Generate two heat maps: one for epsilon vs. alpha, one for epsilon vs. gamma, showing only peak viral load. Alpha is fixed at 9e-2."""
    params_base = {
        'beta': 2.32e-4,
        'k': 4.08,
        'delta': 38.1,
        'p': 4.78e5,
        'c': 0.117,
        'alpha': 9e-2,  # fixed
        'gamma': 1.9,
        'epsilon': 0.5,
        'epsilon_1': 1.0,
        'epsilon_2': 1.0,
    }
    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    epsilon_drug = np.linspace(0.01, 0.99, 50)
    # alpha is fixed, so only one value
    alpha_values = np.array([9e-2])
    gamma_values = np.arange(0.0, 2.01, 0.05)
    peak_loads_alpha = np.zeros((len(epsilon_drug), len(alpha_values)))
    peak_loads_gamma = np.zeros((len(epsilon_drug), len(gamma_values)))
    print("Running epsilon vs. alpha heatmap analysis (alpha fixed at 9e-2)...")
    for i, eps_drug in enumerate(epsilon_drug):
        for j, alpha in enumerate(alpha_values):
            params = params_base.copy()
            params['epsilon'] = eps_drug
            params['alpha'] = alpha
            solution = solve_molnupiravir_model(params, t_points, initial_conditions)
            V_wt = solution[:, 3]
            peak_loads_alpha[i, j] = np.max(V_wt)
    print("Running epsilon vs. gamma heatmap analysis (alpha fixed at 9e-2)...")
    for i, eps_drug in enumerate(epsilon_drug):
        for j, gamma in enumerate(gamma_values):
            params = params_base.copy()
            params['epsilon'] = eps_drug
            params['gamma'] = gamma
            solution = solve_molnupiravir_model(params, t_points, initial_conditions)
            V_wt = solution[:, 3]
            peak_loads_gamma[i, j] = np.max(V_wt)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    im0 = axes[0].imshow(np.log10(peak_loads_alpha + 1e-10),
                        extent=[alpha_values.min(), alpha_values.max(), epsilon_drug.min(), epsilon_drug.max()],
                        origin='lower', cmap='viridis', aspect='auto')
    axes[0].set_xlabel('α - IFN Production Rate (fixed at 0.09)')
    axes[0].set_ylabel('ε - Drug Efficacy')
    axes[0].set_title('Peak Viral Load: Epsilon vs α (α=0.09)')
    cbar0 = plt.colorbar(im0, ax=axes[0], shrink=0.8)
    cbar0.set_label('log₁₀(Peak Viral Load)', rotation=270, labelpad=20)
    im1 = axes[1].imshow(np.log10(peak_loads_gamma + 1e-10),
                        extent=[gamma_values.min(), gamma_values.max(), epsilon_drug.min(), epsilon_drug.max()],
                        origin='lower', cmap='plasma', aspect='auto')
    axes[1].set_xlabel('γ - IFN Clearance Rate')
    axes[1].set_ylabel('ε - Drug Efficacy')
    axes[1].set_title('Peak Viral Load: Epsilon vs γ (α=0.09)')
    cbar1 = plt.colorbar(im1, ax=axes[1], shrink=0.8)
    cbar1.set_label('log₁₀(Peak Viral Load)', rotation=270, labelpad=20)
    plt.tight_layout()
    plt.suptitle('Peak Viral Load Heat Maps (α=0.09)', fontsize=18, y=1.02)
    plt.show()
    return peak_loads_alpha, peak_loads_gamma


# New function: Heatmap of peak interferon as a function of fixed alpha (9e-2) and epsilon
def peak_interferon_vs_alpha_epsilon_heatmap():
    """Generate a heat map of peak interferon (F) as a function of fixed alpha (9e-2) and epsilon."""
    params_base = {
        'beta': 2.32e-4,
        'k': 4.08,
        'delta': 38.1,
        'p': 4.78e5,
        'c': 0.117,
        'alpha': 9e-2,  # fixed
        'gamma': 1.9,
        'epsilon': 0.5,
        'epsilon_1': 1.0,
        'epsilon_2': 1.0,
    }
    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    # alpha is fixed, so only one value
    alpha_values = np.array([9e-2])
    epsilon_values = np.linspace(0.01, 0.99, 50)
    peak_F = np.zeros((len(alpha_values), len(epsilon_values)))
    print("Running peak interferon (F) heatmap analysis for fixed alpha = 9e-2 vs epsilon...")
    for i, alpha in enumerate(alpha_values):
        for j, epsilon in enumerate(epsilon_values):
            params = params_base.copy()
            params['alpha'] = alpha
            params['epsilon'] = epsilon
            solution = solve_molnupiravir_model(params, t_points, initial_conditions)
            F = solution[:, 5]
            peak_F[i, j] = np.max(F)
    plt.figure(figsize=(8, 3))
    im = plt.imshow(np.log10(peak_F + 1e-12),
                   extent=[epsilon_values.min(), epsilon_values.max(), alpha_values.min(), alpha_values.max()],
                   aspect='auto', cmap='viridis', origin='lower')
    plt.xlabel('ε - Drug Efficacy')
    plt.ylabel('α - IFN Production Rate (fixed at 0.09)')
    plt.title('Peak Interferon (F) Heat Map: α=0.09 vs ε')
    cbar = plt.colorbar(im, shrink=0.8)
    cbar.set_label('log₁₀(Peak Interferon F)', rotation=270, labelpad=20)
    plt.tight_layout()
    plt.savefig('peak_interferon_alpha_fixed_vs_epsilon.png')
    plt.show()
    return peak_F


# New function: Heatmap of peak interferon as a function of gamma and epsilon, with alpha fixed at 9e-2
def peak_interferon_vs_gamma_epsilon_heatmap():
    """Generate a heat map of peak interferon (F) as a function of gamma and epsilon, with alpha fixed at 9e-2."""
    params_base = {
        'beta': 2.32e-4,
        'k': 4.08,
        'delta': 38.1,
        'p': 4.78e5,
        'c': 0.117,
        'alpha': 9e-2,  # fixed
        'gamma': 1.9,
        'epsilon': 0.5,
        'epsilon_1': 1.0,
        'epsilon_2': 1.0,
    }
    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    gamma_values = np.arange(0.0, 2.01, 0.05)
    epsilon_values = np.linspace(0.01, 0.99, 50)
    peak_F = np.zeros((len(gamma_values), len(epsilon_values)))
    print("Running peak interferon (F) heatmap analysis for gamma vs epsilon (alpha fixed at 9e-2)...")
    for i, gamma in enumerate(gamma_values):
        for j, epsilon in enumerate(epsilon_values):
            params = params_base.copy()
            params['gamma'] = gamma
            params['epsilon'] = epsilon
            solution = solve_molnupiravir_model(params, t_points, initial_conditions)
            F = solution[:, 5]
            peak_F[i, j] = np.max(F)
    plt.figure(figsize=(8, 6))
    im = plt.imshow(np.log10(peak_F + 1e-12),
                   extent=[epsilon_values.min(), epsilon_values.max(), gamma_values.min(), gamma_values.max()],
                   origin='lower', cmap='viridis', aspect='auto')
    plt.xlabel('ε - Drug Efficacy')
    plt.ylabel('γ - IFN Clearance Rate')
    plt.title('Peak Interferon (F) Heat Map: γ vs ε (α=0.09)')
    cbar = plt.colorbar(im, shrink=0.8)
    cbar.set_label('log₁₀(Peak Interferon F)', rotation=270, labelpad=20)
    plt.tight_layout()
    plt.savefig('peak_interferon_gamma_vs_epsilon_alpha_fixed.png')
    plt.show()
    return peak_F


# New function: Line graph of peak viral load vs drug efficacy (epsilon)
def plot_peak_viral_load_vs_epsilon():
    """Create a line graph plotting peak viral load as a function of drug efficacy (epsilon)"""


    # Base parameters
    params_base = {
        'beta': 2.32e-4,    # viral infection rate (PFU/mL)⁻¹·d⁻¹
        'k': 4.08,          # transition rate from E to I (d⁻¹)
        'delta': 38.1,      # death rate of infectious cells (d⁻¹)
        'p': 4.78e5,        # viral production rate (PFU/mL)·d⁻¹
        'c': 0.117,         # viral clearance rate (d⁻¹)
        'alpha': 9e-2,      # interferon production rate
        'gamma': 1.9,       # interferon clearance rate
        'epsilon_1': 1.0,   # IFN needed to reduce infection rate by half
        'epsilon_2': 1.0,   # IFN needed to reduce production rate by half
    }


    # Time points
    t_points = np.linspace(0, 20, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    # Drug efficacy values to test
    epsilon_values = np.linspace(0.01, 0.99, 50)  # From 0.01 to 0.99


    # Storage for peak viral loads
    peak_viral_loads = []


    print("Calculating peak viral load for different drug efficacy values...")


    for epsilon in epsilon_values:
        params = params_base.copy()
        params['epsilon'] = epsilon


        try:
            solution = solve_molnupiravir_model(params, t_points, initial_conditions)
            V_wt = solution[:, 3]
            V_mu = solution[:, 4]
            V_total = V_wt + V_mu


            # Get peak viral load
            peak_load = np.max(V_total)
            peak_viral_loads.append(peak_load)


        except:
            # Handle numerical issues
            peak_viral_loads.append(1e-10)


    # Create the line graph
    plt.figure(figsize=(10, 6))
    plt.plot(epsilon_values, peak_viral_loads, 'b-', linewidth=2, marker='o', markersize=4)
    plt.xlabel('Drug Efficacy (ε)', fontsize=12)
    plt.ylabel('Peak Viral Load (PFU/mL)', fontsize=12)
    plt.title('Peak Viral Load vs Drug Efficacy (ε)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)


    # Use log scale for y-axis since viral loads can vary by orders of magnitude
    plt.yscale('log')


    # Add some statistics
    min_peak = min(peak_viral_loads)
    max_peak = max(peak_viral_loads)
    reduction_factor = max_peak / min_peak if min_peak > 0 else 1


    plt.text(0.02, 0.98, f'Max peak: {max_peak:.2e} PFU/mL\nMin peak: {min_peak:.2e} PFU/mL\nReduction: {reduction_factor:.1f}x',
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))


    plt.tight_layout()
    plt.show()


    return epsilon_values, peak_viral_loads
def calculate_percent_inhibition(treated_titer, untreated_titer):
    """CORRECTED: Calculate percent inhibition as W, M, or N.
    Percent inhibition = 1 - (V_treated / V_untreated)


    Returns value between 0 and 1, where:
    - 0 = no inhibition
    - 1 = complete inhibition (100%)
    """
    if untreated_titer <= 0:
        return 0.0
    return 1.0 - (treated_titer / untreated_titer)




def calculate_bliss_synergy(W, M, N):
    """
    Calculate Bliss synergy using Equation 3 from the paper.


    S = W - [M + (1-M)N]


    Parameters:
    W: observed inhibition with both drugs
    M: observed inhibition with interferon only
    N: observed inhibition with antiviral only


    Returns: Synergy value (positive = synergistic, negative = antagonistic)
    """
    expected = M + (1 - M) * N
    synergy = W - expected
    return synergy


def get_viral_titer_at_time(params, timepoint=72.0):
    """
    Solve model and return viral titer at specific timepoint (default 72h).


    Returns: viral titer (V_wt) at timepoint
    """
    t_points = np.linspace(0, timepoint, 1000)
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    # Import from your existing code
    from __main__ import solve_molnupiravir_model


    solution = solve_molnupiravir_model(params, t_points, initial_conditions)
    V_wt = solution[:, 3]


    # Return viral titer at the final timepoint
    return V_wt[-1]


def calculate_synergy_heatmap(base_params, epsilon_drug_range, epsilon_ifn_range,
                              ifn_type='epsilon_1', timepoint=72.0):
    """
    Calculate synergy heatmap for drug + interferon combination.


    Parameters:
    base_params: base parameter dictionary
    epsilon_drug_range: array of drug efficacy values
    epsilon_ifn_range: array of interferon efficacy values
    ifn_type: 'epsilon_1' or 'epsilon_2'
    timepoint: time to measure viral load (default 72h)


    Returns: dictionary with W, M, N, bliss_synergy matrices
    """
    n_drug = len(epsilon_drug_range)
    n_ifn = len(epsilon_ifn_range)


    # Storage matrices
    W_matrix = np.zeros((n_drug, n_ifn))  # Both drugs
    M_matrix = np.zeros((n_drug, n_ifn))  # Interferon only
    N_matrix = np.zeros((n_drug, n_ifn))  # Antiviral only
    bliss_matrix = np.zeros((n_drug, n_ifn))


    # Get untreated baseline
    params_untreated = base_params.copy()
    params_untreated['epsilon'] = 0.0
    params_untreated['epsilon_1'] = 0.0
    params_untreated['epsilon_2'] = 0.0
    untreated_titer = get_viral_titer_at_time(params_untreated, timepoint)


    print(f"Untreated viral titer at {timepoint}h: {untreated_titer:.2e}")
    print(f"Calculating synergy for {ifn_type}...")


    for i, eps_drug in enumerate(epsilon_drug_range):
        for j, eps_ifn in enumerate(epsilon_ifn_range):


            # W: Both drugs
            params_both = base_params.copy()
            params_both['epsilon'] = eps_drug
            if ifn_type == 'epsilon_1':
                params_both['epsilon_1'] = eps_ifn
                params_both['epsilon_2'] = 0.0
            else:
                params_both['epsilon_1'] = 0.0
                params_both['epsilon_2'] = eps_ifn


            titer_both = get_viral_titer_at_time(params_both, timepoint)
            W = calculate_percent_inhibition(titer_both, untreated_titer)
            W_matrix[i, j] = W


            # M: Interferon only
            params_ifn = base_params.copy()
            params_ifn['epsilon'] = 0.0
            if ifn_type == 'epsilon_1':
                params_ifn['epsilon_1'] = eps_ifn
                params_ifn['epsilon_2'] = 0.0
            else:
                params_ifn['epsilon_1'] = 0.0
                params_ifn['epsilon_2'] = eps_ifn


            titer_ifn = get_viral_titer_at_time(params_ifn, timepoint)
            M = calculate_percent_inhibition(titer_ifn, untreated_titer)
            M_matrix[i, j] = M


            # N: Antiviral only
            params_drug = base_params.copy()
            params_drug['epsilon'] = eps_drug
            params_drug['epsilon_1'] = 0.0
            params_drug['epsilon_2'] = 0.0


            titer_drug = get_viral_titer_at_time(params_drug, timepoint)
            N = calculate_percent_inhibition(titer_drug, untreated_titer)
            N_matrix[i, j] = N


            # Calculate Bliss synergy
            bliss = calculate_bliss_synergy(W, M, N)
            bliss_matrix[i, j] = bliss


        if (i + 1) % 10 == 0:
            print(f"Completed {i + 1}/{n_drug} drug concentrations")


    return {
        'W': W_matrix,
        'M': M_matrix,
        'N': N_matrix,
        'bliss_synergy': bliss_matrix,
        'untreated_titer': untreated_titer
    }


def plot_synergy_heatmap(epsilon_drug_range, epsilon_ifn_range, synergy_results,
                         ifn_type='epsilon_1', title_suffix=''):
    """
    Create a single heatmap of Bliss synergy.
    """
    fig, ax = plt.subplots(figsize=(20, 16))


    bliss = synergy_results['bliss_synergy']


    # Convert to log scale for better visualization
    epsilon_ifn_log = np.log10(epsilon_ifn_range)


    # Plot Bliss Synergy
    levels_synergy = np.linspace(-0.5, 0.5, 21)
    cs = ax.contourf(epsilon_ifn_log, epsilon_drug_range, bliss,
                     levels=levels_synergy, cmap='RdBu_r', extend='both')
    ax.contour(epsilon_ifn_log, epsilon_drug_range, bliss,
               levels=[0], colors='black', linewidths=2, linestyles='solid')
    ax.set_xlabel(f'log₁₀({ifn_type}) - Interferon Effect', fontsize=12)
    ax.set_ylabel('ε - Drug Efficacy', fontsize=40)
    ax.set_title(f'Bliss Synergy: Antiviral + {ifn_type} {title_suffix}',
                 fontsize=30, fontweight='bold')
    cbar = plt.colorbar(cs, ax=ax)
    cbar.set_label('Synergy (S)', fontsize=40)


    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')


    plt.tight_layout()
    plt.show()


    return fig


def run_synergy_analysis():
    """
    Main function to run complete synergy analysis for both interferon types.
    """
    # Base parameters
    params_base = {
        'beta': 2.32e-4,
        'k': 4.08,
        'delta': 38.1,
        'p': 4.78e5,
        'c': 0.117,
        'alpha': 9e-2,
        'gamma': 1.9,
        'epsilon': 0.5,
        'epsilon_1': 1.0,
        'epsilon_2': 1.0,
    }


    # Drug efficacy range
    epsilon_drug_range = np.linspace(0.01, 0.99, 30)


    # Interferon effect range (log scale)
    epsilon_ifn_range = np.logspace(-5, 1, 30)


    # Measurement timepoint (72 hours as specified in transcript)
    timepoint = 72.0


    print("="*60)
    print("SYNERGY ANALYSIS")
    print("="*60)
    print(f"Timepoint: {timepoint} hours")
    print(f"Drug efficacy range: {epsilon_drug_range.min():.2f} to {epsilon_drug_range.max():.2f}")
    print(f"Interferon range: {epsilon_ifn_range.min():.2e} to {epsilon_ifn_range.max():.2e}")
    print("="*60)


    # Analysis 1: Antiviral + Epsilon_1 (Interferon Beta)
    print("\n1. Analyzing Antiviral + Epsilon_1 (Interferon Beta)...")
    results_eps1 = calculate_synergy_heatmap(
        params_base, epsilon_drug_range, epsilon_ifn_range,
        ifn_type='epsilon_1', timepoint=timepoint
    )


    plot_synergy_heatmap(
        epsilon_drug_range, epsilon_ifn_range, results_eps1,
        ifn_type='epsilon_1', title_suffix=f'(t={timepoint}h)'
    )


    # Analysis 2: Antiviral + Epsilon_2 (Interferon Epsilon)
    print("\n2. Analyzing Antiviral + Epsilon_2 (Interferon Epsilon)...")
    results_eps2 = calculate_synergy_heatmap(
        params_base, epsilon_drug_range, epsilon_ifn_range,
        ifn_type='epsilon_2', timepoint=timepoint
    )


    plot_synergy_heatmap(
        epsilon_drug_range, epsilon_ifn_range, results_eps2,
        ifn_type='epsilon_2', title_suffix=f'(t={timepoint}h)'
    )


    # Print summary statistics
    print("\n" + "="*60)
    print("SYNERGY SUMMARY")
    print("="*60)
    print(f"\nEpsilon_1 (Interferon Beta):")
    print(f"  Mean synergy: {np.mean(results_eps1['bliss_synergy']):.4f}")
    print(f"  Max synergy: {np.max(results_eps1['bliss_synergy']):.4f}")
    print(f"  Min synergy: {np.min(results_eps1['bliss_synergy']):.4f}")
    print(f"  % Synergistic (S>0): {100*np.sum(results_eps1['bliss_synergy']>0)/results_eps1['bliss_synergy'].size:.1f}%")


    print(f"\nEpsilon_2 (Interferon Epsilon):")
    print(f"  Mean synergy: {np.mean(results_eps2['bliss_synergy']):.4f}")
    print(f"  Max synergy: {np.max(results_eps2['bliss_synergy']):.4f}")
    print(f"  Min synergy: {np.min(results_eps2['bliss_synergy']):.4f}")
    print(f"  % Synergistic (S>0): {100*np.sum(results_eps2['bliss_synergy']>0)/results_eps2['bliss_synergy'].size:.1f}%")
    print("="*60)


    return results_eps1, results_eps2
# Main execution
if __name__ == "__main__":


    params_base = {
        'beta': 2.32e-4,    # viral infection rate (PFU/mL)⁻¹·d⁻¹
        'k': 4.08,          # transition rate from E to I (d⁻¹)
        'delta': 38.1,      # death rate of infectious cells (d⁻¹)
        'p': 4.78e5,        # viral production rate (PFU/mL)·d⁻¹
        'c': 0.117,         # viral clearance rate (d⁻¹)
        'alpha': 9e-2,   # interferon production rate (updated)
        'gamma': 1.9,       # interferon clearance rate (updated)
        'epsilon': 0.5,     # molnupiravir efficacy (fraction of mutations)
        'epsilon_1': 1.0,   # IFN needed to reduce infection rate by half
        'epsilon_2': 1.0,   # IFN needed to reduce production rate by half
    }


    # Time points (0 to 300 days) - EXTENDED SCALE
    t_max = 300
    t_points = np.linspace(0, t_max, 2000)


    # Initial conditions: T=1, E=0, I=0, V_wt=1, V_μ=0, F=0
    initial_conditions = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


    # Solve the model
    solution = solve_molnupiravir_model(params_base, t_points, initial_conditions)


    # Plot results and analyze with Figure 1 features
    analysis = plot_molnupiravir_results(t_points, solution, params_base)


    # Print final analysis results
    print("\n" + "="*60)
    print("VIRAL CURVE ANALYSIS - Figure 1 Features")
    print("="*60)
    print(f"Peak Viral Load:     {analysis['peak_viral_load']:.2e} PFU/mL")
    print(f"Time of Peak:        {analysis['time_of_peak']:.2f} days")
    print(f"Viral Upslope:       {analysis['viral_upslope']:.2f} d⁻¹ (R²={analysis['upslope_r2']:.3f})")
    print(f"Viral Downslope:     {analysis['viral_downslope']:.2f} d⁻¹ (R²={analysis['downslope_r2']:.3f})")
    print(f"Area Under Curve:    {analysis['auc']:.2e}")
    print(f"Infection Duration:  {analysis['infection_duration']:.2f} days")
    if not np.isnan(analysis['infection_start_time']):
        print(f"  - Start time:      {analysis['infection_start_time']:.2f} days")
        print(f"  - End time:        {analysis['infection_end_time']:.2f} days")
    print("="*60)


    print("Starting enhanced epsilon heat map analysis with viral slopes...")
    print("Parameters:")
    print("- Drug efficacy (ε): 0.01 to 0.99 in steps of 0.01")
    print("- Epsilon range: 10^-5 to 10^1")
    print("- Base value: 0.0")
    print("- Metrics: Peak viral load, Duration, AUC, Time of peak, Viral upslope, Viral downslope")


    # 1. epsilon_1 varied heat maps (epsilon_2 fixed at 0.0)
    print("\n1. Running ε₁ varied heat map analysis (ε₂ fixed at 0.0)...")
    results_eps1 = epsilon_1_varied_heatmap()


    # 2. epsilon_2 varied heat maps (epsilon_1 fixed at 0.0)
    print("\n2. Running ε₂ varied heat map analysis (ε₁ fixed at 0.0)...")
    results_eps2 = epsilon_2_varied_heatmap()


    print("\nEnhanced heat map analysis complete!")
    print("Generated two sets of heat maps with 6 metrics each:")
    print("1. ε₁ varied (ε₂ fixed at 0.0)")
    print("2. ε₂ varied (ε₁ fixed at 0.0)")
    print("Metrics include: Peak viral load, Duration, AUC, Time of peak, Viral upslope, Viral downslope")


    # --- Run heatmap pairs for alpha/10, alpha, and alpha*10 (keeps original alpha run too) ---
    print("\n" + "="*60)
    print("GENERATING HEATMAPS WITH DIFFERENT ALPHA VALUES")
    print("="*60)


    base_alpha = 9e-2


    # Collect results for each alpha factor to enable eps1/eps2 comparisons
    all_results = {}
    for factor in (0.1, 1.0, 10.0):
        a = base_alpha * factor
        print("\n" + "="*50)
        print(f"Running heatmap pair for alpha = {a:.3e} (factor {factor})")
        print("="*50)
        # generate and collect results (plots will still display)
        eps1_results = epsilon_1_varied_heatmap(alpha=a, show_plots=True)
        eps2_results = epsilon_2_varied_heatmap(alpha=a, show_plots=True)
        all_results[factor] = {
            'alpha': a,
            'eps1_results': eps1_results,
            'eps2_results': eps2_results,
        }


    print("\nAll alpha-scaled heatmap sets complete!")
    print("Generated 6 sets of heat maps:")
    print("1. α = 0.009 (α/10)")
    print("2. α = 0.09  (original)")
    print("3. α = 0.9   (α×10)")
    print("Each with ε₁ varied and ε₂ varied (ε₂ and ε₁ fixed at 0.0 respectively)")


    # Compute eps1/eps2 ratios for all metrics and show one example comparison
    try:
        eps_ratios = compute_eps1_over_eps2(all_results)
        # Example: show peak_loads comparison at factor=1.0
        plot_eps1_eps2_comparison(all_results, eps_ratios, factor=1.0, metric='peak_loads', save=False)
        # Ensure we actually produce heatmaps for all metrics and factors (and save PNGs)
        for f in all_results.keys():
            for m in ['peak_loads','durations','aucs','time_peaks','viral_upslopes','viral_downslopes']:
                plot_eps1_eps2_comparison(all_results, eps_ratios, factor=f, metric=m, save=True)
    except Exception as e:
        print(f"Could not compute or plot eps1/eps2 ratios: {e}")


    print("Solving molnupiravir-interferon model with enhanced viral curve analysis...")
    print("Parameters:")
    for key, value in params_base.items():
        print(f"  {key}: {value}")


    # Call the new epsilon vs. alpha and gamma heatmap function
    epsilon_vs_alpha_gamma_heatmaps()
    # Run new peak interferon heatmaps
    peak_interferon_vs_alpha_epsilon_heatmap()
    peak_interferon_vs_gamma_epsilon_heatmap()
    results_eps1, results_eps2 = run_synergy_analysis()
    # Create line graph of peak viral load vs drug efficacy
    print("\nCreating line graph of peak viral load vs drug efficacy...")
    epsilon_values, peak_loads = plot_peak_viral_load_vs_epsilon()
