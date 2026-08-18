import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

def closed_form_var_cvar(S0, mu, sigma, T, inv):
    m = (mu - 0.5*sigma**2) * T
    s = sigma * np.sqrt(T)

    def var_at(a):
        z = norm.ppf(a)
        Sq = S0 * np.exp(m + s*z)
        pnl_q = (inv/S0)*Sq - inv
        return -pnl_q

    def cvar_at(a):
        z = norm.ppf(a)
        tail_E = S0*np.exp(m + 0.5*s**2) * norm.cdf(z - s) / norm.cdf(z)
        pnl_tail = (inv/S0)*tail_E - inv
        return -pnl_tail

    v95 = var_at(0.05)
    v99 = var_at(0.01)
    c95 = cvar_at(0.05)
    c99 = cvar_at(0.01)
    return v95, v99, c95, c99


def simulate_pnl(S0, mu, sigma, N, T, npaths, inv):
    dt = T/N
    z = np.random.normal(0, 1, size=(N, npaths))
    drift = (mu - 0.5*sigma**2)*dt
    diff = sigma*np.sqrt(dt)*z

    logret = np.vstack([np.zeros((1, npaths)), drift + diff])
    paths = S0*np.exp(np.cumsum(logret, axis=0))
    finalP = paths[-1,:]
    pnl = (inv/S0)*finalP - inv

    return pnl, paths


def compute_var_cvar(pnl):
    v95 = -np.percentile(pnl, 5)
    v99 = -np.percentile(pnl, 1)

    tail95 = []
    tail99 = []
    for p in pnl:
        if p <= -v95:
            tail95.append(p)
        if p <= -v99:
            tail99.append(p)

    c95 = -np.mean(tail95)
    c99 = -np.mean(tail99)
    return v95, v99, c95, c99


def convergence_study(S0, mu, sigma, N, T, inv, sim_runs, n_repeats, verbose=True):
    out = {"v95":[], "v99":[], "c95":[], "c99":[],
           "v95_sd":[], "v99_sd":[], "c95_sd":[], "c99_sd":[]}

    for npaths in sim_runs:
        v95_r, v99_r, c95_r, c99_r = [], [], [], []

        for _ in range(n_repeats):
            pnl, _ = simulate_pnl(S0, mu, sigma, N, T, npaths, inv)
            v95, v99, c95, c99 = compute_var_cvar(pnl)
            v95_r.append(v95); v99_r.append(v99)
            c95_r.append(c95); c99_r.append(c99)

        if verbose:
            print(f"N={npaths}")
            print(f"95% 10-Day VaR:  £{np.mean(v95_r):.2f} ± {np.std(v95_r):.2f}")
            print(f"95% 10-Day CVaR: £{np.mean(c95_r):.2f} ± {np.std(c95_r):.2f}")
            print(f"99% 10-Day VaR:  £{np.mean(v99_r):.2f} ± {np.std(v99_r):.2f}")
            print(f"99% 10-Day CVaR: £{np.mean(c99_r):.2f} ± {np.std(c99_r):.2f}")

        out["v95"].append(np.mean(v95_r))
        out["v99"].append(np.mean(v99_r))
        out["c95"].append(np.mean(c95_r))
        out["c99"].append(np.mean(c99_r))
        out["v95_sd"].append(np.std(v95_r))
        out["v99_sd"].append(np.std(v99_r))
        out["c95_sd"].append(np.std(c95_r))
        out["c99_sd"].append(np.std(c99_r))

    return out


def plot_convergence(sim_runs, res, closed_form=None):
    lines = [("v95","v95_sd","95% VaR","C0"), ("v99","v99_sd","99% VaR","C1"),
             ("c95","c95_sd","95% CVaR","C2"), ("c99","c99_sd","99% CVaR","C3")]

    for mean_k, sd_k, lbl, col in lines:
        plt.errorbar(sim_runs, res[mean_k], yerr=res[sd_k], marker='o', capsize=3, label=lbl, color=col)

    if closed_form is not None:
        cf95, cf99, cfc95, cfc99 = closed_form
        for val, col in zip([cf95, cf99, cfc95, cfc99], ["C0","C1","C2","C3"]):
            plt.axhline(val, color=col, linestyle=':', alpha=0.5, linewidth=1)

    plt.xscale('log')
    plt.xlabel('Number of Simulations')
    plt.ylabel('Risk Measure (£)')
    plt.title('MC Convergence of VaR and CVaR\n(mean ± std over repeats)')
    plt.legend()
    plt.grid()


def plot_sample_paths(paths, N, n_display=100):
    plt.plot(paths[:, :n_display], alpha=0.3)
    plt.xlabel('Trading Day')
    plt.ylabel('Asset Price (£)')
    plt.title(f'{n_display} Sample Paths ({N}-Day Horizon)')


def closed_form_pnl_density(S0, mu, sigma, T, inv, grid):
    m = (mu - 0.5*sigma**2)*T
    s = sigma*np.sqrt(T)

    Sgrid = (grid + inv)*S0/inv
    ok = Sgrid > 0

    dens = np.zeros_like(grid)
    Sv = Sgrid[ok]

    fS = (1/(Sv*s*np.sqrt(2*np.pi))) * np.exp(-(np.log(Sv/S0) - m)**2 / (2*s**2))
    dens[ok] = fS * (S0/inv)

    return dens


def plot_pnl_distribution(pnl, v95, v99, cf_args=None):
    plt.hist(pnl, bins=100, density=True, alpha=0.7, color='skyblue', edgecolor='white', label='Monte Carlo P&L')
    plt.axvline(-v95, color='orange', linestyle='--', label=f'95% VaR: £{v95:.2f}')
    plt.axvline(-v99, color='red', linestyle='--', label=f'99% VaR: £{v99:.2f}')

    if cf_args is not None:
        S0, mu, sigma, T, inv = cf_args
        grid = np.linspace(pnl.min(), pnl.max(), 2000)
        dens = closed_form_pnl_density(S0, mu, sigma, T, inv, grid)
        plt.plot(grid, dens, color='white', linewidth=2, label='Closed-form density')

    plt.xlabel('P&L (£)')
    plt.ylabel('Density')
    plt.title('P&L Distribution & Risk Metrics')
    plt.legend()


def main():
    S0 = 100
    mu = 0.08
    sigma = 0.20
    N = 10
    T = N/252  
    inv = 10_000

    sim_runs = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
    n_repeats = 20

    res = convergence_study(S0, mu, sigma, N, T, inv, sim_runs, n_repeats)

    print(np.round(res["v95"], 2))
    print(np.round(res["v99"], 2))
    print(np.round(res["c95"], 2))
    print(np.round(res["c99"], 2))

    npaths_display = sim_runs[-1]
    pnl, paths = simulate_pnl(S0, mu, sigma, N, T, npaths_display, inv)
    v95, v99, c95, c99 = compute_var_cvar(pnl)
    cf95, cf99, cfc95, cfc99 = closed_form_var_cvar(S0, mu, sigma, T, inv)

    print(f"\nClosed-form (exact GBM) vs Monte Carlo, N = {npaths_display}")
    print(f"{'Metric':<10} {'Closed-form':>12} {'Monte Carlo':>12} {'Abs diff':>10} {'% diff':>8}")

    for lbl, cf, mc in [("VaR_95", cf95, v95), ("VaR_99", cf99, v99),
                        ("CVaR_95", cfc95, c95), ("CVaR_99", cfc99, c99)]:
        diff = mc - cf
        pct = 100*diff/cf
        print(f"{lbl:<10} {cf:>12.2f} {mc:>12.2f} {diff:>10.2f} {pct:>7.2f}%")

    plt.figure(figsize=(15,5))

    plt.subplot(1,3,1)
    plot_sample_paths(paths, N, n_display=100)

    plt.subplot(1,3,2)
    plot_pnl_distribution(pnl, v95, v99, cf_args=(S0, mu, sigma, T, inv))

    plt.subplot(1,3,3)
    plot_convergence(sim_runs, res, closed_form=(cf95, cf99, cfc95, cfc99))

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
