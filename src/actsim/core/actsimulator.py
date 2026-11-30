import pandas as pd
import numpy as np
import json
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from actsim.utils.utils import timing_decorator
from actstats import actuarial as act
# from functools import cached_property # consider adding cached property

_SUPPORTED_COPULAS = ('gaussian', 'frank', 'gumbel', 'clayton')

# Uniforms are kept strictly inside (0, 1) before inverse-CDF transforms so
# that unbounded severity distributions never return +/- inf.
_U_EPS = 1e-15


def _clip_unit(u):
    return np.clip(u, _U_EPS, 1.0 - _U_EPS)


def _conditional_copula_inverse(copula_type, w, u, param):
    """
    Inverse of the conditional copula distribution h(v | u) = dC(u, v)/du.

    If ``u`` is the frequency uniform of a year and ``w`` is an independent
    Uniform(0, 1) draw, then ``v = h^{-1}(w | u)`` is Uniform(0, 1) and the
    pair (u, v) has the requested copula. Using ``v`` for a claim's severity
    therefore keeps the severity marginal exactly equal to the specified
    severity distribution while imposing the copula between the frequency
    driver and each claim's severity.

    :param copula_type: 'gaussian', 'frank', 'gumbel' or 'clayton'
    :param w: independent uniforms, one per claim
    :param u: frequency uniforms of each claim's year (same shape as w)
    :param param: correlation (gaussian) or theta (archimedean families)
    """
    w = _clip_unit(np.asarray(w, dtype=float))
    u = _clip_unit(np.asarray(u, dtype=float))

    if copula_type == 'gaussian':
        rho = param
        std_normal = act.normal(0, 1)
        z = rho * std_normal.ppf(u) + np.sqrt(1.0 - rho ** 2) * std_normal.ppf(w)
        return _clip_unit(std_normal.cdf(z))

    if copula_type == 'clayton':
        theta = param
        v = ((w ** (-theta / (1.0 + theta)) - 1.0) * u ** (-theta) + 1.0) ** (-1.0 / theta)
        return _clip_unit(v)

    if copula_type == 'frank':
        theta = param
        if theta == 0:
            return w  # independence limit
        v = -np.log1p(w * np.expm1(-theta) / (w + (1.0 - w) * np.exp(-theta * u))) / theta
        return _clip_unit(v)

    if copula_type == 'gumbel':
        theta = param
        if theta == 1:
            return w  # independence
        # h(v | u) has no closed-form inverse; it is increasing in v, so solve
        # h(v | u) = w by vectorised bisection on log h.
        x = -np.log(u)
        log_w = np.log(w)
        lo = np.full_like(w, _U_EPS)
        hi = np.full_like(w, 1.0 - _U_EPS)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            s = x ** theta + (-np.log(mid)) ** theta
            log_h = (-s ** (1.0 / theta) + x + (theta - 1.0) * np.log(x)
                     + (1.0 / theta - 1.0) * np.log(s))
            below = log_h < log_w
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    raise ValueError(
        f"Unsupported copula_type '{copula_type}'. Choose from {_SUPPORTED_COPULAS}."
    )


class StochasticSimulator:
    _available_distributions = {
            'uniform': act.uniform,
            'normal': act.normal,
            'logistic': act.logistic,
            'exponential': act.exponential,
            'gamma': act.gamma,
            'beta': act.beta,
            'pareto': act.pareto,
            'poisson': act.poisson,
            'weibull': act.weibull,
            'lognormal': act.lognormal,
            'negative binomial': act.negative_binomial,
        }
    def __init__(self, freq_dist, freq_params, sev_dist, sev_params,
                 num_sim=10000, keep_all=False, seed=1, correlation=None, copula_type=None, theta = 0):
        """
        Frequency-severity Monte Carlo simulator.

        Dependence between frequency and severity:
          * ``correlation`` only            -> Gaussian copula with that correlation
          * ``copula_type='gaussian'``      -> Gaussian copula, uses ``correlation``
          * ``copula_type`` in {'frank', 'gumbel', 'clayton'}
                                            -> Archimedean copula, uses ``theta``
                                               (``correlation`` is ignored)
          * neither                         -> independent frequency and severity

        ``seed`` may be an int, None, a ``numpy.random.SeedSequence`` or a
        ``numpy.random.Generator``. Every random draw made by this object comes
        from ``self.rng``, so two simulators built with the same integer seed
        produce identical output.
        """
        self.frequency_dist = self._validate_distribution(freq_dist)
        self.frequency_params = freq_params
        self.severity_dist = self._validate_distribution(sev_dist)
        self.severity_params = sev_params
        self.num_simulations = num_sim
        self.seed = seed
        self.correlation = correlation
        self.copula_type = copula_type.lower() if isinstance(copula_type, str) else copula_type
        self.theta = theta
        self._keep_all = keep_all
        self.rng = np.random.default_rng(seed)
        self._results = None
        self._all_simulations_data = None
        self._validate_dependence()

        # Set up logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    @classmethod
    def _validate_distribution(cls, dist_name):
        if dist_name in cls._available_distributions:
            return cls._available_distributions[dist_name]
        raise ValueError(f"Invalid distribution: {dist_name}")

    def _validate_dependence(self):
        if self.copula_type is None:
            if self.correlation is not None and not -1 <= self.correlation <= 1:
                raise ValueError("correlation must lie in [-1, 1].")
            return
        if self.copula_type not in _SUPPORTED_COPULAS:
            raise ValueError(
                f"Unsupported copula_type '{self.copula_type}'. "
                f"Choose from {_SUPPORTED_COPULAS}."
            )
        if self.copula_type == 'gaussian':
            if self.correlation is None:
                raise ValueError("copula_type='gaussian' requires a correlation value.")
            if not -1 <= self.correlation <= 1:
                raise ValueError("correlation must lie in [-1, 1].")
        elif self.copula_type == 'clayton' and not self.theta > 0:
            raise ValueError("Clayton copula requires theta > 0.")
        elif self.copula_type == 'gumbel' and not self.theta >= 1:
            raise ValueError("Gumbel copula requires theta >= 1.")

    def _dependence_spec(self):
        """Return (copula_type, parameter) or None for independence."""
        if self.copula_type is None:
            if self.correlation is None:
                return None
            return 'gaussian', self.correlation
        if self.copula_type == 'gaussian':
            return 'gaussian', self.correlation
        return self.copula_type, self.theta

    def _read_corr_matrix(self, file_path):
        """
        Reads a correlation matrix from a CSV file and converts it into a NumPy array.
        :param file_path: Path to the correlation matrix CSV file
        :return: NumPy correlation matrix
        """
        df = pd.read_csv(file_path, index_col=0)  # Read CSV and set index to first column
        return df.to_numpy()  # Convert DataFrame to NumPy array

    def _read_dist_list(self, file_path):
        """
        Reads a JSON file containing distributions and returns a list of dictionaries.
        :param file_path: Path to the JSON file
        :return: List of distribution dictionaries
        """
        with open(file_path, 'r') as f:
            return json.load(f)

    def _gen_cd_corr_percentile(self, corr_matrix, n):
        self.corr_matrix = corr_matrix
        random_var = []
        C = self.corr_matrix

        # Cholesky decomposition
        L = np.linalg.cholesky(C)

        # Generate uncorrelated standard normal variables
        Z = self.rng.standard_normal((n, self.num_simulations))

        # Introduce correlation
        correlated_normals = L @ Z

        # Create marginal distribution percentiles, currently only the frozen class behave the same as scipy distributions
        for i in range(n):
            random_var.append(_clip_unit(act.normal(0, 1).cdf(correlated_normals[i,:])))

        return random_var

    @timing_decorator
    def gen_multivariate_corr_simulations(self, corr_matrix_file, dist_list_file, gen_marginal=False):
        """
        Generate correlated random variables for multiple distributions using _gen_cd_corr_percentile.
        """
        # Read inputs from files
        corr_matrix = self._read_corr_matrix(corr_matrix_file)
        dist_list = self._read_dist_list(dist_list_file)

        num_lobs = len(dist_list)
        lob_names = [dist["dist_name"] for dist in dist_list]

        # Validate correlation matrix shape
        if corr_matrix.shape != (num_lobs, num_lobs):
            raise ValueError(
                f"Dimension mismatch: correlation matrix shape is {corr_matrix.shape}, "
                f"but {num_lobs} distributions were provided in the LoB file. "
                f"Expected shape: ({num_lobs}, {num_lobs})"
            )

        # Generate correlated percentiles
        correlated_percentiles = self._gen_cd_corr_percentile(corr_matrix, num_lobs)

        # Generate marginal losses for each LoB
        simulation_results = np.zeros((num_lobs, self.num_simulations))

        for i, dist in enumerate(dist_list):
            dist_type = dist["dist_type"].lower()
            params = dist["dist_param"]

            dist = self._validate_distribution(dist_type)
            try:
                # Transform percentiles to target distribution values
                simulation_results[i, :] = dist.ppf(correlated_percentiles[i], *params)
            except Exception as e:
                self.logger.error(f"Error processing {lob_names[i]}: {e}")
                raise

        self._results = np.sum(simulation_results, axis=0)

        if gen_marginal:
            self._all_simulations_data = simulation_results

        return self._results

    @timing_decorator
    def gen_agg_simulations(self):
        """
        Simulate ``num_sim`` years of aggregate losses S = X_1 + ... + X_N.

        Each year i draws a frequency uniform U_i and N_i = F_N^{-1}(U_i). Under
        independence every claim severity is an independent draw from F_X.
        Under dependence each claim j in year i draws V_ij from the conditional
        copula C(. | U_i) and X_ij = F_X^{-1}(V_ij); every V_ij is Uniform(0, 1),
        so the severity marginal is exactly F_X, and (U_i, V_ij) follows the
        chosen copula. Claims in the same year are conditionally independent
        given U_i.

        Returns a NumPy array of annual aggregate losses.
        """
        n_years = self.num_simulations
        freq = self.frequency_dist(*self.frequency_params)
        sev = self.severity_dist(*self.severity_params)
        dependence = self._dependence_spec()

        if dependence is None:
            num_events = np.asarray(freq.rvs(size=n_years, random_state=self.rng))
        else:
            u_freq = _clip_unit(self.rng.uniform(size=n_years))
            num_events = np.asarray(freq.ppf(u_freq))
        num_events = np.maximum(np.nan_to_num(num_events), 0).astype(int)

        total_events = int(num_events.sum())
        year_index = np.repeat(np.arange(n_years), num_events)

        if total_events == 0:
            severities = np.zeros(0)
        elif dependence is None:
            severities = np.asarray(sev.rvs(size=total_events, random_state=self.rng), dtype=float)
        else:
            copula_type, param = dependence
            w = self.rng.uniform(size=total_events)
            v = _conditional_copula_inverse(copula_type, w, u_freq[year_index], param)
            severities = np.asarray(sev.ppf(v), dtype=float)

        results = np.bincount(year_index, weights=severities, minlength=n_years).astype(float)

        if self._keep_all:
            first_event_of_year = np.repeat(np.cumsum(num_events) - num_events, num_events)
            all_simulations_data = {
                'year': year_index + 1,
                'event_id': np.arange(1, total_events + 1),
                'yearly_event_id': np.arange(total_events) - first_event_of_year + 1,
                'amount': severities,
            }
        else:
            all_simulations_data = []

        self._results = results
        self._all_simulations_data = all_simulations_data
        return self._results

    @property
    def results(self):
        """Returns simulation results as a Pandas Series."""
        if self._results is None:
            raise ValueError("Simulation results not found. Please run gen_agg_simulations() first.")
        return pd.Series(self._results)
    
    @property
    def all_simulations(self):
        """Returns simulation results as a Pandas dataframe."""
        if self._all_simulations_data is None:
            raise ValueError("Simulation results not found. Please run gen_agg_simulations() first.")
        return pd.DataFrame(self._all_simulations_data)
    
    def calc_agg_percentile(self, pct = 95):
        if hasattr(self, 'results'):
            return np.percentile(self._results, pct)
        else:
            raise ValueError('simulation results not found')
        
    def plot_distribution(self, bins = None, log_option=False):
        if hasattr(self, 'results'):
            if bins is None:
                bins = int(np.sqrt(len(self._results)))

            plt.hist(self._results, bins=bins, density=True, alpha=0.5, color='g', log=log_option)
            plt.title('Distribution of Simulated Aggregate Losses')
            plt.xlabel('Aggregate Loss')
            plt.ylabel('Density')
            plt.show()
        else:
            raise ValueError('Simulation results not found')
        
    def plot_correlated_variables(self):
        if not hasattr(self, '_all_simulations_data') or self._all_simulations_data is None:
            raise ValueError("Simulation data not found. Please run gen_agg_simulations() with _keep_all=True first.")

        df = self.all_simulations

        # Aggregate severity data by year to get total severity per year
        yearly_severity = df.groupby('year')['amount'].mean().reset_index()

        # Aggregate frequency data by year to get number of events per year
        yearly_frequency = df.groupby('year')['yearly_event_id'].max().reset_index()

        # Merge severity and frequency data
        yearly_data = pd.merge(yearly_frequency, yearly_severity, on='year', how='inner')
        yearly_data.rename(columns={'yearly_event_id': 'event_count', 'amount': 'mean_severity'}, inplace=True)

        # Replace inf with NaN to avoid seaborn/pandas warning
        yearly_data.replace([np.inf, -np.inf], np.nan, inplace=True)
        yearly_data.dropna(subset=['event_count', 'mean_severity'], inplace=True)

        # Plot the correlation between frequency and severity
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=yearly_data, 
                x='event_count', 
                y='mean_severity', 
                alpha=0.6, 
                color='blue', 
                label='Yearly Data')
        try:
            sns.kdeplot(
                data=yearly_data,
                x='event_count',
                y='mean_severity',
                levels=10,
                fill=True,
                alpha=0.2,
                color='red',
                warn_singular=False  # suppress warning for small datasets
            )
        except Exception as e:
            print(f"Warning during KDE plot: {e}")
        # Add labels and title
        plt.title('Correlation Between Frequency and Severity')
        plt.xlabel('Number of Events (Frequency)')
        plt.ylabel('Mean Severity')
        plt.grid(True)

        # Calculate and display the correlation coefficient
        correlation = yearly_data['event_count'].corr(yearly_data['mean_severity'])
        plt.text(0.95, 0.95, f'Correlation: {correlation:.2f}', 
                transform=plt.gca().transAxes, ha='right', va='top', 
                bbox=dict(facecolor='white', alpha=0.8))

        plt.legend()
        plt.show()

    def analyze_results(self, quantiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99], **kwargs):
        """Compute quantiles, OEP, and AEP from simulation results."""
        all_simulations = kwargs.get('all_simulations', None)
        results = all_simulations.groupby('year')['amount'].sum().reset_index()['amount'] if all_simulations is not None else self.results
        
        # Compute Quantile (VaR), TVaR, and OEP (Occurrence Exceedance Probability)
        if self._keep_all:
            if all_simulations is not None:
                df = all_simulations
            else:
                df = self.all_simulations
            simulations_array = df['amount'].values
            quantile_values = {q: np.percentile(simulations_array, q * 100) for q in quantiles}
            tvar_values = {
                q: simulations_array[simulations_array > quantile_values[q]].mean() 
                for q in quantiles
            }            
            max_losses_per_year = np.sort(df.groupby('year')['amount'].max().to_numpy())
            oep_values = {q: max_losses_per_year[int((q) * len(max_losses_per_year))] for q in quantiles}
        else:
            oep_values = None  # OEP cannot be computed without individual event data
        
        # Compute AEP (Aggregate Exceedance Probability)
        aep_values = {q: np.percentile(results, q * 100) for q in quantiles}
        
        return pd.DataFrame({
            'VaR': quantile_values,
            'TVaR': tvar_values,
            'oep': oep_values,
            'aep': aep_values
        }).round(2)
    
    def apply_deductible_and_limit(self, per_occurrence_ded, per_occurrence_limit, agg_ded, agg_limit):
        """Apply per-occurrence and aggregate deductibles and limits to the simulated losses."""
        if not self._keep_all:
            raise ValueError("Simulation must be run with _keep_all=True to calculate gross losses.")
        
        df = self.all_simulations.copy()
        
        # Apply per-occurrence deductible and limit
        df['gross_loss'] = df['amount'].clip(lower=per_occurrence_ded) - per_occurrence_ded
        df['gross_loss'] = df['gross_loss'].clip(upper=per_occurrence_limit)
        
        # Aggregate per-year deductible and limit
        annual_gross = df.groupby('year')['gross_loss'].sum().reset_index()
        annual_gross['gross_loss'] = annual_gross['gross_loss'].clip(lower=agg_ded) - agg_ded
        annual_gross['gross_loss'] = annual_gross['gross_loss'].clip(upper=agg_limit)
        
        return annual_gross
