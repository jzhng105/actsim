import pandas as pd
import numpy as np
import json
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from actsim.utils.utils import timing_decorator
from actsim.core.risk_metrics import tvar
from actstats import actuarial as act
# from functools import cached_property # consider adding cached property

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

        self.frequency_dist = self._validate_distribution(freq_dist)
        self.frequency_params = freq_params
        self.severity_dist = self._validate_distribution(sev_dist)
        self.severity_params = sev_params
        self.num_simulations = num_sim
        self.seed = seed
        self.correlation = correlation
        self.copula_type = copula_type
        self.theta = theta
        self._keep_all = keep_all
        self.rng = np.random.default_rng(seed)  # all random draws use this generator

        # Set up logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    @classmethod
    def _validate_distribution(cls, dist_name):
        if dist_name in cls._available_distributions:
            return cls._available_distributions[dist_name]
        raise ValueError(f"Invalid distribution: {dist_name}")
    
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

    def _gen_copula(self, u_freq, num_events_array):
        ### Generate severity uniforms that depend on the frequency uniform of their year.
        ### Each claim draws v from the copula's conditional distribution given u_freq, so v
        ### stays Uniform(0, 1) (severity marginal unchanged) and (u_freq, v) has the copula.
        num_events_array = np.maximum(num_events_array, 0)
        u = np.clip(np.repeat(u_freq, num_events_array), 1e-15, 1 - 1e-15)  # each claim's year uniform
        w = np.clip(self.rng.uniform(size=u.size), 1e-15, 1 - 1e-15)         # each claim's own uniform

        if self.copula_type in (None, 'gaussian'):
            rho = self.correlation
            if rho is None or not -1 < rho < 1:
                raise ValueError("Gaussian dependence requires a correlation in (-1, 1).")
            # Correlation matrix between the year's frequency normal and each claim's severity normal
            C = np.array([[1, rho],
                          [rho, 1]])
            # Cholesky decomposition
            L = np.linalg.cholesky(C)
            # Row 0: the year's normal (repeated per claim); row 1: each claim's own independent normal
            Z = np.vstack([act.normal(0, 1).ppf(u), act.normal(0, 1).ppf(w)])
            # Introduce correlation; row 1 = rho * Z[0] + sqrt(1 - rho^2) * Z[1]
            correlated_normals = L @ Z
            v = act.normal(0, 1).cdf(correlated_normals[1, :])
        elif self.copula_type == 'frank':
            if self.theta == 0:
                raise ValueError("Frank copula requires theta != 0.")
            theta = self.theta
            v = -np.log1p(w * np.expm1(-theta) / (w + (1 - w) * np.exp(-theta * u))) / theta
        elif self.copula_type == 'gumbel':
            # No closed form: solve h(v | u) = w by bisection on log h (h increases in v)
            if self.theta < 1:
                raise ValueError("Gumbel copula requires theta >= 1.")
            theta, x = self.theta, -np.log(u)
            lo, hi = np.zeros_like(w), np.ones_like(w)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                s = x ** theta + (-np.log(mid)) ** theta
                below = (-s ** (1 / theta) + x + (theta - 1) * np.log(x)
                         + (1 / theta - 1) * np.log(s)) < np.log(w)
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            v = 0.5 * (lo + hi)
        elif self.copula_type == 'clayton':
            if self.theta <= 0:
                raise ValueError("Clayton copula requires theta > 0.")
            theta = self.theta
            v = ((w ** (-theta / (1 + theta)) - 1) * u ** (-theta) + 1) ** (-1 / theta)
        else:
            raise ValueError(f"Unsupported copula_type: {self.copula_type}")

        v = np.clip(v, 1e-15, 1 - 1e-15)

        return np.split(v, np.cumsum(num_events_array)[:-1])  # one array of uniforms per year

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
            random_var.append(act.normal(0, 1).cdf(correlated_normals[i,:]))
        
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
        results = []
        all_simulations_data = []  # Store data for the DataFrame
        event_id = 0  # Overall event counter
        freq = self.frequency_dist(*self.frequency_params)  # build distributions once, not once per year
        sev = self.severity_dist(*self.severity_params)

        def simulate_annual_losses(results, i, num_events, severity_samples):
            """ Helper function to record losses for a given year """
            # self.logger.info(f"Simulation {i+1}/{self.num_simulations}")
            nonlocal event_id
            if num_events > 0:
                total_loss = np.sum(severity_samples)
                if self._keep_all:
                    for yearly_event_id, severity in enumerate(severity_samples, start=1):
                        event_id += 1
                        all_simulations_data.append({
                            'year': i + 1,
                            'event_id': event_id,
                            'yearly_event_id': yearly_event_id,
                            'amount': severity
                        })
            else:
                total_loss = 0
            results.append(total_loss)
        
        # If correlation is introduced via copula
        if self.copula_type is not None:
            u_freq = self.rng.uniform(size=self.num_simulations)

            num_events_array = self.frequency_dist.ppf(u_freq, *self.frequency_params).astype(int)
            u_sev = self._gen_copula(u_freq, num_events_array)

            for i in range(self.num_simulations):
                num_events = num_events_array[i]
                severity_samples = (sev.ppf(u_sev[i])
                                    if num_events > 0 else []
                                    )
                simulate_annual_losses(results, i, num_events, severity_samples)

        if self.correlation is not None and self.copula_type is None:
            # Correlation matrix
            C = np.array([[1, self.correlation],
                        [self.correlation, 1]])
            random_var = self._gen_cd_corr_percentile(C, 2)

            freq_random_var, _ = random_var  # one pair per year: only the frequency half is used

            num_events_array = self.frequency_dist.ppf(freq_random_var, *self.frequency_params).astype(int)
            # One severity uniform per claim, correlated with its year's frequency through the same C
            sev_random_var = self._gen_copula(freq_random_var, num_events_array)

            for i in range(self.num_simulations):
            # Get number of events from frequency distribution
                num_events = num_events_array[i]
                severity_samples = (
                    sev.ppf(sev_random_var[i])
                    if num_events > 0 else []
                )
                simulate_annual_losses(results, i, num_events, severity_samples)
        
        # If no correlation is introduced
        if self.correlation is None and self.copula_type is None:

            num_events_array = freq.rvs(size=self.num_simulations, random_state=self.rng)

            for i in range(self.num_simulations):
                # Get number of events from frequency distribution
                num_events = num_events_array[i]
                severity_samples = (sev.rvs(size=num_events, random_state=self.rng)
                        if num_events > 0 else []
                        )
                simulate_annual_losses(results, i, num_events, severity_samples)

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
        """
        Risk metrics of the annual aggregate loss, at each quantile level q:
          VaR  - q-quantile of the annual aggregate loss
          TVaR - average of the worst (1 - q) share of annual aggregate losses
          oep  - q-quantile of the largest single loss in a year; needs event-level
                 data (keep_all=True or all_simulations), otherwise NaN
          aep  - q-quantile of the annual aggregate loss (equal to VaR, as each
                 simulation period is one year)

        all_simulations: optional DataFrame with 'year' and 'amount' columns, e.g.
        losses after deductibles and limits, analysed instead of the simulated losses.
        Years with no losses count as zero.
        """
        all_simulations = kwargs.get('all_simulations', None)
        if all_simulations is not None:
            df = all_simulations
        elif self._keep_all and not isinstance(self._all_simulations_data, np.ndarray):
            df = self.all_simulations  # event-level data from gen_agg_simulations
        else:
            df = None  # no event-level data (keep_all=False, or multivariate simulation)

        if df is not None:
            missing = {'year', 'amount'} - set(df.columns)
            if missing:
                raise ValueError(f"all_simulations is missing columns: {sorted(missing)}")
            # Every simulated year, including years with no losses (counted as zero)
            last_year = max(self.num_simulations, int(df['year'].max()) if len(df) else 0)
            years = pd.RangeIndex(1, last_year + 1)
            results = df.groupby('year')['amount'].sum().reindex(years, fill_value=0).to_numpy()
            max_losses_per_year = df.groupby('year')['amount'].max().reindex(years, fill_value=0).to_numpy()
            oep_values = {q: np.percentile(max_losses_per_year, q * 100) for q in quantiles}
        else:
            results = np.asarray(self.results)
            oep_values = {q: np.nan for q in quantiles}  # OEP cannot be computed without individual event data

        # Compute Quantile (VaR) and TVaR of the annual aggregate loss
        quantile_values = {q: np.percentile(results, q * 100) for q in quantiles}
        tvar_values = {q: tvar(results, q) for q in quantiles}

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
