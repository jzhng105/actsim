import pandas as pd
import numpy as np
from typing import Optional
from actsim.core.actsimulator import StochasticSimulator
from actstats import fraction_to_date_full
from actstats import actuarial as act

class ClaimSimulator:
    def __init__(
        self,
        policies_df: pd.DataFrame,
        random_seed: Optional[int] = 42,
        correlation: Optional[float] = None,
        copula_type: Optional[str] = None,
        copula_param: float = 0,
        scale_frequency_by_exposure: bool = False
    ):
        """
        Policy-level synthetic claim simulator.

        :param random_seed: seed for every random draw made by this object
            (claim counts, severities, incurred dates and development noise).
            The global NumPy random state is neither used nor modified.
        :param scale_frequency_by_exposure: if True, each policy's frequency
            parameters are treated as annual and scaled by the policy's exposure
            in years, (end_date - start_date).days / 365.25. Supported for
            'poisson' (lambda scaled) and 'negative binomial' (r scaled).
        """
        self.policies = policies_df.copy()   
        self.keep_all = True     
        self.seed = random_seed
        # One SeedSequence drives everything: this object's own generator and
        # an independent child stream for each policy group simulated.
        self._seed_seq = np.random.SeedSequence(random_seed)
        self.rng = np.random.default_rng(self._seed_seq)
        self.correlation = correlation
        self.copula_type = copula_type
        self.copula_param = copula_param
        self.scale_frequency_by_exposure = scale_frequency_by_exposure
        self.claim_data = None
        self._validate_inputs()

    # ------------------------------------------------------------------ #
    #  Validation & preparation                                            #
    # ------------------------------------------------------------------ #

    def _validate_inputs(self):
        required_columns = {
            'policy_id', 'freq_dist', 'freq_params',
            'sev_dist', 'sev_params', 'start_date', 'end_date'
        }
        missing = required_columns - set(self.policies.columns)
        if missing:
            raise ValueError(f"Missing required policy columns: {missing}")

        if not self.policies['freq_params'].apply(lambda x: isinstance(x, tuple)).all():
            raise ValueError("All freq_params must be tuples (e.g., (λ,))")
        if not self.policies['sev_params'].apply(lambda x: isinstance(x, tuple)).all():
            raise ValueError("All sev_params must be tuples (e.g., (mu, sigma))")

    def _prepare_policy_dates(self) -> None:
        """Parse and validate policy date columns; add convenience columns."""
        self.policies["start_date"] = pd.to_datetime(self.policies["start_date"])
        self.policies["end_date"] = pd.to_datetime(self.policies["end_date"])

        invalid = self.policies[self.policies["end_date"] <= self.policies["start_date"]]
        if not invalid.empty:
            raise ValueError(
                f"end_date must be after start_date for policies: "
                f"{invalid['policy_id'].tolist()}"
            )

        # Fractional exposure within each calendar year [0, 1]
        self.policies["_year_start_frac"] = self.policies["start_date"].apply(
            lambda d: self._date_to_year_fraction(d)
        )
        self.policies["_year_end_frac"] = self.policies["end_date"].apply(
            lambda d: self._date_to_year_fraction(d)
        )
        # Exposure in years (used for frequency scaling)
        self.policies["_exposure_years"] = (
            (self.policies["end_date"] - self.policies["start_date"]).dt.days / 365.25
        )
    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _date_to_year_fraction(d: pd.Timestamp) -> float:
        """Return the fraction of the year elapsed at date d (0 = Jan 1, ~1 = Dec 31)."""
        start_of_year = pd.Timestamp(year=d.year, month=1, day=1)
        start_of_next = pd.Timestamp(year=d.year + 1, month=1, day=1)
        return (d - start_of_year) / (start_of_next - start_of_year)

    @staticmethod
    def _shift_date(date_obj: pd.Timestamp, year_shift: int) -> pd.Timestamp:
        try:
            return date_obj.replace(year=date_obj.year + year_shift)
        except ValueError:  # Feb 29 in non-leap year
            return date_obj.replace(month=2, day=28, year=date_obj.year + year_shift)

    # ------------------------------------------------------------------ #
    #  Simulation: claim counts and severities                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _scale_freq_params(freq_dist, freq_params, exposure):
        """Scale annual frequency parameters to a policy's exposure in years."""
        # Poisson: scale lambda. Negative binomial (r, p): a sum of independent
        # NB(r_k, p) is NB(sum r_k, p), so scaling r scales mean and variance
        # linearly with exposure. Either way the first parameter is scaled.
        if freq_dist in ('poisson', 'negative binomial'):
            return (freq_params[0] * exposure,) + tuple(freq_params[1:])
        raise ValueError(
            f"Exposure scaling is only supported for 'poisson' and "
            f"'negative binomial' frequency, not '{freq_dist}'."
        )

    def group_policies(self, policies=None, freq_params_col='freq_params'):
        policies = self.policies if policies is None else policies
        return policies.groupby(['freq_dist', 'sev_dist', freq_params_col, 'sev_params'], sort=False)

    def simulate_claims(self):
        self._prepare_policy_dates()

        policies = self.policies.copy()
        if self.scale_frequency_by_exposure:
            policies['_effective_freq_params'] = [
                self._scale_freq_params(d, p, e)
                for d, p, e in zip(policies['freq_dist'], policies['freq_params'],
                                   policies['_exposure_years'])
            ]
        else:
            policies['_effective_freq_params'] = policies['freq_params']

        grouped_policies = self.group_policies(policies, '_effective_freq_params')
        # Independent, reproducible random stream for every group
        group_seeds = self._seed_seq.spawn(grouped_policies.ngroups)
        simulated_claims = []

        for group_seed, (group_params, group_df) in zip(group_seeds, grouped_policies):
            freq_dist, sev_dist, freq_params, sev_params = group_params
            group_df = group_df.reset_index(drop=True)
            n_policies = len(group_df)

            simulator = StochasticSimulator(
                freq_dist,
                freq_params,
                sev_dist,
                sev_params,
                n_policies,
                self.keep_all,
                group_seed,
                self.correlation,
                self.copula_type,
                self.copula_param
            )

            simulator.gen_agg_simulations()

            if simulator.all_simulations.empty:
                continue

            group_claims = simulator.all_simulations.copy()

            # 'year' in the simulator output is a 1-based policy index within
            # this group — map it to the actual policy metadata
            policy_index = group_claims["year"] - 1  # 0-based
            group_claims["policy_id"] = group_df.loc[policy_index, "policy_id"].values
            group_claims["start_date"] = group_df.loc[
                policy_index, "start_date"
            ].values
            group_claims["end_date"] = group_df.loc[
                policy_index, "end_date"
            ].values

            simulated_claims.append(group_claims)

        if not simulated_claims:
            self.claim_data = pd.DataFrame(
                columns=[
                    "year", "event_id", "yearly_event_id", "amount",
                    "policy_id", "start_date", "end_date",
                ]
            )
            return

        self.claim_data = pd.concat(simulated_claims, ignore_index=True)

    # ------------------------------------------------------------------ #
    #  Date simulation                                                     #
    # ------------------------------------------------------------------ #

    def simulate_dates_nhpp(
        self, lambda0: float = 10, alpha: float = 0.5, phase: float = 0, T: float = 1
    ) -> None:
        """
        Assign an incurred date to each claim using a Non-Homogeneous Poisson
        Process, constrained to each policy's active window within its year.
        """
        if self.claim_data is None or self.claim_data.empty:
            raise RuntimeError("Call simulate_claims() before simulate_dates_nhpp().")

        nhpp = act.nonhomogeneous_poisson(lambda0, alpha, phase, T).dist

        # One NHPP event time per claim by inverting the normalised cumulative
        # intensity (same as nhpp.rvs(n_events=1)), drawn from self.rng.
        u = self.rng.uniform(size=len(self.claim_data))
        frac = np.interp(u, nhpp.F, nhpp.t_grid)

        policy_start = pd.to_datetime(self.claim_data["start_date"])
        policy_end = pd.to_datetime(self.claim_data["end_date"])
        policy_duration = (policy_end - policy_start).dt.days.to_numpy()
        claim_date = policy_start + pd.to_timedelta(frac * policy_duration, unit="D")

        # Clamp to policy window (defensive)
        self.claim_data["incurred_date"] = claim_date.clip(lower=policy_start, upper=policy_end)
        self.claim_data["incurred_date"] = self.claim_data["incurred_date"].astype(
            "datetime64[s]"
        )
        # Clean up intermediary columns kept only for date simulation
        self.claim_data.drop(
            columns=["start_date", "end_date"], inplace=True, errors="ignore"
        )
        self.claim_data.rename(columns={"amount": "ultimate_loss"}, inplace=True)

    # ------------------------------------------------------------------ #
    #  Claim development (triangle)                                        #
    # ------------------------------------------------------------------ #

    def simulate_claim_development(self, base_LDFs, volatility=0.1, cumulative_factor=1.0):
        development_data = []

        for _, claim in self.claim_data.iterrows():
            ultimate_loss = claim['ultimate_loss']
            incurred_date = pd.to_datetime(claim['incurred_date'])
            accident_year = incurred_date.year

            noise = self.rng.normal(1, volatility, size=len(base_LDFs))
            unique_LDFs = {dev: ldf * z for (dev, ldf), z in zip(base_LDFs.items(), noise)}
            cdf = {}
            cumulative = cumulative_factor
            for dev in sorted(unique_LDFs.keys(), reverse=True):
                cumulative *= unique_LDFs[dev]
                cdf[dev] = cumulative

            for dev_months, cdf_factor in cdf.items():
                reported_loss = ultimate_loss / cdf_factor
                dev_date = incurred_date + pd.DateOffset(months=dev_months)
                development_data.append({
                    'accident_year': accident_year,
                    'incurred_date': claim['incurred_date'],
                    'claim_id': claim['event_id'],
                    'policy_id': claim['policy_id'],
                    'development_month': dev_months,
                    'incurred_loss': reported_loss,
                    'development_date': dev_date
                })

        self.claim_development = pd.DataFrame(development_data)
        self.claim_development = self.claim_development[self.claim_development['accident_year'] < 2200]

    def save_claim_development(self, filepath='examples/reserving_analysis/claim_development_random.csv'):
        self.claim_development.to_csv(filepath, index=False)
