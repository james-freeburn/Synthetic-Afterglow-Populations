import numpy as np
import json
import os
import scipy.stats as stats
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import interp1d
import argparse
try:
    import yaml
except ImportError:
    yaml = None

def _load_extinction_av(n, rng):
    """Sample host A_V from a lognormal fit to GRB X-ray extinction measurements."""
    grb_obs = pd.read_csv(os.path.dirname(__file__) + '/data/grb_extinction_measurements.csv')
    grb_obs = grb_obs[
        ~grb_obs['A_V_X_val'].isna() &
        ~grb_obs['A_V_X_err_plus'].isna() &
        ~grb_obs['A_V_X_err_minus'].isna()
    ].reset_index(drop=True)
    grb_obs['A_V_X_val'] = grb_obs['A_V_X_val'].astype(float)
    shape, loc, scale = stats.lognorm.fit(grb_obs['A_V_X_val'], floc=0)
    return stats.lognorm.rvs(s=shape, loc=loc, scale=scale, size=n, random_state=rng)


def _load_params_file(path):
    """Load a parameter file, returning a dict (spec) or DataFrame (posterior).

    .json / .yaml / .yml  -> distribution spec dict
    .csv                  -> posterior sample DataFrame
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == '.json':
        with open(path) as f:
            return json.load(f)
    elif ext in ('.yaml', '.yml'):
        if yaml is None:
            raise ImportError("PyYAML is required for .yaml files: pip install pyyaml")
        with open(path) as f:
            return yaml.safe_load(f)
    else:
        return pd.read_csv(path)


def _parse_lgrb_pop_params(raw):
    """Attach astropy units to correlation parameter dicts loaded from YAML/JSON.

    YAML stores plain numbers; this function re-attaches the units that
    generate_correlated and synthesize_population_lgrbs expect.
    """
    import copy
    p = copy.deepcopy(raw)
    p['Ep-Liso']['X0']      = p['Ep-Liso']['X0']      * u.erg / u.s
    p['Ep-Liso']['Y0']      = p['Ep-Liso']['Y0']      * u.keV
    p['Ep-Eiso']['X0']      = p['Ep-Eiso']['X0']      * u.erg
    p['Ep-Eiso']['Y0']      = p['Ep-Eiso']['Y0']      * u.keV
    p['Gamma_0-Eiso']['X0'] = p['Gamma_0-Eiso']['X0'] * u.erg
    p['theta_j-Eiso']['X0'] = p['theta_j-Eiso']['X0'] * u.erg
    p['theta_j-Eiso']['Y0'] = p['theta_j-Eiso']['Y0'] * u.rad
    return p

def parse_sgrb_pop_params(raw):
    """Attach astropy units to correlation parameter dicts loaded from YAML/JSON.

    YAML stores plain numbers; this function re-attaches the units that
    generate_correlated and synthesize_population_sgrbs expect.
    """
    import copy
    p = copy.deepcopy(raw)
    p['Ep-Liso']['X0']      = p['Ep-Liso']['X0']      * u.erg / u.s
    p['Ep-Liso']['Y0']      = p['Ep-Liso']['Y0']      * u.keV
    p['Ep-Eiso']['X0']      = p['Ep-Eiso']['X0']      * u.erg
    p['Ep-Eiso']['Y0']      = p['Ep-Eiso']['Y0']      * u.keV
    return p


def _sample_from_spec(spec, n, rng):
    """Draw n samples from a distribution spec dict.

    Each key is a parameter name; the value is a dict with at minimum
    a 'distribution' key. Supported distributions:

      uniform    : lower, upper
      fixed      : value  (null -> NaN)
      normal     : mean, std
      lognorm    : shape, scale  (loc fixed at 0)
      lognorm_fit: no keys - fits lognormal to the bundled GRB extinction data
    """
    samples = {}
    for param, opts in spec.items():
        dist = opts['distribution'].lower().strip()
        if dist == 'uniform':
            samples[param] = rng.uniform(opts['lower'], opts['upper'], size=n)
        elif dist == 'fixed':
            val = opts.get('value')
            if val is None:
                val = np.nan
            samples[param] = [val] * n
        elif dist == 'normal':
            samples[param] = rng.normal(opts['mean'], opts['std'], size=n)
        elif dist == 'lognorm':
            samples[param] = stats.lognorm.rvs(
                s=opts['shape'], loc=0., scale=opts['scale'],
                size=n, random_state=rng
            )
        elif dist == 'lognorm_fit':
            samples[param] = _load_extinction_av(n, rng)
        else:
            raise ValueError(f"Unknown distribution '{dist}' for parameter '{param}'")
    return pd.DataFrame(samples)


def generate_parameters(df, ag_params, rng, kn_params = None):
    """Merge afterglow microphysics parameters into a GRB population DataFrame.

    Parameters
    ----------
    df : DataFrame
        GRB population (one row per event).
    ag_params : dict or DataFrame
        dict  -> distribution spec (JSON/YAML); sampled independently per event.
        DataFrame -> posterior samples; drawn with replacement.
    rng : numpy.random.Generator
    kn_params : dict or DataFrame, optional
        Kilonova parameters (not used in this function).
    """
    n = len(df)
    if isinstance(ag_params, dict):
        samples = _sample_from_spec(ag_params, n, rng)
        has_rs = 'logRb' in samples.columns and not pd.isna(samples['logRb']).all()
        if has_rs:
            samples['p_rvs'] = samples['p']
            samples['logepse_rvs'] = samples['logepse']
            samples['logepsB_rvs'] = samples['logepsB'] + samples['logRb']
            samples['reverse_shock'] = True
        else:
            if 'logRb' not in samples.columns:
                samples['logRb'] = np.nan
            samples['p_rvs'] = np.nan
            samples['logepse_rvs'] = np.nan
            samples['logepsB_rvs'] = np.nan
            samples['reverse_shock'] = False
    else:
        # Posterior samples mode
        idx = rng.choice(len(ag_params), size=n, replace=True)
        samples = ag_params.iloc[idx].reset_index(drop=True)
        samples = samples.assign(
            av=_load_extinction_av(n, rng),
            p_rvs=samples['p'],
            logepse_rvs=samples['logepse'],
            logepsB_rvs=samples['logepsB'] + samples['logRb'],
            reverse_shock=True,
        )
    
    if isinstance(kn_params, dict):
        kn_samples = _sample_from_spec(kn_params, n, rng)
        samples = pd.concat([samples, kn_samples], axis=1)

    return pd.merge(df.reset_index(drop=True), samples, left_index=True, right_index=True)


class Instrument:
    def __init__(self, name, energy_band):
        self.name = name
        self.energy_band = energy_band

class GRBPopulation:
    def __init__(self, rng, params, n_events, cosmo, sgrb_params=None):
        self.rng = rng
        self.params = params
        self.sgrb_params = sgrb_params or {}
        self.n_events = n_events
        self.cosmo = cosmo
        self.grbs = pd.DataFrame()

    def synthesize_population_lgrbs(self):
        redshifts = sample_redshifts(self.rng, self.n_events, self.cosmo, **self.params['GRBFR'])
        Liso = 10**sample_Liso(self.rng, redshifts, **self.params['Liso'])*u.erg/u.s
        Ep = generate_correlated(
            self.rng,
            Liso, 
            **self.params['Ep-Liso']
        )
        Eiso = generate_correlated(
            self.rng,
            Ep, 
            K=-self.params['Ep-Eiso']['K']/self.params['Ep-Eiso']['S'], 
            S=(1/self.params['Ep-Eiso']['S']), 
            Sigma=self.params['Ep-Eiso']['Sigma']/self.params['Ep-Eiso']['S'], 
            X0=self.params['Ep-Eiso']['Y0'], 
            Y0=self.params['Ep-Eiso']['X0']
        )
        Gamma_0 = generate_correlated(
            self.rng,
            Eiso, 
            **self.params['Gamma_0-Eiso'] 
        )
        thj = generate_correlated(
            self.rng,
            Eiso, 
            **self.params['theta_j-Eiso']
        )

        f = self.rng.normal(size=self.n_events, **self.params['f'])
        prompt_alpha = self.rng.normal(size=self.n_events, **self.params['prompt_alpha'])
        prompt_beta = self.rng.normal(size=self.n_events, **self.params['prompt_beta'])
        thv = np.arccos(self.rng.uniform(0.0, 1.0, self.n_events))
        
        self.grbs = pd.concat(
            [self.grbs,pd.DataFrame({
                'type': ['long']*self.n_events,
                'z': redshifts,
                'd_L': self.cosmo.luminosity_distance(redshifts).to(u.cm),
                'Liso': Liso,
                'Eiso': Eiso,
                'Ep': Ep,
                'Gamma_0': Gamma_0,
                'thj': thj,
                'duration_rest': f*(Eiso/Liso),
                'duration_obs': (1+redshifts)*f*(Eiso/Liso),
                't90': (1-np.sqrt(0.1))*(1+redshifts)*f*(Eiso/Liso),
                'prompt_alpha': prompt_alpha,
                'prompt_beta': prompt_beta,
                'thv': thv,
                'on_axis': np.sin(thv) < np.maximum(np.sin(thj), 1/Gamma_0),
                })],ignore_index=True)

    def synthesize_population_sgrbs(self):
        p = self.sgrb_params
        redshifts = sample_redshifts(
            self.rng, self.n_events, self.cosmo, GRBFR=GRBFR_C01, **p['GRBFR']
        )
        Ep = sample_Ep_sgrbs(self.rng, self.n_events, **p['Ep'])
        Liso = generate_correlated(
            self.rng,
            Ep*u.keV, 
            K=-p['Ep-Liso']['K']/p['Ep-Liso']['S'], 
            S=(1/p['Ep-Liso']['S']), 
            Sigma=p['Ep-Liso']['Sigma']/p['Ep-Liso']['S'], 
            X0=p['Ep-Liso']['Y0'], 
            Y0=p['Ep-Liso']['X0']
        )
        Eiso = generate_correlated(
            self.rng,
            Ep*u.keV, 
            K=-p['Ep-Eiso']['K']/p['Ep-Eiso']['S'], 
            S=(1/p['Ep-Eiso']['S']), 
            Sigma=p['Ep-Eiso']['Sigma']/p['Ep-Eiso']['S'], 
            X0=p['Ep-Eiso']['Y0'], 
            Y0=p['Ep-Eiso']['X0']
        )

        thv = np.arccos(self.rng.uniform(0.0, 1.0, self.n_events))
        Gamma_0 = p['Gamma_0'] * np.ones(self.n_events)
        thj = self.rng.uniform(
            p['thj_min_deg'] * u.deg.to(u.rad),
            p['thj_max_deg'] * u.deg.to(u.rad),
            self.n_events,
        )
        f = p['duration_factor']

        self.grbs = pd.concat([self.grbs, pd.DataFrame({
            'type': ['short'] * self.n_events,
            'z': redshifts,
            'd_L': self.cosmo.luminosity_distance(redshifts).to(u.cm),
            'Liso': Liso,
            'Eiso': Eiso,
            'Ep': Ep,
            'Gamma_0': Gamma_0,
            'thj': thj,
            'duration_rest': f * (Eiso / Liso),
            'duration_obs': (1 + redshifts) * f * (Eiso / Liso),
            't90': (1 - np.sqrt(0.1)) * (1 + redshifts) * f * (Eiso / Liso),
            'prompt_alpha': [p['prompt_alpha']] * self.n_events,
            'prompt_beta': [p['prompt_beta']] * self.n_events,
            'thv': thv,
            'on_axis': np.sin(thv) < np.maximum(np.sin(thj), 1 / Gamma_0),
        })], ignore_index=True)

    def simulate_observations(self, instruments):
        observables_all = pd.DataFrame()
        for instrument in instruments:
            observables = self.grbs.apply(GRB_observables, axis=1, instrument=instrument)
            observables_all = pd.concat([observables_all, observables], axis=1)
        self.grbs = self.grbs.merge(observables_all, left_index=True, right_index=True, how='left')

def GRBFR_G22(z,p0=79,pz1=3.33,pz2=3.42,pz3=6.21):
    return p0*(1+z)**pz1/(1+((1+z)/pz2)**pz3)

def GRBFR_C01(z,zp=2.3,p1=2.8,p2=3.5):
    return (1+p1*z)/(1+(z/zp)**p2)

def sgrb_epdist(Ep, alpha1=0.53, alpha2=4., Epb=1600):
    return np.where(Ep < Epb, (Ep / Epb)**-alpha1, (Ep / Epb)**-alpha2)

def sample_Ep_sgrbs(rng, n_samples, alpha1=0.53, alpha2=4., Epb=1600):
    Ep_arr = np.geomspace(0.1, 1e5, 100)
    Phi = sgrb_epdist(Ep_arr, alpha1=alpha1, alpha2=alpha2, Epb=Epb)
    CDF = cumulative_trapezoid(Phi, Ep_arr, initial=0)
    CDF/= CDF[-1]

    inv_cdf = interp1d(
        CDF,
        Ep_arr,
        bounds_error=False,
    )

    # Draw samples
    u = rng.uniform(size=n_samples)
    return inv_cdf(u)

def sample_redshifts(rng, n_samples, cosmo, GRBFR=GRBFR_G22, **kwargs):
    z = np.linspace(0.01, 10.0, 100)

    V = cosmo.comoving_volume(z)
    dVdz = np.gradient(V.value, z)
    dNdz = GRBFR(z,**kwargs) * dVdz #/ (1 + z)
    pdf_z = dNdz / trapezoid(dNdz, z)

    CDF = cumulative_trapezoid(pdf_z, z, initial=0)
    CDF /= CDF[-1]

    u = rng.uniform(size=n_samples)
    return np.interp(u, CDF, z)
    
def LF(Liso_arr,z,alpha1=0.97,alpha2=2.21,Liso0=10**52.02,delta=0.64, Lmin=10**47):
    Lb = Liso0*(1+z)**delta

    I1 = (Lb**alpha1)*(Lb**(1 - alpha1) - Lmin**(1 - alpha1)) / (1 - alpha1)
    I2 = (Lb**alpha2)*Lb**(1 - alpha2) / (alpha2 - 1)

    norm = 1.0 / (I1 + I2)

    return norm*np.array([(Liso/Lb)**(-alpha1) if Liso <= Lb else (Liso/Lb)**(-alpha2)
                     for Liso in Liso_arr])

def sample_Liso(rng, z, **kwargs):
    Liso_arr = np.linspace(47, 54, 100)
    Liso = np.zeros(len(z))
    for i, redshift in enumerate(z):
        Phi = LF(10**Liso_arr, redshift, **kwargs)
        CDF = cumulative_trapezoid(Phi, 10**Liso_arr, initial=0)
        CDF/= CDF[-1]

        inv_cdf = interp1d(
            CDF,
            10**Liso_arr,
            bounds_error=False,
            fill_value=(10**Liso_arr[0], 10**Liso_arr[-1])
        )

        # Draw samples
        u = rng.uniform()
        Liso[i] = np.log10(inv_cdf(u))
    return Liso

def generate_correlated(rng, X, K, S, Sigma, Y0, X0):
    mu_arr = K + S*np.log10(X/X0)
    return Y0*10**np.array([rng.normal(mu, Sigma) for mu in mu_arr])

def band(Es, E_p, prompt_alpha=-1., prompt_beta=-2.3):
    E_0 = E_p / (prompt_alpha + 2.)
    return np.array([((E/100.)**prompt_alpha)*np.exp(-E/E_0)
                     if E < (prompt_alpha - prompt_beta)*E_0
                     else
                     (((prompt_alpha-prompt_beta)*E_0/100.)**(prompt_alpha-prompt_beta))*
                     (np.exp(prompt_beta-prompt_alpha)*(E/100.)**prompt_beta)
                     for E in Es])

def GRB_observables(GRB, instrument):
    d = {}
    
    Es_rest = np.geomspace(1e0,1e4,int(1e2))
    rest_spectrum = band(Es_rest, GRB.Ep, GRB.prompt_alpha, GRB.prompt_beta)
    I = trapezoid(Es_rest*rest_spectrum, Es_rest)
    
    P = GRB.Liso / (4. * np.pi * GRB.d_L**2) / I
    F = (1 + GRB.z) * GRB.Eiso / (4. * np.pi * GRB.d_L**2) / I

    Es_obs = np.geomspace(instrument.energy_band[0], instrument.energy_band[1], int(1e2))
    obs_spectrum = band(Es_obs, GRB.Ep/(1+GRB.z), GRB.prompt_alpha, GRB.prompt_beta)
    
    photons = trapezoid(obs_spectrum, Es_obs)
    energy = trapezoid(Es_obs * obs_spectrum, Es_obs)
    
    d[f'{instrument.name}_fluence'] = F * energy
    d[f'{instrument.name}_flux'] = P * energy
    d[f'{instrument.name}_photon_flux'] = P * u.erg.to(u.keV) * photons * (1+GRB.z)

    return pd.Series(d, dtype=object)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate Synthetic GRBs')
    parser.add_argument('-n', '--nevents',
                        type=int,
                        default=10000,
                        help='Number of GRBs to simulate.')
    parser.add_argument('-s', '--seed',
                        type=int,
                        default=12345,
                        help='Random seed for reproducibility.')
    parser.add_argument('--output',
                        type=str,
                        default='GRB_population',
                        help='Output Parquet file name.')
    parser.add_argument('--population', type=str, choices=['long', 'short', 'both'], default='long',
                        help='Specify the GRB population to generate.')
    parser.add_argument('--lgrb-params',
                        type=str,
                        default=None,
                        help='Afterglow parameter file for long GRBs. Accepts a JSON/YAML '
                             'distribution spec or a CSV of posterior samples. '
                             'Required when generating long GRBs.')
    parser.add_argument('--sgrb-params',
                        type=str,
                        default=None,
                        help='Afterglow parameter file for short GRBs. Accepts a JSON/YAML '
                             'distribution spec or a CSV of posterior samples. '
                             'Defaults to data/sgrb_params_default.yaml.')
    parser.add_argument('--kilonova-params',
                        type=str,
                        default=None,
                        help='YAML file of kilonova model parameters. Values are stamped as '
                             'kn_<key> columns onto short GRBs; long GRBs receive NaN. '
                             'Defaults to data/kilonova_params_default.yaml.')
    parser.add_argument('--lgrb-pop-params',
                        type=str,
                        default=None,
                        help='YAML/JSON file of long GRB population parameters. '
                             'Defaults to data/lgrb_pop_params_default.yaml.')
    parser.add_argument('--sgrb-pop-params',
                        type=str,
                        default=None,
                        help='YAML/JSON file of short GRB population parameters. '
                             'Defaults to data/sgrb_pop_params_default.yaml.')
    parser.add_argument('--clobber', action='store_true',
                        help='Overwrite existing output file if it exists.')
    args = parser.parse_args()

    if not args.clobber and os.path.exists(args.output + '.parquet'):
        print(f"Error: Output file '{args.output}.parquet' already exists. Use --clobber to overwrite.")
        exit(1)

    rng = np.random.default_rng(seed=args.seed)
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=2.725)

    _data = os.path.join(os.path.dirname(__file__), 'data')
    lgrb_pop = _parse_lgrb_pop_params(
        _load_params_file(args.lgrb_pop_params or os.path.join(_data, 'lgrb_pop_params_default.yaml'))
    )
    sgrb_pop = parse_sgrb_pop_params(
        _load_params_file(
            args.sgrb_pop_params or os.path.join(_data, 'sgrb_pop_params_default.yaml')
        )
    )

    instruments = [
        Instrument('10-1000', (10, 1000)),
        Instrument('15-150', (15, 150)),
        Instrument('50-300', (50, 300))
    ]

    # Synthesize GRB population
    print('Generating', args.nevents, 'GRB events.')
    grb_population = GRBPopulation(rng, lgrb_pop, args.nevents, cosmo, sgrb_params=sgrb_pop)
    if args.population in ('short', 'both'):
        grb_population.synthesize_population_sgrbs()
    if args.population in ('long', 'both'):
        grb_population.synthesize_population_lgrbs()

    print('Simulating GRB observations for different instruments.')
    grb_population.simulate_observations(instruments)

    kn_path = args.kilonova_params or os.path.join(
        os.path.dirname(__file__), 'data', 'kilonova_params_default.yaml'
    )
    kn_params = _load_params_file(kn_path)

    # Assign afterglow microphysics parameters per population
    lgrb_mask = grb_population.grbs['type'] == 'long'
    sgrb_mask = grb_population.grbs['type'] == 'short'
    parts = []
    if lgrb_mask.any():
        lgrb_path = args.lgrb_params or os.path.join(
            os.path.dirname(__file__), 'data', 'lgrb_params_default.csv'
        )
        lgrb_df = generate_parameters(
            grb_population.grbs[lgrb_mask], _load_params_file(lgrb_path), rng
        )
        for key in kn_params:
            lgrb_df[key] = np.nan
        parts.append(lgrb_df)
    if sgrb_mask.any():
        sgrb_path = args.sgrb_params or os.path.join(
            os.path.dirname(__file__), 'data', 'sgrb_params_default.yaml'
        )
        sgrb_df = generate_parameters(
            grb_population.grbs[sgrb_mask], _load_params_file(sgrb_path), rng, 
            kn_params=_load_params_file(kn_path) if kn_params is not None else None
        )
        parts.append(sgrb_df)
    grb_population.grbs = pd.concat(parts, ignore_index=True)
    grb_population.grbs.insert(0, 'grb_index', range(len(grb_population.grbs)))

    grb_population.grbs.to_parquet(args.output + '.parquet', index=False)
    print('done!')

