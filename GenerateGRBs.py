import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from scipy.integrate import cumulative_trapezoid,trapezoid
from scipy.interpolate import interp1d
import argparse

class Instrument:
    def __init__(self, name, energy_band):
        self.name = name
        self.energy_band = energy_band

class GRBPopulation:
    def __init__(self, rng, params, n_events, cosmo):
        self.rng = rng
        self.params = params
        self.n_events = n_events
        self.cosmo = cosmo

    def synthesize_population_lgrbs(self):
        redshifts = sample_redshifts(self.rng, self.n_events, **self.params['GRBFR'])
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
        alpha = self.rng.normal(size=self.n_events, **self.params['alpha'])
        beta = self.rng.normal(size=self.n_events, **self.params['beta'])
        thv = np.arccos(self.rng.uniform(0.0, 1.0, self.n_events))

        self.grbs = pd.DataFrame({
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
            'alpha': alpha,
            'beta': beta,
            'thv': thv,
            'on_axis': np.sin(thv) < np.maximum(np.sin(thj), 1/Gamma_0),
        })

    def synthesize_population_sgrbs(self):
        redshifts = sample_redshifts(self.rng, self.n_events, GRBFR=GRBFR_C01)
        Ep = sample_Ep_sgrbs(self.rng, self.n_events)

        Liso = generate_correlated(
            self.rng,
            Ep, 
            K=0.034, 
            S=0.84, 
            Sigma=0.2, 
            X0=670, 
            Y0=1e52
        )

        Eiso = generate_correlated(
            self.rng,
            Ep, 
            K=0.042, 
            S=1.1, 
            Sigma=0.2, 
            X0=670, 
            Y0=1e51
        )
        self.grbs = pd.DataFrame({
            'z': redshifts,
            'd_L': self.cosmo.luminosity_distance(redshifts).to(u.cm),
            'Liso': Liso,
            'Eiso': Eiso,
            'Ep': Ep,
            'Gamma_0': [5e2]*self.n_events,
            'thj': np.random.uniform(3*u.deg.to(u.rad), 6*u.deg.to(u.rad), self.n_events),
            'duration_rest': 2*(Eiso/Liso),
            'duration_obs': (1+redshifts)*2*(Eiso/Liso),
            't90': (1-np.sqrt(0.1))*(1+redshifts)*2*(Eiso/Liso),
            'alpha': [-0.6]*self.n_events,
            'beta': [-2.5]*self.n_events,
            'thv': [0.]*self.n_events,
            'on_axis': [True]*self.n_events,
        })
    
    def simulate_observations(self, instruments):
        onaxis_grbs = self.grbs[self.grbs['on_axis']]
        observables_all = pd.DataFrame()
        for instrument in instruments:
            observables = onaxis_grbs.apply(GRB_observables, axis=1, instrument=instrument)
            observables_all = pd.concat([observables_all, observables], axis=1)
        self.grbs = self.grbs.merge(observables_all, left_index=True, right_index=True, how='left')

def GRBFR_G22(z,p0=79,pz1=3.33,pz2=3.42,pz3=6.21):
    return p0*(1+z)**pz1/(1+((1+z)/pz2)**pz3)

def GRBFR_C01(z,zp=2.3,p1=2.8,p2=3.5):
    return (1+p1*z)/((1+z/zp)**p2)

def sgrb_epdist(Ep, alpha1=0.53, alpha2=4., Epb=1600):
    return np.where(Ep < Epb, (Ep / Epb)**-alpha1, (Ep / Epb)**-alpha2)

def sample_Ep_sgrbs(rng, n_samples):
    Ep_arr = np.geomspace(0.1, 1e5, 100)
    Phi = sgrb_epdist(Ep_arr)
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

def sample_redshifts(rng,n_samples,GRBFR=GRBFR_G22,**kwargs):
    z = np.linspace(0.01, 10.0, 100)

    V = cosmo.comoving_volume(z)
    dVdz = np.gradient(V.value, z)
    dNdz = GRBFR(z,**kwargs) * dVdz / (1 + z)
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

def band(Es,E_p,alpha=-1.,beta=-2.3):
    E_0 = E_p/(alpha+2.)
    return np.array([((E/100.)**alpha)*np.exp(-E/E_0) 
                     if E < (alpha - beta)*E_0 
                     else 
                     (((alpha-beta)*E_0/100.)**(alpha-beta))*
                     (np.exp(beta-alpha)*(E/100.)**beta)
                     for E in Es])

def GRB_observables(GRB, instrument):
    d = {}
    
    Es_rest = np.geomspace(1e0,1e4,int(1e2))
    rest_spectrum = band(Es_rest,GRB.Ep,GRB.alpha,GRB.beta)
    I = trapezoid(Es_rest*rest_spectrum,Es_rest)
    
    P = GRB.Liso / (4. * np.pi * GRB.d_L**2) / I
    F = (1 + GRB.z) * GRB.Eiso / (4. * np.pi * GRB.d_L**2) / I

    Es_obs = np.geomspace(instrument.energy_band[0], instrument.energy_band[1], int(1e2))
    obs_spectrum = band(Es_obs, GRB.Ep/(1+GRB.z), GRB.alpha, GRB.beta)
    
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
                        default='GRB_population.csv',
                        help='Output CSV file name.')
    parser.add_argument('--short', action='store_true',
                        help='Generate short GRBs instead of long GRBs.')
    parser.add_argument('--clobber', action='store_true', 
                        help='Overwrite existing output file if it exists.')
    args = parser.parse_args()

    if not args.clobber:
        import os
        if os.path.exists(args.output):
            print(f"Error: Output file '{args.output}' already exists. Use --clobber to overwrite.")
            exit(1)

    rng = np.random.default_rng(seed=args.seed)
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=2.725)

    params_G22 = {
        'GRBFR': {'p0': 79, 'pz1': 3.33, 'pz2': 3.42, 'pz3': 6.21},
        'Liso': {'alpha1': 0.97, 'alpha2': 2.21, 'Liso0': 10**52.02, 'delta': 0.64, 'Lmin': 10**47},
        'Ep-Liso': {'K': 0.27, 'S': 0.56, 'Sigma': 0.18, 'Y0': 406.7*u.keV, 'X0': 3.38e52*u.erg/u.s},
        'Ep-Eiso': {'K': -0.12, 'S': 0.58, 'Sigma': 0.18, 'Y0': 406.7*u.keV, 'X0': 9.1e52*u.erg},
        'Gamma_0-Eiso': {'K': 2.1, 'S': 0.3, 'Sigma': 0.1, 'Y0': 1., 'X0': 1e52*u.erg},
        'theta_j-Eiso': {'K': 9.65, 'S': -0.203, 'Sigma': 0.1, 'Y0': 1.*u.rad, 'X0': 1*u.erg},
        'f': {'loc': 3., 'scale': 0.23},
        'alpha': {'loc': -1., 'scale': 0.1},
        'beta': {'loc': -2.3, 'scale': 0.1}
    }

    instruments = [
        Instrument('Fermi', (10, 1000)),
        Instrument('Swift', (15, 150)),
        Instrument('BATSE', (20, 2000)),
        Instrument('XTRA', (30, 3000)),
        Instrument('50-300', (50, 300))
    ]

    # Generating GRB parameters.
    print('Generating ',args.nevents,' GRB events.')
    grb_population = GRBPopulation(rng, params_G22, args.nevents, cosmo)
    if args.short == True:
        grb_population.synthesize_population_sgrbs()
    else:
        grb_population.synthesize_population_lgrbs()

    print('Simulating GRB observations for different instruments.')
    grb_population.simulate_observations(instruments)

    grb_population.grbs.to_csv(args.output, index=False)
    print('done!')

