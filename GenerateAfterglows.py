import numpy as np
import os
import scipy.stats as stats
from VegasAfterglow import ISM, TophatJet, Observer, Radiation, Model
import pandas as pd
import astropy.units as u
import argparse
import extinction

def generate_parameters(df,posterior,rng,ext=False):
    grb_obs = pd.read_csv(os.path.dirname(__file__) + '/data/grb_extinction_measurements.csv')
    grb_obs = grb_obs[~grb_obs['A_V_X_val'].isna() & ~grb_obs['A_V_X_err_plus'].isna() & ~grb_obs['A_V_X_err_minus'].isna()].reset_index(drop=True)
    grb_obs['A_V_X_val'] = grb_obs['A_V_X_val'].astype(float)
    shape, loc, scale = stats.lognorm.fit(grb_obs['A_V_X_val'], floc=0)
    av = stats.lognorm.rvs(s=shape, loc=loc, scale=scale, size=len(df))

    posterior_indices = rng.choice(len(posterior), size=len(df), replace=True)
    posterior_samples = posterior.iloc[posterior_indices].reset_index(drop=True)
    posterior_samples = posterior_samples.assign(
        av=av,
        p_rvs = posterior_samples['p'],
        logepse_rvs = posterior_samples['logepse'],
        logepsB_rvs = [
            rng.uniform(logepsB,1 - logepse) 
            for logepsB, logepse in zip(posterior_samples['logepsB'], posterior_samples['logepse'])
        ]
    )
    return pd.merge(df.reset_index(drop=True), posterior_samples, left_index=True, right_index=True)

def check_detectability(row, limmag, wavel):
    d = {}

    medium = ISM(
        n_ism=10**row.logn0
        )
    rad_fwd = Radiation(
        eps_e=10**row.logepse,
        eps_B=10**row.logepsB,
        p=row.p
        )
    rad_rvs = Radiation(
        eps_e=10**row.logepse_rvs,
        eps_B=10**row.logepsB_rvs,
        p=row.p_rvs
        )
    jet = TophatJet(
        theta_c=10**row.logthc,
        E_iso=row.Eiso*(1-.15)/.15,
        Gamma0=row.Gamma_0, 
        spreading=False,
        duration=10.,
        )
    observer = Observer(
        lumi_dist=row.d_L, 
        z=row.z, 
        theta_obs=0.
        )

    t = np.geomspace(1e-5, 1e0, 20)*(u.day).to(u.s)
    nu =  [wavel.to(u.Hz,equivalencies=u.spectral()).value]*len(t)
    model = Model(
            jet=jet, 
            medium=medium, 
            observer=observer, 
            fwd_rad=rad_fwd,
            rvs_rad=rad_rvs
            ).flux_density(t, nu)
    peak_rvs = np.max(model.rvs.sync)
    peak_fwd = np.max(model.fwd.sync)
    mags = ((model.total/1e-26)*u.mJy).to(u.ABmag).value

    ext_vals = extinction.fm07(
        np.array(
            [wavel.to(u.angstrom).value/(1+row.z)]*len(mags)
            ), row.av, unit="aa"
        )
    mags = np.array([mag + ext for mag, ext in zip(mags, ext_vals)])
    d['detectable'] = mags.min() < limmag
    d['peak_mag'] = mags.min()
    d['peak_time'] = t[np.argmin(mags)]
    d['log(rvs/fwd)'] = np.log10(peak_rvs/peak_fwd)

    return pd.Series(d, dtype=object)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate Synthetic GRBs')
    parser.add_argument('-g', '--grbpopulation',
                        type=str,
                        default='GRB_population.csv',
                        help='GRB population to draw from.')
    parser.add_argument('-p', '--posterior',
                        type=str,
                        help='Posterior file to draw from.')
    parser.add_argument('-s', '--seed',
                        type=int,
                        default=12345,
                        help='Seed for random number generator.')
    parser.add_argument('-l', '--limmag',
                        type=float,
                        default=23.,
                        help='Limiting AB magnitude for afterglow \
                            classification.')
    parser.add_argument('-z', '--zmax',
                        type=float,
                        help='Maximum redshift for GRB selection.')
    parser.add_argument('-o', '--offaxis',
                        action='store_true',
                        help='Whether to generate off-axis afterglows.')
    parser.add_argument('-f', '--filter',
                        type=float,
                        default=473.,
                        help='Central wavelength of filter in nm.')
    parser.add_argument('-n', '--name',
                        type=str,
                        default='test',
                        help='Name of observing programme.')
    parser.add_argument('--clobber', 
                        action='store_true', 
                        help='Clobber existing output file', 
                        default=False)
    
    args = parser.parse_args()
    rng = np.random.default_rng(seed=args.seed)
    limmag = args.limmag
    pop = args.grbpopulation
    out = 'GRB_afterglows_' + args.name + '.csv'
    posterior = pd.read_csv(args.posterior)

    # Generating GRB parameters.
    GRB_population = pd.read_csv(pop) 
    GRB_population = GRB_population.reset_index(names='grb_index')
    if args.offaxis == False:
        GRB_population = GRB_population[
            (GRB_population.thv <= GRB_population.thj) | 
            (np.sin(GRB_population.thv) <= 1./GRB_population.Gamma_0)
            ].reset_index(drop=True)
    if args.zmax is not None:
        GRB_population = GRB_population[GRB_population.z <= args.zmax].reset_index(drop=True)

    print('Generating afterglow parameters for',
          len(GRB_population),'GRB events.')

    GRB_population = generate_parameters(GRB_population,posterior,rng)
    print('done! ... Calculating afterglow detectability...')
    GRB_population = GRB_population.merge(
        GRB_population.apply(
        check_detectability, axis=1, limmag=limmag, wavel=args.filter*u.nm
    ), left_index=True, right_index=True
    )

    if args.clobber or not os.path.exists(out):
        GRB_population.to_csv(out,index=False)
    else:
        GRB_population.to_csv(out, mode='a', header=False, index=False)
