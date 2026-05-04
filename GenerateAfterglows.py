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
        logepsB_rvs = posterior_samples['logepsB'] + posterior_samples['logRb'],
        reverse_shock = True,
    )
    return pd.merge(df.reset_index(drop=True), posterior_samples, left_index=True, right_index=True)

def generate_sgrb_parameters(df,rng):
    return df.assign(
        logn0=rng.uniform(-3, -1., size=len(df)),
        logepse=-1.,
        logepsB=-2.,
        logthc=rng.uniform(np.log10(6.*np.pi/180), np.log10(20.*np.pi/180), size=len(df)),
        p = rng.uniform(2.2, 2.8, size=len(df)),
        logRb=np.nan,
        logduration=np.nan,
        av=0.,
        p_rvs = np.nan,
        logepse_rvs = np.nan,
        logepsB_rvs = np.nan,
        reverse_shock = False,
    )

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
    if row.reverse_shock:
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
        duration=10**row.logduration,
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
            rvs_rad=rad_rvs if row.reverse_shock else None
            ).flux_density(t, nu)
    peak_rvs = np.max(model.rvs.sync) if row.reverse_shock else 0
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

def make_radio_lcs(row, t, nu, thresh=0.):
    medium = ISM(
        n_ism=10**row.logn0
        )
    rad_fwd = Radiation(
        eps_e=10**row.logepse,
        eps_B=10**row.logepsB,
        p=row.p
        )
    if row.reverse_shock:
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
        duration=10**row.logduration,
        )
    observer = Observer(
        lumi_dist=row.d_L, 
        z=row.z, 
        theta_obs=0.
        )
    
    model = Model(
            jet=jet, 
            medium=medium, 
            observer=observer, 
            fwd_rad=rad_fwd,
            rvs_rad=rad_rvs if row.reverse_shock else None
            ).flux_density(t*24*60*60, nu)
    fmjy = model.total / 1e-26
    if fmjy.max() > thresh:
        return pd.DataFrame({
            'grb_index':row.grb_index,
            'freq': nu/1e9,
            'time': t,
            'flux': fmjy,
        })
    else:
        return pd.DataFrame()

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
    parser.add_argument('-r', '--radio_lcs',
                        action='store_true',
                        help='Whether to generate radio light curves.')
    parser.add_argument('--shortgrbs',
                        type=str,
                        default=None,
                        help='Whether to also generate short GRBs.')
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
    if args.shortgrbs is not None:
        GRB_population['population'] = 'long'
    if args.offaxis == False:
        GRB_population = GRB_population[
            (GRB_population.thv <= GRB_population.thj) | 
            (np.sin(GRB_population.thv) <= 1./GRB_population.Gamma_0)
            ].reset_index(drop=True)

    print('Generating afterglow parameters for',
          len(GRB_population),'GRB events.')

    GRB_population = generate_parameters(GRB_population,posterior,rng)

    if args.shortgrbs is not None:
        sgrbs = pd.read_csv(args.shortgrbs)
        sgrbs = sgrbs.reset_index(names='grb_index')
        sgrbs['population'] = 'short'
        sgrbs['grb_index'] += np.max(GRB_population.grb_index) + 1
        print('Generating afterglow parameters for',
              len(sgrbs),'short GRB events.')
        sgrbs = generate_sgrb_parameters(sgrbs,rng)
        GRB_population = pd.concat([GRB_population, sgrbs], ignore_index=True)

    print('done! ... Calculating afterglow detectability...')
    GRB_population = GRB_population.merge(
        GRB_population.apply(
        check_detectability, axis=1, limmag=limmag, wavel=args.filter*u.nm
    ), left_index=True, right_index=True
    )

    if args.clobber or not os.path.exists(out):
        GRB_population.to_csv(out,index=False)
        GRB_population[GRB_population.detectable & (GRB_population['z'] <= args.zmax if args.zmax is not None else True)].to_csv(out.replace('.csv', '_detectable.csv'), index=False)
    else:
        GRB_population.to_csv(out, mode='a', header=False, index=False)
        GRB_population[GRB_population.detectable & (GRB_population['z'] <= args.zmax if args.zmax is not None else True)].to_csv(out.replace('.csv', '_detectable.csv'), mode='a', header=False, index=False)

    if args.radio_lcs:
        print("Generating radio light curves ... this is gonna take a while ...")
        t = np.geomspace(0.1, 1e3, 100)
        nu = np.geomspace(7e8, 2e9, 10)
        t_mesh,nu_mesh = np.meshgrid(t, nu)
        t = t_mesh.flatten()
        sortidx = np.argsort(t)
        t = t[sortidx]
        nu = nu_mesh.flatten()[sortidx]

        radio_lcs = pd.concat(
            GRB_population.apply(
            lambda row: make_radio_lcs(row, t, nu, thresh=6e-3), axis=1
            ).values, ignore_index=True
        )
        radio_lcs.to_parquet(out.replace(".csv","_radiolcs.parquet"),index=False)
