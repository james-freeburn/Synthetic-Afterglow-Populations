import numpy as np
import os
from VegasAfterglow import ISM, TophatJet, Observer, Radiation, Model
import pandas as pd
import astropy.units as u
import argparse
import extinction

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

def make_lightcurve(row, t, nu, thresh=0.):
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
        theta_obs=row.thv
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
                        help='Generate radio light curves (default: optical).')
    parser.add_argument('--frequency',
                        type=float,
                        help='Light-curve frequency in GHz. Defaults to the --filter wavelength for optical curves.')
    parser.add_argument('--tmin',
                        type=float,
                        default=0.1,
                        help='Start time in days.')
    parser.add_argument('--tmax',
                        type=float,
                        default=1e3,
                        help='End time in days.')
    parser.add_argument('--n-times',
                        type=int,
                        default=100,
                        help='Number of logarithmically spaced times.')
    parser.add_argument('--clobber', 
                        action='store_true', 
                        help='Clobber existing output file', 
                        default=False)
    
    args = parser.parse_args()
    limmag = args.limmag
    pop = args.grbpopulation
    out = 'GRB_afterglows_' + args.name + '.csv'

    GRB_population = pd.read_parquet(pop)
    #GRB_population = pd.read_csv(pop)
    # if 'grb_index' not in GRB_population.columns:
    #     GRB_population = GRB_population.reset_index(names='grb_index')
    # if args.offaxis == False:
    #     GRB_population = GRB_population[
    #         (GRB_population.thv <= GRB_population.thj) |
    #         (np.sin(GRB_population.thv) <= 1./GRB_population.Gamma_0)
    #         ].reset_index(drop=True)

    # print('Calculating afterglow detectability for', len(GRB_population), 'GRB events.')
    # GRB_population = GRB_population.merge(
    #     GRB_population.apply(
    #     check_detectability, axis=1, limmag=limmag, wavel=args.filter*u.nm
    # ), left_index=True, right_index=True
    # )

    # if args.clobber or not os.path.exists(out):
    #     GRB_population.to_csv(out,index=False)
    #     GRB_population[GRB_population.detectable & (GRB_population['z'] <= args.zmax if args.zmax is not None else True)].to_csv(out.replace('.csv', '_detectable.csv'), index=False)
    # else:
    #     GRB_population.to_csv(out, mode='a', header=False, index=False)
    #     GRB_population[GRB_population.detectable & (GRB_population['z'] <= args.zmax if args.zmax is not None else True)].to_csv(out.replace('.csv', '_detectable.csv'), mode='a', header=False, index=False)

    if args.tmin <= 0 or args.tmax <= args.tmin or args.n_times < 2:
        parser.error('--tmin and --tmax must satisfy 0 < tmin < tmax, and --n-times must be at least 2')
    if args.frequency is not None and args.frequency <= 0:
        parser.error('--frequency must be greater than zero')

    t = np.geomspace(args.tmin, args.tmax, args.n_times)
    if args.radio_lcs and args.frequency is None:
        print("Generating radio light curves ... this is gonna take a while ...")
        nu = np.geomspace(7e8, 2e9, 10)
        t_mesh, nu_mesh = np.meshgrid(t, nu)
        t = t_mesh.flatten()
        sortidx = np.argsort(t)
        t = t[sortidx]
        nu = nu_mesh.flatten()[sortidx]
    else:
        frequency = args.frequency
        if frequency is None:
            frequency = 299792458.0 / args.filter
        nu = np.full(len(t), frequency * 1e9)

    lcs = pd.concat(
        GRB_population.apply(
            lambda row: make_lightcurve(
                row, t, nu, thresh=6e-3 if args.radio_lcs else 0.
            ), axis=1
        ).values, ignore_index=True
    )
    suffix = '_radiolcs.parquet' if args.radio_lcs else '_lcs.parquet'
    lcs.to_parquet(out.replace('.csv', suffix), index=False)
