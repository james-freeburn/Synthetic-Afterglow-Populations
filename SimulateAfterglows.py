import pandas as pd
import os
import redback
from redback.simulate_transients import SimulateOpticalTransient
from scipy.stats import skewnorm
import numpy as np
import matplotlib.pyplot as plt
import argparse
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_sun, get_body
import astropy.units as u
import afterglowpy as grb
from astropy.cosmology import FlatLambdaCDM
from dustmaps.sfd import SFDQuery
import json

def get_airmass(coords,altaz_frame):
    target_altaz = coords.transform_to(altaz_frame)
    airmass = target_altaz.secz.value
    return airmass

def generate_pointings(t0,ra,dec,pointing_dbs_existing,surveys):
    pointing_dbs = {}
    for survey in surveys:
        if pointing_dbs_existing[survey] is not None:
            print(f"Using existing pointing database for {survey}.")
            pointing_dbs[survey] = pointing_dbs_existing[survey]
            continue

        if survey == 'ztf':
            filters = {'ztfg': 20.8, 'ztfr': 20.6, 'ztfi': 20.}
            cadence = 1.
            mjd_offset = 0.333
            location = 'palomar'
        elif survey == 'ls4':
            filters = {'lsstg': 21.5, 'lssti': 20.9, 'lsstz': 20.3}
            cadence = 3.
            mjd_offset = 0.125
            location = 'lasilla'
        elif survey == 'model_survey':
            filters = {'lsstu': 30., 'lsstg': 30., 'lsstr': 30.,
                       'lssti': 30.,'lsstz': 30., 'lssty': 30.}
            cadence = 0.1
            mjd_offset = 0.0
            location = 'ctio'
        
        num_obs = {f: int(30/cadence) for f in filters}
        average_cadence = {f: cadence for f in filters}
        cadence_scatter = {f: 0.001 for f in filters}

        pointings = redback.simulate_transients.make_pointing_table_from_average_cadence(
            ra=ra, dec=dec, num_obs=num_obs, average_cadence=average_cadence,
            cadence_scatter=cadence_scatter, limiting_magnitudes=filters, 
            initMJD=np.round(t0) + mjd_offset - 5 + np.random.uniform(-0.25,0.25)
            )
        
        if survey != 'model_survey':
            t = Time(pointings['expMJD'].values, format='mjd')
            altaz_frame = AltAz(obstime=t, location=EarthLocation.of_site(location))
            pointings['airmass'] = get_airmass(SkyCoord(ra*u.deg, dec*u.deg), altaz_frame)
            pointings = pointings[(pointings['airmass']<3.0) & (pointings['airmass']>1.0)]

            if len(pointings) == 0:
                pointing_dbs[survey] = None
                continue

            for filter in filters.keys():
                generator = skewnorm.rvs(
                    a=-8, loc=filters[filter], scale=0.5, 
                    size=len(pointings[pointings['filter']==filter]))
                pointings.loc[pointings['filter']==filter, 'fiveSigmaDepth'] = generator

            unique_nights = pointings['expMJD'].unique()

            for night in unique_nights:
                if np.random.random() < 0.2:
                    pointings = pointings[pointings['expMJD'] != night]

        pointing_dbs[survey] = pointings.reset_index(drop=True)

    return pointing_dbs

def plot_lightcurve(ztf, lsst, ls4, argus):
    plt.rcParams['font.family'] = 'DeJavu Serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['text.usetex'] = False
    plt.rcParams["font.size"] = "30"
    fontsize = int(plt.rcParams["font.size"])

    # Create a dictionary for filter colors
    filter_colors = {
        'desg': 'dodgerblue',
        'desr': 'orangered',
        'lsstu': 'mediumpurple',
        'lsstg': 'dodgerblue', 
        'lsstr': 'mediumseagreen',
        'lssti': 'goldenrod',
        'lsstz': 'orangered',
        'lssty': 'maroon',
        'ztfg': 'dodgerblue',
        'ztfr': 'mediumseagreen', 
        'ztfi': 'goldenrod'
    }
    fig, ax = plt.subplots(figsize=(10,8))
    fontsize=25
    if ztf is not None:
        for filter in ['ztfg','ztfr','ztfi']:
            obs = ztf.observations[(ztf.observations['detected']>0.5) & 
                                   (ztf.observations['band']==filter) & 
                                   (ztf.observations['time (days)']>0)]
            ax.errorbar(obs['time (days)'], 
                        obs['magnitude'], 
                        yerr=obs['e_magnitude'], 
                        label='ZTF ' + filter[-1],
                        color=filter_colors[filter],
                        marker='o',
                        linestyle='',
                        markersize=10, alpha=0.7,markeredgecolor='black', markeredgewidth=1.5, elinewidth=1, capsize=3)
            
            # Add upper limits for non-detections
            non_det = ztf.observations[(ztf.observations['band']==filter) & 
                                       ((ztf.observations['detected']<=0.5) | 
                                       (ztf.observations['time (days)']>0))]
            ax.scatter(non_det['time (days)'], 
                    non_det['limiting_magnitude'], 
                    color=filter_colors[filter],
                    marker='v',
                    s=50, alpha=0.5)
    if lsst is not None:
        for filter in ['lsstu', 'lsstg','lsstr','lssti','lsstz','lssty']:
            obs = lsst.observations[(lsst.observations['detected']>0.5) & 
                                    (lsst.observations['band']==filter) & 
                                    (lsst.observations['time (days)']>0)]
            if len(obs)==0:
                continue
            ax.errorbar(obs['time (days)'], 
                        obs['magnitude'], 
                        yerr=obs['e_magnitude'],
                        linestyle='', 
                        label='LSST ' + filter[-1],
                        color=filter_colors[filter],
                        marker='D',
                        markersize=10, alpha=0.7,markeredgecolor='black', markeredgewidth=1.5, elinewidth=1, capsize=3)
            
            # Add upper limits for non-detections
            non_det = lsst.observations[(lsst.observations['band']==filter) & 
                                       ((lsst.observations['detected']<=0.5) | 
                                       (lsst.observations['time (days)']>0))]
            ax.scatter(non_det['time (days)'], 
                    non_det['limiting_magnitude'], 
                    color=filter_colors[filter],
                    marker='v',
                    s=50, alpha=0.5)
    
    if ls4 is not None:
        for filter in ['lsstg','lssti','lsstz']:
            obs = ls4.observations[(ls4.observations['detected']>0.5) & 
                                   (ls4.observations['band']==filter) & 
                                   (ls4.observations['time (days)']>0)]
            ax.errorbar(obs['time (days)'], 
                        obs['magnitude'], 
                        yerr=obs['e_magnitude'],
                        linestyle='', 
                        label='LS4 ' + filter[-1],
                        color=filter_colors[filter],
                        marker='s',
                        markersize=10, alpha=0.7,markeredgecolor='black', markeredgewidth=1.5, elinewidth=1, capsize=3)
            
            # Add upper limits for non-detections
            non_det = ls4.observations[(ls4.observations['band']==filter) & 
                                       ((ls4.observations['detected']<=0.5) | 
                                       (ls4.observations['time (days)']<0))]
            ax.scatter(non_det['time (days)'], 
                    non_det['limiting_magnitude'], 
                    color=filter_colors[filter],
                    marker='v',
                    s=50, alpha=0.5)
            
    if argus is not None:
        for filter in ['desg','desr']:
            obs = argus.observations[(argus.observations['detected']>0.5) & 
                                    (argus.observations['e_magnitude']<0.3) &
                                    (argus.observations['band']==filter) &
                                    (argus.observations['time (days)']>0)]
            ax.errorbar(obs['time (days)'], obs['magnitude'], 
                    yerr=obs['e_magnitude'],
                    label='Argus ' + filter[-1], color=filter_colors[filter], marker='o', 
                    markersize=5, alpha=0.5, markeredgecolor='black', 
                    markeredgewidth=1.5, elinewidth=1, linestyle='')

            # Add upper limits for non-detections
            non_det = argus.observations[(argus.observations['band']==filter) & 
                                        ((argus.observations['detected']<=0.5) | 
                                        (argus.observations['time (days)']<0))]
            ax.scatter(non_det['time (days)'], non_det['limiting_magnitude'],
                        color=filter_colors[filter], marker='v', s=50, alpha=0.1)
        
    time_maxes = [lsst.observations[lsst.observations['detected']>0.5]['time (days)'].max() if lsst is not None else 0,
                  ztf.observations[ztf.observations['detected']>0.5]['time (days)'].max() if ztf is not None else 0,
                  ls4.observations[ls4.observations['detected']>0.5]['time (days)'].max() if ls4 is not None else 0,
                  argus.observations[
                    (argus.observations['detected']>0.5) &
                    (argus.observations['e_magnitude']<0.3)
                    ]['time (days)'].max() if argus is not None else 0]
    time_mins = [lsst.observations[lsst.observations['detected']>0.5]['time (days)'].min() if lsst is not None else np.inf,
                 ztf.observations[ztf.observations['detected']>0.5]['time (days)'].min() if ztf is not None else np.inf,
                 ls4.observations[ls4.observations['detected']>0.5]['time (days)'].min() if ls4 is not None else np.inf,
                 argus.observations[
                    (argus.observations['detected']>0.5) &
                    (argus.observations['e_magnitude']<0.3)]['time (days)'].min() if argus is not None else np.inf]
    
    mag_maxes = [lsst.observations[lsst.observations['detected']>0.5]['magnitude'].max() if lsst is not None else 0,
                 ztf.observations[ztf.observations['detected']>0.5]['magnitude'].max() if ztf is not None else 0,
                 ls4.observations[ls4.observations['detected']>0.5]['magnitude'].max() if ls4 is not None else 0,
                 argus.observations[
                    (argus.observations['detected']>0.5) &
                    (argus.observations['e_magnitude']<0.3)]['magnitude'].max() if argus is not None else 0]
    mag_mins = [lsst.observations[lsst.observations['detected']>0.5]['magnitude'].min() if lsst is not None else np.inf,
                ztf.observations[ztf.observations['detected']>0.5]['magnitude'].min() if ztf is not None else np.inf,
                ls4.observations[ls4.observations['detected']>0.5]['magnitude'].min() if ls4 is not None else np.inf,
                argus.observations[
                    (argus.observations['detected']>0.5) &
                    (argus.observations['e_magnitude']<0.3)]['magnitude'].min() if argus is not None else np.inf]
    
    time_max = np.nanmax(time_maxes)
    time_min = np.nanmin(time_mins)
    time_max = None if np.isnan(time_max) else time_max
    time_min = None if np.isnan(time_min) else time_min

    mag_maxes = np.nanmax(mag_maxes)
    mag_mins = np.nanmin(mag_mins)
    mag_maxes = None if np.isnan(mag_maxes) else mag_maxes
    mag_mins = None if np.isnan(mag_mins) else mag_mins
    try:
        ax.set_xlim(time_min - 0.1*(time_max-time_min), time_max + 0.1*(time_max-time_min))
    except:
        pass
    try:
        ax.set_ylim(mag_maxes + (mag_maxes - mag_mins)*0.1, mag_mins - (mag_maxes - mag_mins)*0.1)
    except:
        pass
    ax.tick_params(labelsize=fontsize)
    ax.tick_params(axis='both', which='major', direction='in', length=5, width=1)
    ax.set_xlabel('Time since GRB (days)',fontsize=fontsize)
    ax.set_ylabel('AB Magnitude',fontsize=fontsize)
    ax.legend(fontsize=fontsize, loc='upper center', bbox_to_anchor=(1.14, 1.02),frameon=False)
    
    # Create secondary x-axis in hours
    ax2 = ax.secondary_xaxis('top', functions=(lambda x: x*24, lambda x: x/24))
    ax2.set_xlabel('Time since GRB (hours)', fontsize=fontsize)
    ax2.tick_params(labelsize=fontsize)
    ax2.tick_params(axis='x', which='major', direction='in', length=5, width=1)

    return fig, ax

def save_json(df, filename):

    # Define band_to_fid before using it
    band_to_fid = {
        'ztfg': 1, 'lsstg': 1,
        'ztfr': 2, 'lsstr': 2,
        'ztfi': 3, 'lssti': 3,
        'lsstz': 4, 'lssty': 5, 'lsstu': 6
    }

    # Create output dictionary in the same format as example_json
    # Find first detection
    first_detection = df[df['detected'] > 0.5].sort_values('time').iloc[0] if any(df['detected'] > 0.5) else None
    psfFlux, psfFluxErr = redback.utils.abmag_to_flux_density_and_error_inmjy(
        first_detection['magnitude'], first_detection['e_magnitude'])
    psfFlux = float(psfFlux)*1e6
    psfFluxErr = float(psfFluxErr)*1e6
    output_data = {
        '_id': int(np.random.random()*1e18),
        'objectId': f'simulated_{filename.replace('simulations/', '').replace('.json','')}',
        'candidate': {
            'ra': ra,
            'dec': dec,
            'jd': first_detection['time'] + 2400000.5 if first_detection is not None else t0 + 2400000.5,
            'fid': band_to_fid.get(first_detection['band'], 0) if first_detection is not None else 0,
            'magpsf': float(first_detection['magnitude']) if first_detection is not None else -999.,
            'sigmapsf': float(first_detection['e_magnitude']) if first_detection is not None else -999.,
            'band': first_detection['band'][-1] if first_detection is not None else '',
            'diffmaglim': float(first_detection['limiting_magnitude']) if first_detection is not None else -999.,
            'isdiffpos': bool(first_detection['detected'] > 0.5) if first_detection is not None else False,
            'psfFlux': psfFlux if bool(first_detection['detected'] > 0.5) else -999.,
            'psfFluxErr': psfFluxErr if bool(first_detection['detected'] > 0.5) else -999.,
            'snr': float(first_detection['magnitude'] / first_detection['e_magnitude']) if first_detection is not None else 0
        },
        'prv_candidates': [],
        'fp_hists': []
    }
    
    # Convert observations DataFrame to list of dictionaries in ZTF format
    detections = df[df['detected'] > 0.5].reset_index(drop=True)
    for _, row in detections.iterrows():
        # Map band names to fid (filter ID)
        band_to_fid = {
            'ztfg': 1, 'lsstg': 1,
            'ztfr': 2, 'lsstr': 2,
            'ztfi': 3, 'lssti': 3,
            'lsstz': 4, 'lssty': 5, 'lsstu': 6
        }
        psfFlux, psfFluxErr = redback.utils.abmag_to_flux_density_and_error_inmjy(
            row['magnitude'], row['e_magnitude'])
        psfFlux = float(psfFlux)*1e6
        psfFluxErr = float(psfFluxErr)*1e6
        obs_dict = {
            'jd': row['time'] + 2400000.5,  # Convert MJD to JD
            'fid': band_to_fid.get(row['band'], 0),
            'ra': ra,
            'dec': dec,
            'magpsf': float(row['magnitude']) if bool(row['detected'] > 0.5) else -999.,
            'sigmapsf': float(row['e_magnitude']) if bool(row['detected'] > 0.5) else -999.,
            'band': row['band'][-1],
            'diffmaglim': float(row['limiting_magnitude']),
            'isdiffpos': bool(row['detected'] > 0.5),
            'psfFlux': psfFlux if bool(row['detected'] > 0.5) else -999.,
            'psfFluxErr': psfFluxErr if bool(row['detected'] > 0.5) else -999.,
            'snr': float(row['magnitude'] / row['e_magnitude']) if bool(row['detected'] > 0.5) else 0
        }
        output_data['prv_candidates'].append(obs_dict)
    df_fp = df[~df['magnitude'].isna()].reset_index(drop=True)
    for _, row in df_fp.iterrows():
            # Map band names to fid (filter ID)
        band_to_fid = {
            'ztfg': 1, 'lsstg': 1,
            'ztfr': 2, 'lsstr': 2,
            'ztfi': 3, 'lssti': 3,
            'lsstz': 4, 'lssty': 5, 'lsstu': 6
        }
        psfFlux, psfFluxErr = redback.utils.abmag_to_flux_density_and_error_inmjy(
            row['magnitude'], row['e_magnitude'])
        psfFlux = float(psfFlux)*1e6
        psfFluxErr = float(psfFluxErr)*1e6
        obs_dict = {
            'jd': row['time'] + 2400000.5,  # Convert MJD to JD
            'fid': band_to_fid.get(row['band'], 0),
            'ra': ra,
            'dec': dec,
            'magpsf': float(row['magnitude']) if ~np.isnan(row['magnitude']) else -999.,
            'sigmapsf': float(row['e_magnitude']) if ~np.isnan(row['e_magnitude']) else -999.,
            'band': row['band'][-1],
            'diffmaglim': float(row['limiting_magnitude']),
            'isdiffpos': True if psfFluxErr > 0 else False,
            'psfFlux': psfFlux if ~np.isnan(psfFlux) else -999.,
            'psfFluxErr': psfFluxErr if ~np.isnan(psfFluxErr) else -999.,
            'snr': float(row['magnitude'] / row['e_magnitude']) if ~np.isnan(float(row['magnitude'] / row['e_magnitude'])) else -999.
        }
        output_data['fp_hists'].append(obs_dict)
        
    # Save to JSON file
    with open(filename, 'w') as f:
        json.dump(output_data, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=12345, help='Random seed for simulation')
    parser.add_argument('--num_events', type=int, default=10, help='Number of events to simulate')
    parser.add_argument('--model', type=str, default='afterglow_kilonova_sed', help='Transient model to use')
    parser.add_argument('--surveys', type=str, nargs='+', default=['lsst'], help='Surveys to simulate observations for')
    parser.add_argument('--clobber', action='store_true', help='Clobber existing simulation files', default=False)
    parser.add_argument('--plot', action='store_true', help='Plot lightcurves', default=False)
    parser.add_argument('--tbounds', type=float, nargs=2, default=[60980.00162606769, 64632.272916088485], help='Time bounds for lightcurve plotting in days')
    parser.add_argument('--model_parameters', type=str, default=None, help='Path to CSV file with model parameters. If not provided, default distributions will be used.')
    parser.add_argument('--save_json', action='store_true', help='Save simulation results to JSON files', default=False)
    parser.add_argument('--pointing_dbs', type=str, nargs='+', help='Paths to existing pointing databases for surveys (ztf, ls4, lsst, argus). If not provided, new pointings will be generated.')
    parser.add_argument('--stacking_interval', type=float, default=None, help='If provided, the interval in days within which to stack observations.')
    parser.add_argument('--jettype', type=str, default='vegas_tophat', help='Type of jet to use in the afterglow model')
    parser.add_argument('--reverse_shock', action='store_true', help='Simulate reverse shock.')
    args = parser.parse_args()

    np.random.seed(args.seed)

    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

    if args.model not in ['mosfit_kilonova', 'afterglow_models_sed', 'afterglow_kilonova_sed']:
        raise ValueError(f"Model {args.model} not recognized. Please choose from 'mosfit_kilonova', 'afterglow_models_sed', or 'afterglow_kilonova_sed'.")
    
    survey_fovs = {
        'ztf': 47.0,   # ZTF FOV in square degrees
        'ls4': 20.,    # LS4 FOV in square degrees
        'lsst': 9.6,   # LSST FOV in square degrees
        'argus': 50000. # Placeholder for Argus FOV in square degrees
    }

    outdir = f"{'-'.join(args.surveys)}{str(int(args.stacking_interval*u.day.to(u.min))) + 'min' if args.stacking_interval is not None else ''}_simulations/"

    # Check if model_parameters file is provided
    if args.model_parameters is not None and os.path.exists(args.model_parameters):
        # Load model parameters from CSV file
        print(f"Loading model parameters from {args.model_parameters}")
        model_df = pd.read_csv(args.model_parameters)
        args.num_events = len(model_df)
        
        # Override num_events with the number of rows in the CSV
        args.num_events = len(model_df)
        
        # Extract parameters from the dataframe
        z_arr = model_df['z'].values
        av_arr = model_df['av'].values
        t0_arr = np.random.uniform(args.tbounds[0], args.tbounds[1], size=len(model_df))
        thc = 10**model_df['logthc'].values
        thv = model_df['thv'].values if 'thv' in model_df.columns else [0.]*len(model_df)
        p = model_df['p'].values
        loge0 = np.log10(model_df['Eiso'].values)
        logn0 = model_df['logn0'].values
        loga = model_df['loga'].values if 'loga' in model_df.columns else [-np.inf]*len(model_df)
        g0 = model_df['Gamma_0'].values
        logepse = model_df['logepse'].values
        logepsb = model_df['logepsB'].values
        ksin = model_df['ksin'].values if 'ksin' in model_df.columns else [1.0]*len(model_df)
        logepse_rvs = model_df['logepse_rvs'].values if 'logepse_rvs' in model_df.columns else [-1.0]*len(model_df)
        logepsb_rvs = model_df['logepsB_rvs'].values if 'logepsB_rvs' in model_df.columns else [-1.0]*len(model_df)
        p_rvs = model_df['p_rvs'].values if 'p_rvs' in model_df.columns else [2.5]*len(model_df)
        xin = model_df['xin'].values if 'xin' in model_df.columns else [1.0]*len(model_df)

        if 'ra' in model_df.columns and 'dec' in model_df.columns:
            coords = list(zip(model_df['ra'].values, model_df['dec'].values))
        else:
            coords = [(np.random.uniform(0,360), np.random.uniform(-90,0.)) 
                      for _ in range(len(model_df))]
        
        if 'beta' in model_df.columns:
            beta = model_df['beta'].values
        else:
            beta = np.random.uniform(1.0, 6.0, size=len(model_df))
        
        if 'thw' in model_df.columns:
            thw = model_df['thw'].values
        else:
            thw = [np.random.uniform(thc[i], np.pi/2) for i in range(len(model_df))]
        
        last_model = 0
    else:
        # Use default distributions
        if args.model_parameters is not None:
            print(f"Warning: model_parameters file '{args.model_parameters}' not found. Using default distributions.")
        
        if args.model == 'mosfit_kilonova':
            z_arr = np.random.uniform(0.01, 0.1, size=args.num_events)
        elif args.model == 'afterglow_models_sed':
            z_arr = np.random.uniform(0.01, 0.3, size=args.num_events)
        elif args.model == 'afterglow_kilonova_sed':
            z_arr = np.random.uniform(0.01, 0.3, size=args.num_events)
        else:
            raise ValueError(f"Model {args.model} not recognized.")
        
        av_arr = np.random.uniform(0.0, 0.5, size=args.num_events)
        t0_arr = np.random.uniform(args.tbounds[0], args.tbounds[1], size=args.num_events)
        coords = [(np.random.uniform(0,360), np.random.uniform(-90,0.)) 
                  for _ in range(args.num_events)]
        thc = np.random.uniform(0.05, 0.5, size=args.num_events)
        thv = [np.random.uniform(thc[i], np.pi/2) for i in range(args.num_events)]
        beta = np.random.uniform(1.0, 6.0, size=args.num_events)
        thw = [np.random.uniform(thc[i], np.pi/2) for i in range(args.num_events)]

        p = np.random.uniform(2.0, 3.0, size=args.num_events)
        loge0 = np.random.uniform(50.0, 53.0, size=args.num_events)
        logn0 = np.random.uniform(-4.0, 0.0, size=args.num_events)
        loga = [-np.inf]*args.num_events

        g0 = [5e2]*args.num_events
        logepse = [-1.0]*args.num_events
        logepsb = [-1.0]*args.num_events
        ksin = [1.0]*args.num_events
        xin = [1.0]*args.num_events

        last_model = 0 if args.clobber or not os.path.exists(f'{outdir}/{args.model}_model_parameters.csv') else len(pd.read_csv(f'{outdir}/{args.model}_model_parameters.csv'))

        model_df = pd.DataFrame({
            'event_id': [f"{args.model}_{i + last_model}" for i in range(args.num_events)],
            'redshift': z_arr,
            'av': av_arr,
            't0_mjd_transient': t0_arr,
            'ra': [ra for ra, dec in coords],
            'dec': [dec for ra, dec in coords],
            'thc': thc,
            'thv': thv,
            'p': p,
            'loge0': loge0,
            'logn0': logn0,
            'xin': xin
        })

        os.makedirs(os.path.dirname(outdir), exist_ok=True)
        if args.clobber or not os.path.exists(f'{outdir}/{args.model}_model_parameters.csv'):
            model_df.to_csv(f'{outdir}/{args.model}_model_parameters.csv', index=False)
        elif os.path.exists(f'{outdir}/{args.model}_model_parameters.csv'):
            model_df.to_csv(f'{outdir}/{args.model}_model_parameters.csv', mode='a', header=False, index=False)

    model_kwargs = {}

    # Kilonova parameters
    parameters_kn = {
        'base_model': 'mosfit_kilonova',
        'mej_1': 0.020,
        'vej_1': 0.266,
        'kappa_1': 0.5,
        'temperature_floor_1': 674.0,
        'mej_2': 0.047,
        'vej_2': 0.152,
        'kappa_2': 3.0,
        'temperature_floor_2': 1308.0,
        'mej_3': 0.011,
        'vej_3': 0.137,
        'kappa_3': 10,
        'temperature_floor_3': 3745.0,
        'kappa_gamma': 10.0,
    }

    model_kwargs = {
        'afterglow_kwargs': {},
        'kilonova_kwargs': parameters_kn,
    }

    if args.pointing_dbs is not None and len(args.pointing_dbs) == len(args.surveys):
        pointing_dbs = {survey: pd.read_csv(db) if db is not None else None for survey, db in zip(args.surveys, args.pointing_dbs)}
    else:
        pointing_dbs = {}
        for survey in args.surveys:
            print(f"Checking for existing pointing database for {survey} at {os.path.dirname(__file__) + f'/pointing_dbs/{survey}_pointings_db.csv'}")
            if not os.path.exists(os.path.dirname(__file__) + f"/pointing_dbs/{survey}_pointings_db.csv"):
                pointing_dbs[survey] = None
            else:
                pointing_dbs[survey] = pd.read_csv(os.path.dirname(__file__) + f"/pointing_dbs/{survey}_pointings_db.csv")
    
    detected = [{}]*args.num_events
    os.makedirs(os.path.dirname(outdir), exist_ok=True)
    all_sims = []
    for i in range(args.num_events):
        z = z_arr[i]
        av = av_arr[i]
        t0 = t0_arr[i]
        ra, dec = coords[i]

         # Extinction in the Milky Way
        coordinates = SkyCoord(ra=ra*u.deg,dec=dec*u.deg, frame='fk5')
        sfd = SFDQuery()
        mw_ebv = float(sfd(coordinates))
        av_sfd = 2.742 * mw_ebv

        parameters = {
            'av': av,
            'av_mw': av_sfd,
            'redshift': z,
            't0_mjd_transient': t0,
            'ra': ra,
            'dec': dec,
            't0': t0
        }
        
        model_kwargs['afterglow_kwargs'].update({
            'base_model': args.jettype,
            'cosmology': cosmo,
            'thv': 0.,
            'thc': thc[i],
            'p': p[i],
            'loge0': loge0[i],
            'g0': g0[i],
            'logepse': logepse[i],
            'logepsb': logepsb[i],
            'ksin': 1.
        })

        if args.jettype == 'vegas_tophat':
            model_kwargs['afterglow_kwargs'].update({
                'lognism': logn0[i],
                'loga': loga[i],
                'reverse_shock': args.reverse_shock,
                'reverse_logepse': logepse_rvs[i],
                'reverse_logepsb': logepsb_rvs[i],
                'reverse_p': p_rvs[i],
            })
        else:
            model_kwargs['afterglow_kwargs'].update({
                'logn0': logn0[i]
            })

        if args.jettype == 'tophat_redback':
            model_kwargs['afterglow_kwargs'].update({
                'xiN': xin[i],
            })

        if args.jettype == 'powerlawcore':
            model_kwargs['afterglow_kwargs'].update({
                'beta': beta[i],
                'thw': thw[i],
            })

        if args.model == 'mosfit_kilonova':
            model_kwargs_in = model_kwargs['kilonova_kwargs']
        elif args.model == 'afterglow_models_sed':
            model_kwargs_in = model_kwargs['afterglow_kwargs']
        elif args.model == 'afterglow_kilonova_sed':
            model_kwargs_in = model_kwargs
        
        pointings = generate_pointings(t0, ra, dec, pointing_dbs, args.surveys)
        sims = {}

        for survey in args.surveys:
            if pointings[survey] is None:
                continue
            sims[survey] = SimulateOpticalTransient(
                model=args.model,
                parameters=parameters, pointings_database=pointings[survey],
                survey=None, model_kwargs=model_kwargs_in,
                end_transient_time=30., snr_threshold=5.0,
                survey_fov_sqdeg=survey_fovs[survey],
                stacking_interval=args.stacking_interval
            )
        for survey in args.surveys:
            if pointings[survey] is None:
                detected[i][survey] = False
            else:
                detected[i][survey] = np.any(sims[survey].observations['detected']>0.5)
        if not any(detected[i].values()):
            print(f"Event {i} not detected in any survey, skipping.")
            continue

        sims_df = pd.concat([sims[survey].observations.assign(survey=survey) if sims.get(survey) is not None else pd.DataFrame() for survey in args.surveys])
        all_sims.append(sims_df.assign(event_id=f"{args.model}_{i + last_model}"))
        if args.plot:
            ztf = sims['ztf'] if 'ztf' in sims else None
            lsst = sims['lsst'] if 'lsst' in sims else None
            ls4 = sims['ls4'] if 'ls4' in sims else None
            argus = sims['argus'] if 'argus' in sims else None
            model_survey = sims['model_survey'] if 'model_survey' in sims else None
            fig, ax = plot_lightcurve(ztf, lsst, ls4, argus)
            fig.savefig(f'{outdir}/{args.model}_event_{i + last_model}_lightcurve.png', bbox_inches='tight')
            plt.close(fig)
    print("Simulation complete.")
    if all_sims is None or len(all_sims) == 0:
        print("No events were detected in any survey. Please change model params or increase number of events.")
        exit(0)
    all_sims_df = pd.concat(all_sims)
    mode = 'w' if args.clobber or not os.path.exists(f'{outdir}/{args.model}_all_simulated_observations.csv') else 'a'
    all_sims_df.to_csv(f'{outdir}/{args.model}_all_simulated_observations.csv', mode=mode, header=(mode=='w'), index=False)
    
    if args.save_json:
        for model_id in all_sims_df['event_id'].unique():
            event_df = all_sims_df[all_sims_df['event_id']==model_id].reset_index(drop=True)
            save_json(event_df, f'{outdir}/{model_id}.json')