import json
import pandas as pd
import numpy as np
import argparse
import os
import astropy.units as u

def compute_fade_rate(group):
    valid = np.isfinite(group[['time', 'magnitude', 'e_magnitude']]).all(axis=1)
    group = group[valid & (group['e_magnitude'] > 0)].sort_values('time')

    if len(group) < 2:
        return pd.Series({'fade_rate': np.nan, 'fade_rate_err': np.nan, 'fade_rate_sigma': np.nan})

    peak_index = np.argmin(group['magnitude'])
    time = np.array(group['time'].iloc[peak_index:])
    magnitude = np.array(group['magnitude'].iloc[peak_index:])
    e_magnitude = np.array(group['e_magnitude'].iloc[peak_index:])

    if len(time) < 2:
        return pd.Series({'fade_rate': np.nan, 'fade_rate_err': np.nan, 'fade_rate_sigma': np.nan})

    sigma_scale = np.min(e_magnitude)
    weights = (sigma_scale / e_magnitude) ** 2
    weighted_time = np.average(time, weights=weights)
    weighted_magnitude = np.average(magnitude, weights=weights)
    centered_time = time - weighted_time
    denominator = np.sum(weights * centered_time**2)
    if not np.isfinite(denominator) or denominator <= 0:
        return pd.Series({'fade_rate': np.nan, 'fade_rate_err': np.nan, 'fade_rate_sigma': np.nan})

    fade_rate = np.sum(weights * centered_time * (magnitude - weighted_magnitude)) / denominator
    fade_rate_err = sigma_scale / np.sqrt(denominator)
    if not np.isfinite(fade_rate) or not np.isfinite(fade_rate_err):
        return pd.Series({'fade_rate': np.nan, 'fade_rate_err': np.nan, 'fade_rate_sigma': np.nan})
    sigma_fade = fade_rate / fade_rate_err if fade_rate_err > 0 else np.nan

    return pd.Series({'fade_rate': fade_rate, 'fade_rate_err': fade_rate_err, 'fade_rate_sigma': sigma_fade})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run metrics on synthetic afterglow population')
    parser.add_argument('-l', '--lightcurves',
                        type=str,
                        default='simulations/afterglow_models_sed_all_simulated_observations.csv',
                        help='CSV file containing synthetic afterglow light curves.')
    parser.add_argument('-a', '--afterglowmodels',
                        type=str,
                        default='GRB_afterglows_TopHat_rubin.csv',
                        help='CSV file containing synthetic afterglow models.')
    parser.add_argument('-g', '--grbmodels',
                        type=str,
                        default='GRB_population_onaxis.csv',
                        help='CSV file containing synthetic GRB population parameters.')
    parser.add_argument('-j', '--instruments',
                        type=str,
                        nargs=2,
                        default=['instrument_sensitivities_long.json', 'instrument_sensitivities_short.json'],
                        help='JSON file containing instrument sensitivities and parameters.')
    parser.add_argument('-o', '--output_suffix',
                        type=str,
                        default='',
                        help='Output CSV file for metrics results.')
    parser.add_argument('-d', '--dec_bounds',
                        type=float,
                        nargs=2,
                        default=[-90, 90],
                        help='Declination bounds for the analysis, in the format "min max".')
    parser.add_argument('-m', '--metrics',
                        type=str,
                        default=None,
                        help='Metrics file to skip to computing rates.')
    args = parser.parse_args()
    if args.metrics is not None:
        combined_sim = pd.read_csv(args.metrics)
    afterglow_lcs = pd.read_parquet(
        args.lightcurves,
        filters=[
            ('e_magnitude', '<', 0.3),
            ('time (days)', '>', 0.)
        ]
    ).reset_index(drop=True)
    if args.afterglowmodels.endswith('.csv'):
        afterglowmodels = pd.read_csv(args.afterglowmodels)
    elif args.afterglowmodels.endswith('.parquet'):
        afterglowmodels = pd.read_parquet(args.afterglowmodels)
    afterglowmodels = afterglowmodels.assign(
                event_id = 'afterglow_models_sed_' + afterglowmodels['grb_index'].astype(str)
            )
    
    if args.grbmodels.endswith('.csv'):
        grbpopulation = pd.read_csv(args.grbmodels)
    elif args.grbmodels.endswith('.parquet'):
        grbpopulation = pd.read_parquet(args.grbmodels)
    
    if 'type' not in grbpopulation.columns:
        grbpopulation['type'] = 'long'
    afterglow_lcs['grb_index'] = afterglow_lcs['event_id'].apply(lambda x: int(x.split('_')[-1]))
    afterglowmodels['grb_index'] = afterglowmodels['event_id'].apply(lambda x: int(x.split('_')[-1]))
    if args.metrics is None:
        for population in grbpopulation['type'].unique():
            print(f"Population {population}: {len(afterglowmodels[afterglowmodels['type'] == population])} afterglows with light curves")
            
            grbpopulation_pop = grbpopulation[grbpopulation['type'] == population]
            afterglow_models_pop = afterglowmodels[afterglowmodels['grb_index'].isin(grbpopulation_pop['grb_index'])]
            afterglow_lcs_pop = afterglow_lcs[afterglow_lcs['grb_index'].isin(grbpopulation_pop['grb_index'])]

            total_detections_per_event = afterglow_lcs_pop.groupby('event_id').size()
            total_detections_per_event_per_filter = afterglow_lcs_pop.groupby(['event_id', 'band']).size().unstack(fill_value=0)
            fade_rates = afterglow_lcs_pop.groupby(['event_id', 'band']).apply(compute_fade_rate, include_groups=False)

            one_det = total_detections_per_event >= 1
            two_dets = total_detections_per_event >= 2
            two_dets_same_filter = (total_detections_per_event_per_filter >= 2).any(axis=1)
            two_filters = (total_detections_per_event_per_filter >= 1).sum(axis=1) >= 2
            fade_rate_gt_03 = ((fade_rates['fade_rate'] > 0.3) & (fade_rates['fade_rate_sigma'] > 3.0)).groupby(level='event_id').any()

            masks =  pd.concat({
                'one_det': one_det,
                'two_det': two_dets,
                'two_det_same_filter': two_dets_same_filter,
                'two_filter': two_filters,
                'fade_rate_gt_03': fade_rate_gt_03,
            }, axis=1).fillna(False).reset_index()
            combined_sim = pd.merge(
                afterglow_models_pop,
                masks.assign(
                    grb_index=masks['event_id'].str.rsplit('_', n=1).str[-1].astype(int)
                ).drop(columns='event_id'),
                on='grb_index', how='left',
            )
            combined_sim = pd.concat([combined_sim, grbpopulation_pop[~grbpopulation_pop.grb_index.isin(combined_sim['grb_index'])]])
            metric_columns = masks.columns.drop('event_id')
            combined_sim[metric_columns] = combined_sim[metric_columns].apply(
                lambda x: x.convert_dtypes().fillna(False)
            )
            combined_sim.to_csv(f"metrics_{args.output_suffix}_{population}.csv", index=False)
            print(len(combined_sim), len(grbpopulation_pop))
    del combined_sim
    
    ster_to_deg2 = u.sr.to(u.deg**2)
    sky_fraction = (np.sin(np.radians(args.dec_bounds[1])) - np.sin(np.radians(args.dec_bounds[0]))) / 2
    
    for population in grbpopulation['type'].unique():
        metrics_df = pd.DataFrame()
        with open(args.instruments[0 if population == 'long' else 1]) as f:
            print(f"Processing metrics for population {population} with instrument file {args.instruments[0 if population == 'long' else 1]}")
            inst = json.load(f)

        combined_sim = pd.read_csv(f"metrics_{args.output_suffix}_{population}.csv")
        if population == 'long':
            rates_scale = 20.238/len(grbpopulation[(grbpopulation['15-150_photon_flux'] > 2.6) & (grbpopulation['type'] == 'long')])
        elif population == 'short':
            rates_scale = 3.59104165/len(grbpopulation[(grbpopulation['10-1000_photon_flux'] > 5.) & (grbpopulation['type'] == 'short')])

        for entry in inst['instruments']:
            mask = (combined_sim[f"{entry['instrument_name']}_{entry['sensitivity_type']}"] > entry['sensitivity']) & (combined_sim['type'] == population)
            print(f"Instrument {entry['name']} ({entry['sensitivity_type']} > {entry['sensitivity']}): {mask.sum()} detections out of {len(combined_sim)} events for population {population}")
            inst_total = len(combined_sim[mask])
            inst_total_err = np.sqrt(inst_total)
            inst_rate = inst_total * rates_scale/ster_to_deg2
            inst_rate_err = inst_rate * (inst_total_err / inst_total)

            inst_detection_rate = inst_total * rates_scale * entry['fov'] * entry['duty_cycle']
            inst_detection_rate_err = inst_detection_rate * (inst_total_err / inst_total)

            metrics = {
                "GRBs with one detection": combined_sim[mask]['one_det'].sum(),
                "GRBs with two detections": combined_sim[mask]['two_det'].sum(),
                "GRBs with two detections (same filter)": combined_sim[mask]['two_det_same_filter'].sum(),
                "GRBs with detections in two or more filters": combined_sim[mask]['two_filter'].sum(),
                "GRBs with fade rate > 0.3 mag/day": combined_sim[mask]['fade_rate_gt_03'].sum(),
                "GRBs with two filters + fade rate > 0.3 mag/day":
                    (combined_sim[mask]['two_filter'] & combined_sim[mask]['fade_rate_gt_03']).sum(),
            }
            
            name = np.array(list(metrics.keys()))
            
            count = np.array(list(metrics.values()))
            count_err = np.sqrt(count)
            
            fraction = sky_fraction * count / inst_total
            fraction_err = np.sqrt(fraction * (1 - fraction) / inst_total)

            rate = count * rates_scale / ster_to_deg2
            rate_err = count_err * rates_scale / ster_to_deg2

            detection_rate = sky_fraction * count * rates_scale * entry['fov'] * entry['duty_cycle']
            detection_rate_err = sky_fraction * count_err * rates_scale * entry['fov'] * entry['duty_cycle']

            detection_rate_noGRB = sky_fraction * 4*np.pi*ster_to_deg2 * rate
            detection_rate_noGRB_err = sky_fraction * 4*np.pi*ster_to_deg2 * rate_err

            metrics_df = pd.concat(
                [metrics_df,
                pd.DataFrame({
                    "instrument": entry['name'],
                    "instrument_total": inst_total,
                    "instrument_total_err": inst_total_err,
                    "instrument_rate": inst_rate,
                    "instrument_rate_err": inst_rate_err,
                    "instrument_detectionrate": inst_detection_rate,
                    "instrument_detectionrate_err": inst_detection_rate_err,
                    "metric": name,
                    "count": count,
                    "count_err": count_err,
                    "fraction": fraction,
                    "fraction_err": fraction_err,
                    "rate_deg2_yr": rate,
                    "rate_deg2_yr_err": rate_err,
                    "detection_rate_yr": detection_rate,
                    "detection_rate_yr_err": detection_rate_err,
                    "detection_rate_noGRB": detection_rate_noGRB,
                    "detection_rate_noGRB_err": detection_rate_noGRB_err,
                    })]
                )
        metrics_df.to_csv(f"rates_{args.output_suffix}_{population}.csv",index=False)