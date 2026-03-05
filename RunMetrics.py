import pandas as pd
import numpy as np
import argparse
import os

def compute_fade_rate(group):
    group = group[~group['magnitude'].isna() & ~group['e_magnitude'].isna()]

    if len(group) < 2:
        return pd.Series({'fade_rate': np.nan, 'fade_rate_err': np.nan})

    time_diff = np.array([group.iloc[i+1]['time'] - group.iloc[i]['time'] for i in range(len(group)-1)])
    mag_diff = np.array([group.iloc[i+1]['magnitude'] - group.iloc[i]['magnitude'] for i in range(len(group)-1)])
    mag_diff_err = np.array([np.sqrt(group.iloc[i+1]['e_magnitude']**2 + group.iloc[i]['e_magnitude']**2) for i in range(len(group)-1)])
    
    fade_rate = mag_diff / time_diff
    fade_rate_err = mag_diff_err / time_diff
    max_index = np.argmax(fade_rate)

    return pd.Series({'fade_rate': fade_rate[max_index], 'fade_rate_err': fade_rate_err[max_index]})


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
    parser.add_argument('-g', '--grbpopulation',
                        type=str,
                        default='GRB_population.csv',
                        help='CSV file containing GRB population.')
    parser.add_argument('-o', '--output',
                        type=str,
                        default='afterglow_metrics.csv',
                        help='Output CSV file for metrics results.')
    args = parser.parse_args()
    
    afterglow_lcs = pd.read_csv(args.lightcurves)
    afterglow_lcs = afterglow_lcs[
        (afterglow_lcs['e_magnitude'] < 0.3) & (afterglow_lcs['time (days)'] > 0.)
        ].reset_index(drop=True)
    
    total_detections_per_event = afterglow_lcs.groupby('event_id').size()
    total_detections_per_event_per_filter = afterglow_lcs.groupby(['event_id', 'band']).size().unstack(fill_value=0)
    fade_rates = afterglow_lcs.groupby(['event_id', 'band']).apply(compute_fade_rate, include_groups=False)

    one_det = total_detections_per_event >= 1
    two_dets = total_detections_per_event >= 2
    two_dets_same_filter = (total_detections_per_event_per_filter >= 2).any(axis=1)
    two_filters = (total_detections_per_event_per_filter >= 1).sum(axis=1) >= 2
    fade_rate_gt_03 = fade_rates.groupby('event_id')['fade_rate'].max() > 0.3

    masks =  pd.concat({
        'one_det': one_det,
        'two_det': two_dets,
        'two_det_same_filter': two_dets_same_filter,
        'two_filter': two_filters,
        'fade_rate_gt_03': fade_rate_gt_03,
    }, axis=1).fillna(False).reset_index()
                          
    grbs = pd.read_csv("GRB_population.csv")
    grbs = grbs[grbs.Swift_GRB]

    afterglowmodels = pd.read_csv("GRB_afterglows_TopHat_rubin.csv")
    afterglowmodels = afterglowmodels.assign(
        event_id = 'afterglow_models_sed_' + afterglowmodels.index.astype(str)
    )
    afterglowmodels['grb_index'] = afterglowmodels['grb_index'].astype(int)

    combined_sim = pd.merge(
        grbs[['E_p', 'T90', 'GRB_fluence', 'GRB_flux', 'GRB_photon_flux']], 
        afterglowmodels, left_index=True, right_on='grb_index', how='left'
        )
    combined_sim = pd.merge(
        combined_sim, masks, left_on='event_id', right_on='event_id', how='left',
    )
    combined_sim[masks.columns] = combined_sim[masks.columns].apply(
        lambda x: x.convert_dtypes().fillna(False)
        )

    combined_sim.to_csv(args.output, index=False)

    total = len(combined_sim)
    metrics = {
        "GRBs with one detection": combined_sim['one_det'].sum(),
        "GRBs with two detections": combined_sim['two_det'].sum(),
        "GRBs with two detections (same filter)": combined_sim['two_det_same_filter'].sum(),
        "GRBs with detections in two or more filters": combined_sim['two_filter'].sum(),
        "GRBs with fade rate > 0.3 mag/day": combined_sim['fade_rate_gt_03'].sum(),
        "GRBs with two filters + fade rate > 0.3 mag/day":
            (combined_sim['two_filter'] & combined_sim['fade_rate_gt_03']).sum(),
    }

    print("\n" + "="*78)
    print("METRICS RESULTS".center(78))
    print("="*78)
    print(f"Total number of GRBs in simulation: {total:,}")
    print("-"*78)
    print(f"{'Metric':50s} {'Fraction':>12s} {'Number':>12s}")
    print("-"*78)

    for name, count in metrics.items():
        fraction = count / total if total > 0 else 0
        print(f"{name:50s} {fraction:12.2%} {count:12,d}")

    print("="*78 + "\n")