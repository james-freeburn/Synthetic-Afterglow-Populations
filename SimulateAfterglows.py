import os
import argparse
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyarrow as pa
import pyarrow.parquet as pq
import redback
from redback.simulate_transients import SimulateOpticalTransient
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM
from dustmaps.sfd import SFDQuery
import tqdm
import extinction

log = logging.getLogger(__name__)
    
def model_flux(t_d, wavel, model, model_type='afterglow', base_model='vegas_tophat', cosmo=FlatLambdaCDM(H0=70, Om0=0.3)):    
    t  = np.atleast_1d(t_d.to(u.day).value).ravel()
    nu = np.atleast_1d(wavel.to(u.Hz, equivalencies=u.spectral()).value).ravel()
   
    av_mw   = float(model.get('av_mw', 0.0))
    kwargs = build_parameters(model, av_mw=0.0)
    kwargs.update(output_format='flux_density', frequency=nu[0])

    if model_type == 'afterglow':
        from redback.model_library import modules_dict
        kwargs.update(build_afterglow_kwargs(model, base_model, cosmo))
        ag_func = modules_dict['afterglow_models'][base_model]
        flux = ag_func(t, **kwargs)
    elif model_type == 'kilonova':
        kn_kwargs = build_kilonova_kwargs(model)
        if not has_kilonova_parameters(model):
            flux = np.zeros(len(t))
        else:
            kwargs.update(kn_kwargs)
            flux = np.concatenate([
                redback.transient_models.kilonova_models.mosfit_kilonova(t[t < 30.], **kwargs),
                np.zeros(np.sum(t >= 30.)),
            ])
    # Apply host-galaxy and MW extinction using the extinction package
    wavel_obs_aa = np.array([(nu[0] * u.Hz).to(u.AA, equivalencies=u.spectral()).value])
    ext_mw = extinction.fm07(wavel_obs_aa, av_mw)[0]
    return flux * 10.0 ** (-ext_mw / 2.5)

def plot_lightcurve(ztf, lsst, ls4, argus, row=None, model=None,
                    jettype='vegas_tophat', cosmo=None):
    if cosmo is None:
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    """Plot survey observations with optional afterglow/kilonova model curves.

    Parameters
    ----------
    row : dict or pd.Series, optional
        Event parameter row; required to draw model curves.
    model : str, optional
        One of 'afterglow_models_sed', 'mosfit_kilonova', 'afterglow_kilonova_sed'.
    """
    plt.rcParams['font.family'] = 'DeJavu Serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['text.usetex'] = False
    plt.rcParams["font.size"] = "30"

    filter_colors = {
        'argus_g': 'dodgerblue',  'argus_r': 'orangered',
        'lsstu': 'mediumpurple',  'lsstg': 'dodgerblue',   'lsstr': 'mediumseagreen',
        'lssti': 'goldenrod',     'lsstz': 'orangered',    'lssty': 'maroon',
        'ztfg': 'dodgerblue',     'ztfr': 'mediumseagreen', 'ztfi': 'goldenrod',
    }
    filter_wavels = {
        'argus_g': 477.0, 'argus_r': 623.1,
        'lsstu': 365.0,  'lsstg': 475.4, 'lsstr': 622.2,
        'lssti': 754.1,  'lsstz': 869.0, 'lssty': 971.4,
        'ztfg': 477.0,   'ztfr': 623.1,   'ztfi': 754.1,
    }
    fig, ax = plt.subplots(figsize=(10, 8))
    fontsize = 25

    def _plot_survey(survey_obj, filters, label_prefix, marker,
                     markersize=10, alpha=0.7, nondet_alpha=0.5):
        if survey_obj is None:
            return
        df = survey_obj.observations
        for filt in filters:
            det_mask = (df['detected'] > 0.5) & (df['band'] == filt) & (df['time (days)'] > 0) & (df['e_magnitude'] < 0.3)
            obs = df[det_mask]
            if len(obs) == 0:
                continue
            ax.errorbar(obs['time (days)'], obs['magnitude'], yerr=obs['e_magnitude'],
                        label=f'{label_prefix} {filt[-1]}', color=filter_colors[filt],
                        marker=marker, linestyle='', markersize=markersize, alpha=alpha,
                        markeredgecolor='black', markeredgewidth=1.5, elinewidth=1, capsize=3)
            non_det = df[(df['band'] == filt) & (df['detected'] <= 0.5)]
            ax.scatter(non_det['time (days)'], non_det['limiting_magnitude'],
                       color=filter_colors[filt], marker='v', s=50, alpha=nondet_alpha)

    _plot_survey(ztf,   ['ztfg', 'ztfr', 'ztfi'],                               'ZTF',   'o')
    _plot_survey(lsst,  ['lsstu', 'lsstg', 'lsstr', 'lssti', 'lsstz', 'lssty'], 'LSST',  'D')
    _plot_survey(ls4,   ['lsstg', 'lssti', 'lsstz'],                             'LS4',   's')
    _plot_survey(argus, ['argus_g', 'argus_r'],                                  'Argus', 'o',
                 markersize=5, alpha=0.5, nondet_alpha=0.1)

    # Auto-scale axes to detected points
    det_frames = [
        s.observations[s.observations['detected'] > 0.5]
        for s in (lsst, ztf, ls4) if s is not None
    ]
    if argus is not None:
        det_frames.append(argus.observations[
            (argus.observations['detected'] > 0.5) &
            (argus.observations['e_magnitude'] < 0.3)
        ])
    if det_frames:
        all_det = pd.concat(det_frames)
        t_min, t_max = all_det['time (days)'].min(), all_det['time (days)'].max()
        m_min, m_max = all_det['magnitude'].min(),   all_det['magnitude'].max()
        t_pad, m_pad = 0.1 * (t_max - t_min), 0.1 * (m_max - m_min)
        ax.set_xlim(t_min - t_pad, t_max + t_pad)
        ax.set_ylim(m_max + m_pad, m_min - m_pad)  # inverted

    # --- Model curves -------------------------------------------------------
    if row is not None and model is not None:
        row_s = pd.Series(row) if isinstance(row, dict) else row
        # Use a finer time grid spanning the axis limits
        xlim = ax.get_xlim()
        t_lo = max(xlim[0], 1e-3)
        t_hi = xlim[1] if xlim[1] > t_lo else 30.
        t_curve = np.logspace(np.log10(t_lo), np.log10(t_hi), 200) * u.day
        for filt in ['lsstu','lsstg','lsstr','lssti','lsstz','lssty']:
            wavel = np.array(filter_wavels[filt] *np.ones(len(t_curve))) * u.nm  # r-band proxy
            if model in ('afterglow_models_sed', 'afterglow_kilonova_sed'):
                ag_flux = model_flux(
                    t_curve, wavel, row_s, model_type='afterglow', base_model=jettype, cosmo=cosmo,
                )
                ag_mag  = (ag_flux * u.mJy).to(u.ABmag).value
                finite  = np.isfinite(ag_mag)
                ax.plot(t_curve.value[finite], ag_mag[finite],
                        color=filter_colors[filt], lw=2, ls='--', zorder=-1)

            if model in ('mosfit_kilonova', 'afterglow_kilonova_sed'):
                kn_flux = model_flux(t_curve, wavel, row_s, model_type='kilonova', base_model='mosfit_kilonova', cosmo=cosmo)         # mJy
                kn_mag  = (kn_flux * u.mJy).to(u.ABmag).value
                finite  = np.isfinite(kn_mag)
                ax.plot(t_curve.value[finite], kn_mag[finite],
                        color=filter_colors[filt], lw=2, ls=':', zorder=-1)

    # ------------------------------------------------------------------------
    ax.tick_params(labelsize=fontsize)
    ax.tick_params(axis='both', which='major', direction='in', length=5, width=1)
    ax.set_xlabel('Time since GRB (days)', fontsize=fontsize)
    ax.set_ylabel('AB Magnitude', fontsize=fontsize)
    
    # Add legend for model line styles
    from matplotlib.lines import Line2D
    model_legend_elements = [
        Line2D([0], [0], color='black', lw=2, ls='--', label='Afterglow model'),
        Line2D([0], [0], color='black', lw=2, ls=':', label='Kilonova model'),
    ]
    leg1 = ax.legend(handles=model_legend_elements, fontsize=fontsize, loc='upper right', frameon=False)
    ax.add_artist(leg1)
    ax.legend(fontsize=fontsize, loc='upper center', bbox_to_anchor=(1.14, 1.02), frameon=False)
    
    ax2 = ax.secondary_xaxis('top', functions=(lambda x: x*24, lambda x: x/24))
    ax2.set_xlabel('Time since GRB (hours)', fontsize=fontsize)
    ax2.tick_params(labelsize=fontsize)
    ax2.tick_params(axis='x', which='major', direction='in', length=5, width=1)

    return fig, ax

def build_kilonova_kwargs(row, base_model='mosfit_kilonova'):
    """Reconstruct the kilonova parameter dict columns in the row."""
    kn_dict = {key: val for key, val in row.items()
               if key in KILONOVA_ARGUMENTS and pd.notna(val)}
    return {'base_model': base_model, **kn_dict}


def has_kilonova_parameters(row):
    return any(key in row and pd.notna(row[key]) for key in KILONOVA_ARGUMENTS)


def build_parameters(row, av_mw=0.0):
    return {
        'av':               row['av'],
        'av_mw':            av_mw,
        'redshift':         row['z'],
        't0_mjd_transient': row['t0'],
        'ra':               row['ra'],
        'dec':              row['dec'],
        't0':               row['t0'],
    }


def build_afterglow_kwargs(row, jettype, cosmo):
    kwargs = {
        'base_model': jettype,
        'cosmology':  cosmo,
        'thv':        row['thv'],
        'thc':        row['thc'],
        'p':          row['p'],
        'loge0':      row['loge0'],
        'g0':         row['Gamma_0'],
        'logepse':    row['logepse'],
        'logepsb':    row['logepsB'],
        'ksin':       1.,
    }
    if jettype == 'vegas_tophat':
        kwargs.update({
            'lognism':         row['logn0'],
            'loga':            row['loga'],
            'reverse_shock':   row['reverse_shock'],
            'reverse_logepse': row['logepse_rvs'],
            'reverse_logepsb': row['logepsB_rvs'],
            'reverse_p':       row['p_rvs'],
            'duration':        row['duration'],
        })
    else:
        kwargs['logn0'] = row['logn0']
    if jettype == 'tophat_redback':
        kwargs['xiN'] = row['xin']
    if jettype == 'powerlawcore':
        kwargs.update({'beta': row['beta'], 'thw': row['thw']})
    return kwargs


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def _register_argus_filters():
    import sncosmo
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    for band in ('g', 'r'):
        df = pd.read_parquet(os.path.join(data_dir, f'argus_{band}_wav.parquet'))
        df = df[df.throughput > 1e-4]
        sncosmo.register(sncosmo.Bandpass(
            df['wavelength_nm'].values, df['throughput'].values,
            name=f'argus_{band}', wave_unit=u.nm,
        ), force=True)


def _load_pointings(surveys, pointing_dbs, data_dir):
    if pointing_dbs is not None and len(pointing_dbs) == len(surveys):
        return {s: pd.read_parquet(db) if db is not None else None
                for s, db in zip(surveys, pointing_dbs)}
    result = {}
    for survey in surveys:
        path = os.path.join(data_dir, 'pointing_dbs', f'{survey}_pointings_db.parquet')
        log.info('Checking for pointing database: %s', path)
        result[survey] = pd.read_parquet(path) if os.path.exists(path) else None
    return result


def _time_overlap(pointings):
    tmin, tmax = -np.inf, np.inf
    for df in pointings.values():
        if df is not None:
            tmin = max(tmin, df['expMJD'].min())
            tmax = min(tmax, df['expMJD'].max())
    if tmin >= tmax:
        raise ValueError('No overlapping time range between pointing databases.')
    return tmin, tmax


def _prepare_population(model_df, tbounds, coord_range):
    """Fill default columns, derive physical quantities, assign sky positions and MW extinction."""
    
    defaults = {
        'eta': 0.15, 'peak_mag': -np.inf, 'thv': 0., 'loga': -np.inf,
        'thw': 0.5, 'beta': 1.0, 'ksin': 1.0, 'logepse_rvs': -1.0, 'logepsB_rvs': -1.0,
        'p_rvs': 2.5, 'xin': 1.0, 'reverse_shock': False, 'logduration': 1.0,
    }
    for col, val in defaults.items():
        if col not in model_df.columns:
            model_df[col] = val
    model_df['thc']      = 10 ** model_df['logthc']
    model_df['loge0']    = np.log10(model_df['Eiso'] * (1 - model_df['eta']) / model_df['eta'])
    model_df['duration'] = 10 ** model_df['logduration']
    if 't0' not in model_df.columns:
        model_df['t0'] = np.random.uniform(tbounds[0], tbounds[1], size=len(model_df))
    if 'ra' not in model_df.columns or 'dec' not in model_df.columns:
        model_df['ra'] = np.random.uniform(coord_range[0], coord_range[1], size=len(model_df))
        model_df['dec'] = np.degrees(np.arccos(np.random.uniform(
            np.cos(np.radians(coord_range[3] + 90.)), 
            np.cos(np.radians(coord_range[2] + 90.)),
            size=len(model_df),
        ))) - 90.

    return model_df


def _init_parquet_writer(tmp_path, final_path, clobber):
    """Open a Parquet writer, resuming from a previous run if one exists."""
    if clobber:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return None, set(), 0
    if os.path.exists(final_path):
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        src = final_path
    else:
        src = tmp_path if os.path.exists(tmp_path) else None
    if src is None:
        return None, set(), 0
    try:
        existing = pq.read_table(src)
    except (pa.ArrowException, OSError):
        if src != tmp_path:
            raise
        log.warning('Discarding incomplete checkpoint %s.', tmp_path)
        os.remove(tmp_path)
        return None, set(), 0
    if src == tmp_path:
        os.replace(tmp_path, final_path)
    done_ids = set(existing.column('event_id').to_pylist())
    writer = pq.ParquetWriter(tmp_path, existing.schema)
    writer.write_table(existing)
    n = len(done_ids)
    del existing
    log.info('Resuming: %d event(s) already written, skipping them.', n)
    return writer, done_ids, n


# ---------------------------------------------------------------------------
# Simulation classes
# ---------------------------------------------------------------------------

MODELS = ['mosfit_kilonova', 'afterglow_models_sed', 'afterglow_kilonova_sed']

KILONOVA_ARGUMENTS = ['mej_1', 'vej_1', 'kappa_1', 'temperature_floor_1',
                      'mej_2', 'vej_2', 'kappa_2', 'temperature_floor_2',
                      'mej_3', 'vej_3', 'kappa_3', 'temperature_floor_3',
                      'kappa_gamma']

SURVEY_FOVS = {'ztf': 47.0, 'ls4': 20., 'lsst': 9.6, 'argus': 50000.}
LIMMAGS     = {
    'lsst': 25., 'ztf': 22., 'ls4': 22., 'argus': 21.,
    'argus15min': 23.5, 'argus60min': 23.5, 'argus720min': 24.5,
}


class Simulation:
    """Afterglow/kilonova population simulation.

    Usage:
        sim = Simulation('afterglow_kilonova_sed', surveys=['lsst', 'ztf'], ...)
        sim.load_population('grb_population.parquet').simulate()

    Attributes
    ----------
    population : list[dict]
        One dict per event. Set by load_population() or assigned directly.
    """

    def __init__(self, model, surveys, endtransienttime=30., jettype='vegas_tophat',
                 stacking_interval=None, coord_range=None, clobber=False, plot=False,
                 pointing_dbs=None, cosmo=FlatLambdaCDM(H0=70, Om0=0.3)):
        if model not in MODELS:
            raise ValueError(f'Unknown model {model!r}. Choose from: {MODELS}')
        self.model             = model
        self.surveys           = surveys
        self.endtransienttime  = endtransienttime
        self.jettype           = jettype
        self.stacking_interval = stacking_interval
        self.coord_range       = coord_range or [0, 360, -20, 90]
        self.clobber           = clobber
        self.plot              = plot
        self.cosmo             = cosmo
        self.cadence           = (str(int(stacking_interval * u.day.to(u.min))) + 'min'
                                  if stacking_interval else '')
        self.outdir            = f"{'-'.join(surveys)}{self.cadence}_simulations/"
        self.sfd               = SFDQuery()

        if 'argus' in surveys:
            _register_argus_filters()

        os.makedirs(self.outdir, exist_ok=True)
        self.pointings = _load_pointings(surveys, pointing_dbs, os.path.dirname(__file__))
        self.tbounds   = _time_overlap(self.pointings)
        self.population: list[dict] = []

    # --- Population loading ------------------------------------------------

    def load_population(self, parquet_path):
        """Read, prepare, and store the GRB population from a Parquet file."""
        if not os.path.exists(f"{self.outdir}/{self.model}_parameters.parquet") or self.clobber:
            log.info('Loading population from %s', parquet_path)
            model_df = _prepare_population(
                pd.read_parquet(parquet_path).set_index('grb_index'),
                self.tbounds, self.coord_range,
            )
            model_df.reset_index().to_parquet(f"{self.outdir}/{self.model}_parameters.parquet", index=False)
        else:
            log.info('Loading prepared population from %s', f"{self.outdir}/{self.model}_parameters.parquet")
            model_df = pd.read_parquet(f"{self.outdir}/{self.model}_parameters.parquet").set_index('grb_index')
        self.population = model_df.reset_index().to_dict('records')
        log.info('Loaded and prepared %d events.', len(self.population))
        return self

    # --- Model kwargs dispatch ---------------------------------------------

    def _build_model_kwargs(self, row: dict) -> dict:
        if self.model == 'mosfit_kilonova':
            return build_kilonova_kwargs(row)
        if self.model == 'afterglow_models_sed':
            return build_afterglow_kwargs(row, self.jettype, self.cosmo)
        if not has_kilonova_parameters(row):
            return build_afterglow_kwargs(row, self.jettype, self.cosmo)
        return {
            'afterglow_kwargs': build_afterglow_kwargs(row, self.jettype, self.cosmo),
            'kilonova_kwargs':  build_kilonova_kwargs(row),
        }

    # --- Per-survey simulation ---------------------------------------------

    def _check_detectability(self, row: dict, survey: str) -> bool:
        """Quick check if the event could be detectable in the survey, to skip expensive sim if not."""
        lim = LIMMAGS.get(survey + self.cadence, LIMMAGS.get(survey))
        if self.pointings[survey] is None:
            return False
        future = self.pointings[survey][self.pointings[survey]['expMJD'] > row['t0']]
        if future.empty:
            return False
        t_min = (future['expMJD'] - row['t0']).min()
        if t_min > self.endtransienttime:
            return False
        # Floor t_min so it stays within the valid interpolation range of the
        # kilonova model (mosfit_kilonova's photosphere grid starts at
        # ~1.16e-7 d in the source frame, less after the redshift k-correction).
        t_min = max(t_min, 1e-3)
        t_check = np.geomspace(t_min, self.endtransienttime, 100) * u.day
        
        if (self.model == 'mosfit_kilonova' or self.model == 'afterglow_kilonova_sed'):
            kn_check = model_flux(t_check, np.array([616.6]*len(t_check)) * u.nm, row, model_type='kilonova', base_model='mosfit_kilonova', cosmo=self.cosmo)
        else:
            kn_check = np.zeros(len(t_check))

        if self.model == 'afterglow_models_sed' or self.model == 'afterglow_kilonova_sed':
            ag_check = model_flux(
                t_check, np.array([616.6]*len(t_check)) * u.nm,
                pd.Series(row), model_type='afterglow', base_model=self.jettype, cosmo=self.cosmo,
            )
        else:            
            ag_check = np.zeros(len(t_check))

        mag_check = ((ag_check + kn_check) * u.mJy).to(u.ABmag).value
        if np.min(mag_check) > lim:
            return False
        return True

    def _run_survey(self, survey: str, row: dict):
        """Simulate one event in one survey; return sim object or None."""
        model_index = row['grb_index']

        if not self._check_detectability(row, survey):
            log.debug('Event %s not detectable in %s, skipping.', model_index, survey)
            return None
        
        coords = SkyCoord(ra=row['ra'] * u.deg, dec=row['dec'] * u.deg, frame='fk5')
        av_mw = 2.742 * float(self.sfd(coords))
        row['av_mw'] = av_mw

        model = self.model
        if model == 'afterglow_kilonova_sed' and not has_kilonova_parameters(row):
            model = 'afterglow_models_sed'

        sim = SimulateOpticalTransient(
            model=model,
            parameters=build_parameters(row, av_mw=av_mw),
            pointings_database=self.pointings[survey],
            survey=None,
            model_kwargs=self._build_model_kwargs(row),
            end_transient_time=self.endtransienttime,
            snr_threshold=5.0,
            survey_fov_sqdeg=SURVEY_FOVS[survey],
            stacking_interval=self.stacking_interval,
        )
        obs = sim.observations
        sim.observations['detected'] = (
            (obs['time (days)'] > 0) & (obs['e_magnitude'] < 0.2)
        ).astype(float)
        return sim if sim.observations['detected'].any() else None

    # --- Main loop ---------------------------------------------------------

    def simulate(self, output_path=None):
        """Simulate the full population and write results to Parquet."""
        parquet_path = output_path or \
            f'{self.outdir}/{self.model}_all_simulated_observations.parquet'
        parquet_tmp  = parquet_path + '.inprogress'
        pq_writer, done_ids, n_written = _init_parquet_writer(
            parquet_tmp, parquet_path, self.clobber
        )
        print(done_ids)
        if done_ids:
            log.info('Resuming simulation, skipping already completed events.')
        log.info('Starting simulation for %d events across surveys: %s',
                 len(self.population), ', '.join(self.surveys))
        for row in tqdm.tqdm(self.population):
            event_id = f'{self.model}_{row["grb_index"]}'
            if event_id in done_ids:
                continue

            sims = {s: self._run_survey(s, row) for s in self.surveys}

            if not any(s is not None for s in sims.values()):
                log.debug('Event %s not detected in any survey, skipping.', row['grb_index'])
                continue

            sims_df = pd.concat(
                [sim.observations.assign(survey=s) for s, sim in sims.items() if sim is not None],
                ignore_index=True,
            ).assign(event_id=event_id)

            table = pa.Table.from_pandas(sims_df, preserve_index=False)
            if pq_writer is None:
                pq_writer, done_ids, n_written = _init_parquet_writer(
                    parquet_tmp, parquet_path, clobber=False
                )
                if pq_writer is None:
                    pq_writer = pq.ParquetWriter(parquet_tmp, table.schema)
            pq_writer.write_table(table)
            n_written += 1
            pq_writer.close()
            os.replace(parquet_tmp, parquet_path)
            pq_writer = None
            done_ids.add(event_id)

            if self.plot:
                fig, _ = plot_lightcurve(
                    *(sims.get(s) for s in ('ztf', 'lsst', 'ls4', 'argus')),
                    row=row, model=self.model,
                    jettype=self.jettype, cosmo=self.cosmo,
                )
                fig.savefig(
                    f'{self.outdir}/{self.model}_event_{row["grb_index"]}_lightcurve.png',
                    bbox_inches='tight', dpi=100,
                )
                plt.close(fig)

        log.info('Simulation complete.')
        if n_written == 0:
            log.warning('No events were detected in any survey.')
            return
        log.info('Saved %d event(s) to %s', n_written, parquet_path)


# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',              type=int,   default=12345)
    parser.add_argument('--model',             type=str,   default='afterglow_kilonova_sed',
                        choices=MODELS)
    parser.add_argument('--surveys',           type=str,   nargs='+', default=['lsst'])
    parser.add_argument('--model_parameters',  type=str,   required=True)
    parser.add_argument('--pointing_dbs',      type=str,   nargs='+', default=None)
    parser.add_argument('--jettype',           type=str,   default='vegas_tophat')
    parser.add_argument('--stacking_interval', type=float, default=None)
    parser.add_argument('--endtransienttime',  type=float, default=30.)
    parser.add_argument('--coord_range',       type=float, nargs=4, default=[0, 360, -20, 90],
                        metavar=('minRA', 'maxRA', 'minDec', 'maxDec'))
    parser.add_argument('--clobber',       action='store_true', default=False)
    parser.add_argument('--plot',          action='store_true', default=False)
    parser.add_argument('--save_json',     action='store_true', default=False)
    parser.add_argument('--reverse_shock', action='store_true')
    parser.add_argument('--verbosity', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.verbosity.upper(), logging.INFO),
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger('redback').setLevel(logging.WARNING)

    np.random.seed(args.seed)

    simulation = Simulation(
        model             = args.model,
        surveys           = args.surveys,
        endtransienttime  = args.endtransienttime,
        jettype           = args.jettype,
        stacking_interval = args.stacking_interval,
        coord_range       = args.coord_range,
        clobber           = args.clobber,
        plot              = args.plot,
        pointing_dbs      = args.pointing_dbs,
    )
    simulation.load_population(args.model_parameters)
    simulation.simulate()