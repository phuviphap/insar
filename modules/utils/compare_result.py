#!/usr/bin/env python3
"""
Compare two PSInSAR StaMPS results:
- TerraSAR-X: D:\projects\insar\dev\results\london\tsx\INSAR_20201025_NORMAL_v3
- Sentinel-1: D:\projects\insar\results\INSAR_20201120_NORMAL_v1
"""

import os
import json
import numpy as np
import scipy.io as sio
from datetime import datetime
import matplotlib.pyplot as plt

def load_rms_report(rms_file):
    """Load RMS residual report"""
    stats = {}
    if os.path.exists(rms_file):
        with open(rms_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if 'Mean RMS Residual:' in line:
                    stats['mean_rms'] = float(line.split(':')[1].strip().split()[0])
                elif 'Median RMS Residual:' in line:
                    stats['median_rms'] = float(line.split(':')[1].strip().split()[0])
                elif 'Min RMS Residual:' in line:
                    stats['min_rms'] = float(line.split(':')[1].strip().split()[0])
                elif 'Max RMS Residual:' in line:
                    stats['max_rms'] = float(line.split(':')[1].strip().split()[0])
                elif 'Std RMS Residual:' in line:
                    stats['std_rms'] = float(line.split(':')[1].strip().split()[0])
                elif 'Total Interferograms:' in line:
                    stats['n_ifg'] = int(line.split(':')[1].strip())
                elif 'Grid Size:' in line:
                    grid_str = line.split(':')[1].strip()
                    stats['grid_size'] = grid_str
    return stats

def load_ps_stats(result_path, patch_dir='PATCH_1'):
    """Load PS statistics from StaMPS output files"""
    stats = {}
    patch_path = os.path.join(result_path, 'process', patch_dir)
    
    # Load ps1.mat (initial PS candidates)
    ps1_file = os.path.join(patch_path, 'step1', 'ps1.mat')
    if os.path.exists(ps1_file):
        try:
            ps1 = sio.loadmat(ps1_file)
            stats['n_ps_initial'] = int(ps1['n_ps'][0][0]) if 'n_ps' in ps1 else 0
            stats['n_ifg_initial'] = int(ps1['n_ifg'][0][0]) if 'n_ifg' in ps1 else 0
        except Exception as e:
            print(f"      Warning: Could not load ps1.mat: {e}")
    
    # Load ps2.mat (final PS after weeding)
    ps2_file = os.path.join(patch_path, 'step4', 'ps2.mat')
    if os.path.exists(ps2_file):
        try:
            ps2 = sio.loadmat(ps2_file)
            stats['n_ps_final'] = int(ps2['n_ps'][0][0]) if 'n_ps' in ps2 else 0
            stats['n_ifg_final'] = int(ps2['n_ifg'][0][0]) if 'n_ifg' in ps2 else 0
            if 'xy' in ps2:
                stats['ps_coverage'] = f"{ps2['xy'].shape[0]} PS points"
        except Exception as e:
            print(f"      Warning: Could not load ps2.mat: {e}")
    
    # Load pm1.mat (coherence)
    pm1_file = os.path.join(patch_path, 'step2', 'pm1.mat')
    if os.path.exists(pm1_file):
        try:
            pm1 = sio.loadmat(pm1_file)
            if 'coh_ps' in pm1:
                coh = pm1['coh_ps'].flatten()
                coh = coh[~np.isnan(coh)]
                if len(coh) > 0:
                    stats['mean_coherence'] = float(np.nanmean(coh))
                    stats['median_coherence'] = float(np.nanmedian(coh))
                    stats['std_coherence'] = float(np.nanstd(coh))
        except Exception as e:
            print(f"      Warning: Could not load pm1.mat: {e}")
    
    # Load da1.mat (amplitude dispersion)
    da1_file = os.path.join(patch_path, 'step1', 'da1.mat')
    if os.path.exists(da1_file):
        try:
            da1 = sio.loadmat(da1_file)
            if 'D_A' in da1:
                da = da1['D_A'].flatten()
                da = da[~np.isnan(da)]
                if len(da) > 0:
                    stats['mean_da'] = float(np.nanmean(da))
                    stats['median_da'] = float(np.nanmedian(da))
                    stats['std_da'] = float(np.nanstd(da))
        except Exception as e:
            print(f"      Warning: Could not load da1.mat: {e}")
    
    # Load phuw2.mat (unwrapped phase)
    phuw2_file = os.path.join(patch_path, 'step6', 'phuw2.mat')
    if os.path.exists(phuw2_file):
        try:
            phuw2 = sio.loadmat(phuw2_file)
            if 'ph_uw' in phuw2:
                ph_uw = phuw2['ph_uw']
                ph_uw_flat = ph_uw.flatten()
                ph_uw_flat = ph_uw_flat[~np.isnan(ph_uw_flat)]
                if len(ph_uw_flat) > 0:
                    stats['ph_uw_shape'] = ph_uw.shape
                    stats['ph_uw_mean'] = float(np.nanmean(ph_uw_flat))
                    stats['ph_uw_std'] = float(np.nanstd(ph_uw_flat))
        except Exception as e:
            print(f"      Warning: Could not load phuw2.mat: {e}")
    
    # Load velocity from step7
    v_dao_file = os.path.join(patch_path, 'step7', 'ps_plot_v-dao.mat')
    if os.path.exists(v_dao_file):
        try:
            v_dao = sio.loadmat(v_dao_file)
            if 'v_dao' in v_dao:
                v = v_dao['v_dao'].flatten()
                v = v[~np.isnan(v)]
                if len(v) > 0:
                    stats['mean_velocity'] = float(np.nanmean(v))
                    stats['median_velocity'] = float(np.nanmedian(v))
                    stats['std_velocity'] = float(np.nanstd(v))
                    stats['min_velocity'] = float(np.nanmin(v))
                    stats['max_velocity'] = float(np.nanmax(v))
        except Exception as e:
            print(f"      Warning: Could not load velocity: {e}")
    
    # Load ifgstd2.mat (IFG standard deviation)
    ifgstd_file = os.path.join(patch_path, 'step5', 'ifgstd2.mat')
    if os.path.exists(ifgstd_file):
        try:
            ifgstd = sio.loadmat(ifgstd_file)
            if 'ifg_std' in ifgstd:
                stds = ifgstd['ifg_std'].flatten()
                stds = stds[~np.isnan(stds)]
                if len(stds) > 0:
                    stats['mean_ifg_std'] = float(np.nanmean(stds))
                    stats['median_ifg_std'] = float(np.nanmedian(stds))
                    stats['max_ifg_std'] = float(np.nanmax(stds))
                    stats['min_ifg_std'] = float(np.nanmin(stds))
        except Exception as e:
            print(f"      Warning: Could not load ifgstd2.mat: {e}")
    
    # Load RMS residual report
    rms_file = os.path.join(patch_path, 'step6', 'irls_rms_residual_report.txt')
    rms_stats = load_rms_report(rms_file)
    stats.update(rms_stats)
    
    # Load processing parameters
    parms_file = os.path.join(result_path, 'process', 'parms.json')
    if os.path.exists(parms_file):
        try:
            with open(parms_file, 'r') as f:
                stats['parms'] = json.load(f)
        except Exception as e:
            print(f"      Warning: Could not load parms.json: {e}")
    
    return stats

def calculate_ps_density(stats, grid_size_str=None):
    """Calculate PS density (points per km²)"""
    if 'n_ps_final' not in stats or stats['n_ps_final'] == 0:
        return None
    
    # Try to extract grid dimensions from grid_size string
    if grid_size_str:
        try:
            # Format: "3764 x 3404"
            parts = grid_size_str.split('x')
            nrow = int(parts[0].strip())
            ncol = int(parts[1].strip())
            # Estimate pixel size (rough approximation)
            # For TSX: ~2m pixel spacing, for S1: ~14m pixel spacing
            pixel_size = 2.0 if 'TSX' in str(stats.get('parms', {}).get('platform', '')) else 14.0
            area_km2 = (nrow * pixel_size / 1000) * (ncol * pixel_size / 1000)
            density = stats['n_ps_final'] / area_km2 if area_km2 > 0 else None
            return density
        except:
            pass
    return None

def compare_results(result1_path, result2_path, name1="Result 1", name2="Result 2"):
    """Compare two PSInSAR results"""
    
    print("=" * 80)
    print(f"COMPARING PSInSAR RESULTS")
    print("=" * 80)
    print(f"{name1}: {result1_path}")
    print(f"{name2}: {result2_path}")
    print("=" * 80)
    
    # Load statistics from both results
    print("\n-> Loading statistics from Result 1...")
    stats1 = load_ps_stats(result1_path)
    stats1['name'] = name1
    stats1['path'] = result1_path
    
    print("-> Loading statistics from Result 2...")
    stats2 = load_ps_stats(result2_path)
    stats2['name'] = name2
    stats2['path'] = result2_path
    
    # Calculate PS density
    stats1['ps_density'] = calculate_ps_density(stats1, stats1.get('grid_size'))
    stats2['ps_density'] = calculate_ps_density(stats2, stats2.get('grid_size'))
    
    # Generate comparison report
    print("\n" + "=" * 80)
    print("COMPARISON REPORT")
    print("=" * 80)
    
    # 1. PS Candidate Statistics
    print("\n1. PS CANDIDATE STATISTICS")
    print("-" * 80)
    print(f"{'Metric':<40} {name1:<25} {name2:<25}")
    print("-" * 80)
    
    if 'n_ps_initial' in stats1 and 'n_ps_initial' in stats2:
        print(f"{'Initial PS Candidates':<40} {stats1['n_ps_initial']:<25} {stats2['n_ps_initial']:<25}")
    if 'n_ps_final' in stats1 and 'n_ps_final' in stats2:
        print(f"{'Final PS Points (after weeding)':<40} {stats1['n_ps_final']:<25} {stats2['n_ps_final']:<25}")
        if stats1.get('n_ps_initial', 0) > 0 and stats2.get('n_ps_initial', 0) > 0:
            reduction1 = ((stats1['n_ps_initial'] - stats1['n_ps_final']) / stats1['n_ps_initial'] * 100)
            reduction2 = ((stats2['n_ps_initial'] - stats2['n_ps_final']) / stats2['n_ps_initial'] * 100)
            print(f"{'PS Reduction (%)':<40} {reduction1:.2f}%{'':<20} {reduction2:.2f}%")
    
    if stats1.get('ps_density') and stats2.get('ps_density'):
        print(f"{'PS Density (points/km²)':<40} {stats1['ps_density']:.2f}{'':<20} {stats2['ps_density']:.2f}")
    
    # 2. Coherence Statistics
    print("\n2. COHERENCE STATISTICS")
    print("-" * 80)
    print(f"{'Metric':<40} {name1:<25} {name2:<25}")
    print("-" * 80)
    if 'mean_coherence' in stats1 and 'mean_coherence' in stats2:
        print(f"{'Mean Coherence':<40} {stats1['mean_coherence']:.4f}{'':<20} {stats2['mean_coherence']:.4f}")
    if 'median_coherence' in stats1 and 'median_coherence' in stats2:
        print(f"{'Median Coherence':<40} {stats1['median_coherence']:.4f}{'':<20} {stats2['median_coherence']:.4f}")
    if 'std_coherence' in stats1 and 'std_coherence' in stats2:
        print(f"{'Std Coherence':<40} {stats1['std_coherence']:.4f}{'':<20} {stats2['std_coherence']:.4f}")
    
    # 3. Amplitude Dispersion (DA)
    print("\n3. AMPLITUDE DISPERSION (DA) STATISTICS")
    print("-" * 80)
    print(f"{'Metric':<40} {name1:<25} {name2:<25}")
    print("-" * 80)
    if 'mean_da' in stats1 and 'mean_da' in stats2:
        print(f"{'Mean DA':<40} {stats1['mean_da']:.4f}{'':<20} {stats2['mean_da']:.4f}")
    if 'median_da' in stats1 and 'median_da' in stats2:
        print(f"{'Median DA':<40} {stats1['median_da']:.4f}{'':<20} {stats2['median_da']:.4f}")
    
    # 4. Unwrapping Quality (RMS Residuals)
    print("\n4. UNWRAPPING QUALITY (RMS RESIDUALS)")
    print("-" * 80)
    print(f"{'Metric':<40} {name1:<25} {name2:<25}")
    print("-" * 80)
    if 'n_ifg' in stats1 and 'n_ifg' in stats2:
        print(f"{'Number of IFGs':<40} {stats1['n_ifg']:<25} {stats2['n_ifg']:<25}")
    if 'grid_size' in stats1 and 'grid_size' in stats2:
        print(f"{'Grid Size':<40} {stats1['grid_size']:<25} {stats2['grid_size']:<25}")
    if 'mean_rms' in stats1 and 'mean_rms' in stats2:
        print(f"{'Mean RMS Residual (rad)':<40} {stats1['mean_rms']:.6e}{'':<15} {stats2['mean_rms']:.6e}")
        print(f"{'Mean RMS Residual (deg)':<40} {stats1['mean_rms']*180/np.pi:.2f}°{'':<20} {stats2['mean_rms']*180/np.pi:.2f}°")
    if 'median_rms' in stats1 and 'median_rms' in stats2:
        print(f"{'Median RMS Residual (rad)':<40} {stats1['median_rms']:.6e}{'':<15} {stats2['median_rms']:.6e}")
    if 'min_rms' in stats1 and 'min_rms' in stats2:
        print(f"{'Min RMS Residual (rad)':<40} {stats1['min_rms']:.6e}{'':<15} {stats2['min_rms']:.6e}")
    if 'max_rms' in stats1 and 'max_rms' in stats2:
        print(f"{'Max RMS Residual (rad)':<40} {stats1['max_rms']:.6e}{'':<15} {stats2['max_rms']:.6e}")
    if 'std_rms' in stats1 and 'std_rms' in stats2:
        print(f"{'Std RMS Residual (rad)':<40} {stats1['std_rms']:.6e}{'':<15} {stats2['std_rms']:.6e}")
    
    # 5. IFG Standard Deviation
    print("\n5. IFG STANDARD DEVIATION (Noise Level)")
    print("-" * 80)
    print(f"{'Metric':<40} {name1:<25} {name2:<25}")
    print("-" * 80)
    if 'mean_ifg_std' in stats1 and 'mean_ifg_std' in stats2:
        print(f"{'Mean IFG Std (deg)':<40} {stats1['mean_ifg_std']:.2f}°{'':<20} {stats2['mean_ifg_std']:.2f}°")
    if 'median_ifg_std' in stats1 and 'median_ifg_std' in stats2:
        print(f"{'Median IFG Std (deg)':<40} {stats1['median_ifg_std']:.2f}°{'':<20} {stats2['median_ifg_std']:.2f}°")
    if 'min_ifg_std' in stats1 and 'min_ifg_std' in stats2:
        print(f"{'Min IFG Std (deg)':<40} {stats1['min_ifg_std']:.2f}°{'':<20} {stats2['min_ifg_std']:.2f}°")
    if 'max_ifg_std' in stats1 and 'max_ifg_std' in stats2:
        print(f"{'Max IFG Std (deg)':<40} {stats1['max_ifg_std']:.2f}°{'':<20} {stats2['max_ifg_std']:.2f}°")
    
    # 6. Velocity Statistics
    print("\n6. VELOCITY STATISTICS (mm/yr)")
    print("-" * 80)
    print(f"{'Metric':<40} {name1:<25} {name2:<25}")
    print("-" * 80)
    if 'mean_velocity' in stats1 and 'mean_velocity' in stats2:
        print(f"{'Mean Velocity':<40} {stats1['mean_velocity']:.2f}{'':<20} {stats2['mean_velocity']:.2f}")
    if 'median_velocity' in stats1 and 'median_velocity' in stats2:
        print(f"{'Median Velocity':<40} {stats1['median_velocity']:.2f}{'':<20} {stats2['median_velocity']:.2f}")
    if 'std_velocity' in stats1 and 'std_velocity' in stats2:
        print(f"{'Std Velocity':<40} {stats1['std_velocity']:.2f}{'':<20} {stats2['std_velocity']:.2f}")
    if 'min_velocity' in stats1 and 'min_velocity' in stats2:
        print(f"{'Min Velocity':<40} {stats1['min_velocity']:.2f}{'':<20} {stats2['min_velocity']:.2f}")
    if 'max_velocity' in stats1 and 'max_velocity' in stats2:
        print(f"{'Max Velocity':<40} {stats1['max_velocity']:.2f}{'':<20} {stats2['max_velocity']:.2f}")
    
    # 7. Processing Parameters Comparison
    print("\n7. PROCESSING PARAMETERS")
    print("-" * 80)
    parms1 = stats1.get('parms', {})
    parms2 = stats2.get('parms', {})
    
    key_params = [
        'da_threshold', 'unwrap_method', 'unwrap_grid_size', 'unwrap_time_win',
        'max_topo_err', 'gamma_change_convergence', 'filter_grid_size',
        'subtr_tropo', 'scla_deramp', 'platform', 'lambda'
    ]
    
    print(f"{'Parameter':<40} {name1:<25} {name2:<25}")
    print("-" * 80)
    for param in key_params:
        val1 = parms1.get(param, 'N/A')
        val2 = parms2.get(param, 'N/A')
        if val1 != 'N/A' or val2 != 'N/A':
            print(f"{param:<40} {str(val1):<25} {str(val2):<25}")
    
    # 8. Summary and Recommendations
    print("\n" + "=" * 80)
    print("SUMMARY & RECOMMENDATIONS")
    print("=" * 80)
    
    # Compare key metrics
    print("\nKey Findings:")
    
    if stats1.get('mean_rms') and stats2.get('mean_rms'):
        if stats1['mean_rms'] < stats2['mean_rms']:
            print(f"✓ {name1} has BETTER unwrapping quality (lower RMS: {stats1['mean_rms']:.4f} vs {stats2['mean_rms']:.4f} rad)")
        else:
            print(f"✓ {name2} has BETTER unwrapping quality (lower RMS: {stats2['mean_rms']:.4f} vs {stats1['mean_rms']:.4f} rad)")
    
    if stats1.get('n_ps_final') and stats2.get('n_ps_final'):
        if stats1['n_ps_final'] > stats2['n_ps_final']:
            print(f"✓ {name1} has MORE PS points ({stats1['n_ps_final']} vs {stats2['n_ps_final']})")
        else:
            print(f"✓ {name2} has MORE PS points ({stats2['n_ps_final']} vs {stats1['n_ps_final']})")
    
    if stats1.get('mean_coherence') and stats2.get('mean_coherence'):
        if stats1['mean_coherence'] > stats2['mean_coherence']:
            print(f"✓ {name1} has HIGHER coherence ({stats1['mean_coherence']:.4f} vs {stats2['mean_coherence']:.4f})")
        else:
            print(f"✓ {name2} has HIGHER coherence ({stats2['mean_coherence']:.4f} vs {stats1['mean_coherence']:.4f})")
    
    print("\n" + "=" * 80)
    
    return stats1, stats2

if __name__ == "__main__":
    # Define result paths
    result1_path = r"D:\projects\insar\dev\results\london\tsx\INSAR_20201025_NORMAL_v3"
    result2_path = r"D:\projects\insar\results\INSAR_20201120_NORMAL_v1"
    
    # Compare results
    stats1, stats2 = compare_results(
        result1_path, 
        result2_path,
        name1="TerraSAR-X",
        name2="Sentinel-1"
    )
    
    print("\n-> Comparison complete!")