#sam rubin writing this 01/15/2026 for fitting t1-LL for eventual AREX calculations

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import streamlit as st
import os
from skimage.transform import resize


def ll_model(TI, T1star, A, B):
    """The 3-Parameter Look-Locker Model: A - B * exp(-TI / T1star)"""
    return (A - B * np.exp(-TI / T1star))

def fit_t1_ll(ir_images, mask):
    """
    Fits T1 Look-Locker data to a given mask.
    
    Args:
        ir_images: 3D numpy array (rows, cols, TIs)
        mask: 2D binary array
    Returns:
        results: Dictionary containing the T1 map and mean R2
    """
    # Define Inversion Times (ms) - Adjust these if your sequence differs
    TIs = np.array([100, 200, 400, 600, 800, 1000, 1400, 
                    1800, 2200, 3000, 4000, 5000, 6000, 7000, 8000])
    
    rows, cols, _ = ir_images.shape
    #reshaping mask to fit image
    if mask.shape != (rows, cols):
        # We use INTER_NEAREST to ensure the mask stays 0s and 1s 
        # and doesn't get "blurry" values like 0.5
        mask = resize(mask.astype(float), (cols, rows), order=0, preserve_range= True, anti_aliasing= False.astype(bool))

    t1_map = np.zeros((rows, cols))
    r2_map = np.zeros((rows, cols))

    # Iterate through masked pixels
    for i in range(rows):
        for j in range(cols):
            if mask[i, j] == 0:
                continue
            
            y_data = ir_images[i, j, :].astype(float)
            
            # Polarity Restoration (Slope-Consistency)
            min_idx = np.argmin(y_data)
            if 0 < min_idx < (len(y_data) - 1):
                prev_pt = -y_data[min_idx - 1]
                next_pt =  y_data[min_idx + 1]
                
                # Test hypotheses
                s1_neg, s2_neg = (-y_data[min_idx]) - prev_pt, next_pt - (-y_data[min_idx])
                s1_pos, s2_pos = y_data[min_idx] - prev_pt, next_pt - y_data[min_idx]
                
                if abs(s1_neg - s2_neg) < abs(s1_pos - s2_pos):
                    y_data[:min_idx+1] = -y_data[:min_idx+1]
                else:
                    y_data[:min_idx] = -y_data[:min_idx]
            else:
                y_data[:min_idx+1] = -y_data[:min_idx+1]

            try:
                max_sig = np.max(y_data)
                p0 = [1500, max_sig, 2 * max_sig]
                bounds = ([0, 0, 0], [10000, max_sig * 10, max_sig * 20])
                
                popt, _ = curve_fit(ll_model, TIs, y_data, p0=p0, bounds=bounds)
                T1star, A_val, B_val = popt
                
                # Look-Locker Correction
                if A_val > 0 and (B_val / A_val) > 1:
                    t1_map[i, j] = T1star * ((B_val / A_val) - 1)
                
                # R-squared calculation
                y_fit = ll_model(TIs, *popt)
                ss_res = np.sum((y_data - y_fit)**2)
                ss_tot = np.sum((y_data - np.mean(y_data))**2)
                r2_map[i, j] = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
                
            except:
                continue

    avg_r2 = np.mean(r2_map[mask > 0]) if np.any(mask) else 0
    return {"t1_map": t1_map, "r2_map": r2_map, "avg_r2": avg_r2}

def plot_t1_ll_results(t1_results, ref_image, save_path=None):
    """
    Plots the T1 map and R2 map side-by-side with embedded titles and stats.
    """
    t1_map = t1_results.get('t1_map')
    r2_map = t1_results.get('r2_map')
    avg_r2 = t1_results.get('avg_r2', 0)

    # Use columns for Streamlit UI layout
    col1, col2 = st.columns(2)
    
    with col1:
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        ax1.imshow(ref_image, cmap='gray')
        # Masking zero/background to overlay correctly on anatomy
        masked_t1 = np.ma.masked_where(t1_map <= 0, t1_map)
        im1 = ax1.imshow(masked_t1, cmap='magma', alpha=0.8)
        
        plt.colorbar(im1, ax=ax1, label='T1 (ms)')
        ax1.set_title("Look-Locker T1 Map", fontsize=12, pad=10)
        ax1.axis('off')
        
        st.pyplot(fig1)
        
    with col2:
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        masked_r2 = np.ma.masked_where(r2_map <= 0, r2_map)
        im2 = ax2.imshow(masked_r2, cmap='viridis', vmin=0.8, vmax=1.0)
        
        plt.colorbar(im2, ax=ax2, label='R²')
        # Adding the average R^2 directly into the plot title
        ax2.set_title(f"Fit Quality\n(Avg R²: {avg_r2:.4f})", fontsize=12, pad=10)
        ax2.axis('off')
        
        st.pyplot(fig2)
    
    # Optional: Display the info box below as well
    st.info(f"**T1-LL Analysis Complete:** Average R² across the ROI is {avg_r2:.4f}")

    # Save logic remains the same
    if save_path:
        fig1.savefig(os.path.join(save_path, "t1_map_final.png"), bbox_inches='tight', dpi=300)
        fig2.savefig(os.path.join(save_path, "t1_r2_map.png"), bbox_inches='tight', dpi=300)


def fit_t1_ll_iterative(ir_images, mask):
    """
    Fits T1 Look-Locker data using an iterative polarity restoration 
    method inspired by MF-MAGIR, focused around the signal null point.
    """
    TIs = np.array([100, 200, 400, 600, 800, 1000, 1400, 
                    1800, 2200, 3000, 4000, 5000, 6000, 7000, 8000])
    rows, cols, _ = ir_images.shape
    t1_map = np.zeros((rows, cols))
    r2_map = np.zeros((rows, cols))
    if mask.shape != (rows, cols):
    # We use INTER_NEAREST to ensure the mask stays 0s and 1s 
    # and doesn't get "blurry" values like 0.5
        mask = resize(mask, (cols, rows), order=0, preserve_range= True, anti_aliasing= False)


    # Store for global analysis
    roi_signals = []
    worst_r2 = 1.0
    worst_data = None

    for i in range(rows):
        for j in range(cols):
            if mask[i, j] == 0:
                continue
            
            y_raw = ir_images[i, j, :].astype(float)
            min_idx = np.argmin(y_raw)
            
            # --- Iterative Polarity Search (MF-MAGIR style) ---
            # We define a search range around the minimum (null) point
            # testing flips from index 0 up to min_idx + 2
            best_sse = np.inf
            best_y = None
            best_popt = None
            
            search_range = range(max(0, min_idx - 2), min(len(y_raw), min_idx + 3))
            
            for flip_until in search_range:
                y_test = y_raw.copy()
                y_test[:flip_until] *= -1  # Invert points up to this index
                
                try:
                    # Initial guess: T1* ~ 1.5s, A ~ max signal, B ~ 2*A
                    p0 = [1500, np.max(y_test), 2 * np.max(y_test)]
                    popt, _ = curve_fit(ll_model, TIs, y_test, p0=p0, maxfev=2000)
                    
                    # Calculate Residual Error (SSE)
                    y_fit = ll_model(TIs, *popt)
                    sse = np.sum((y_test - y_fit)**2)
                    
                    if sse < best_sse:
                        best_sse = sse
                        best_y = y_test.copy()
                        best_popt = popt
                except:
                    continue
            
            if best_popt is not None:
                T1star, A_val, B_val = best_popt
                
                # Calculate R-squared
                ss_res = best_sse
                ss_tot = np.sum((best_y - np.mean(best_y))**2)
                r_sq = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
                
                # Correction and Map Storage
                if A_val > 0 and (B_val / A_val) > 1:
                    t1_map[i, j] = T1star * ((B_val / A_val) - 1)
                
                r2_map[i, j] = r_sq
                roi_signals.append(best_y)
                
                # Track worst pixel for troubleshooting
                if 0 < r_sq < worst_r2:
                    worst_r2 = r_sq
                    worst_data = (best_y, best_popt, r_sq)

    # Global ROI average
    avg_signal = np.mean(roi_signals, axis=0) if roi_signals else None
    avg_popt = None
    if avg_signal is not None:
        avg_popt, _ = curve_fit(ll_model, TIs, avg_signal, p0=[1500, np.max(avg_signal), 2*np.max(avg_signal)])

    return {
        "t1_map": t1_map,
        "r2_map": r2_map,
        "avg_r2": np.mean(r2_map[mask > 0]) if np.any(mask) else 0,
        "avg_curve": (avg_signal, avg_popt),
        "worst_pixel": worst_data,
        "TIs": TIs
    }

def plot_recovery_analysis(t1_results, save_path=None):
    """
    Plots the global ROI average recovery and the worst-performing 
    individual pixel fit for quality control.
    """
    TIs = t1_results['TIs']
    ti_smooth = np.linspace(TIs.min(), TIs.max(), 500)
    
    st.markdown("---")
    st.header("Quality Control: Recovery Curves")
    
    col1, col2 = st.columns(2)

    # 1. Plot ROI Average
    with col1:
        avg_signal, avg_popt = t1_results.get('avg_curve', (None, None))
        if avg_signal is not None and avg_popt is not None:
            # Calculate T1 for the average fit
            T1star_avg, A_avg, B_avg = avg_popt
            t1_avg = T1star_avg * ((B_avg / A_avg) - 1) if A_avg > 0 else 0
            
            fig_avg, ax_avg = plt.subplots(figsize=(5, 4))
            ax_avg.scatter(TIs, avg_signal, color='black', label='ROI Mean Data', zorder=3)
            ax_avg.plot(ti_smooth, ll_model(ti_smooth, *avg_popt), 'r-', label=f'Fit (T1={t1_avg:.0f}ms)')
            
            ax_avg.set_title("Global ROI Average Recovery")
            ax_avg.set_xlabel("Inversion Time (ms)")
            ax_avg.set_ylabel("Normalized Signal")
            ax_avg.grid(True, alpha=0.2)
            ax_avg.legend()
            st.pyplot(fig_avg)
            if save_path:
                fig_avg.savefig(os.path.join(save_path, "t1_recovery_avg.png"), bbox_inches='tight', dpi=300)
        else:
            st.warning("Average ROI curve data missing.")


    # 2. Plot Worst Pixel (lowest R^2)
    with col2:
        worst_data = t1_results.get('worst_pixel')
        if worst_data:
            y_raw, popt, r2_val = worst_data
            T1star_w, A_w, B_w = popt
            t1_w = T1star_w * ((B_w / A_w) - 1) if A_w > 0 else 0
            
            fig_worst, ax_worst = plt.subplots(figsize=(5, 4))
            ax_worst.scatter(TIs, y_raw, color='gray', alpha=0.6, label='Pixel Data')
            ax_worst.plot(ti_smooth, ll_model(ti_smooth, *popt), 'b--', label=f'Fit (R²={r2_val:.3f})')
            
            ax_worst.set_title(f"Worst Fit (T1={t1_w:.0f}ms)")
            ax_worst.set_xlabel("Inversion Time (ms)")
            ax_worst.grid(True, alpha=0.2)
            ax_worst.legend()
            st.pyplot(fig_worst)
        else:
            st.info("No 'worst pixel' data found (perhaps all fits were perfect or mask is small).")