#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  3 13:14:14 2024

@author: jonah
"""
import os
import sys
import pickle
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity as ssim
import streamlit as st 

def MakeDir(DirName):
    if os.path.isdir(DirName) == False:
        os.makedirs(DirName)
        
def SaveImg(Img, Dir, Save_As):
    fig, ax = plt.subplots(1,1)
    ax.imshow(Img, cmap='gray')
    ax.axis('off')
    plt.savefig(Dir + '/' + Save_As + '_Img.svg', bbox_inches = 'tight')
    plt.savefig(Dir + '/' + Save_As + '_Img.png', bbox_inches = 'tight')
    plt.close(fig)
    
def calc_ssim_matrix(images, mask):
    num_images = images.shape[2]
    ssim_matrix = np.zeros((num_images, num_images))
    # weights = np.ones_like(ssim_matrix)
    if mask is not None:
        mask = np.stack([mask] * num_images, axis=2)
        images *= mask
    for i in range(num_images):
        for j in range(i, num_images):
            img1 = images[:,:,i]
            img2 = images[:,:,j]
            similarity = ssim(img1, img2, data_range=img1.max() - img1.min())
            ssim_matrix[i, j] = similarity
            ssim_matrix[j, i] = similarity
            # if i == j:
                # weights[i,j] = 0
    # avg_ssim = np.average(ssim_matrix, weights=weights)
    avg_ssim = np.average(ssim_matrix)
    print('Mean SSIM is equal to %.2f' % avg_ssim)
    return ssim_matrix, avg_ssim

def load_pickle(file_path):
    with open(file_path, 'rb') as f:
        return pickle.load(f)

def get_data(directory, data):
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.pkl'):
                file_path = os.path.join(root, file)
                scan_id = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(file_path))))
                if scan_id not in data:
                    data[scan_id] = {} 
                subdirectory = os.path.basename(os.path.dirname(file_path))
                if subdirectory not in data[scan_id]:
                    data[scan_id][subdirectory] = load_pickle(file_path)
                    
def extract_zspec(data, new_list):
    for key, entries in data.items():
        if key == '20240815_141320_M1909_1_1' or key == '20240816_105921_T2100_1_1':
            pass
        for key, value in entries.items():
            if key == 'Cest_1p1uT' or key == '1.1uT_20seg':
                new_list['Zspec'].append(value['Anteroseptal']['Data_Dict']['Zspec'])
                new_list['Offsets'].append(value['Anteroseptal']['Data_Dict']['Offsets_Corrected'])
                
def extract_contrasts(data, new_list):
    for key, entries in data.items():
        if key == '20240815_141320_M1909_1_1' or key == '20240816_105921_T2100_1_1':
            pass
        for key, value in entries.items():
            if key == 'Cest_1p1uT' or key == '1.1uT_20seg':
                new_list['Amide'].append(value['Anteroseptal']['Contrasts']['Amide'])
                new_list['Creatine'].append(value['Anteroseptal']['Contrasts']['Creatine'])
                new_list['rNOE'].append(value['Anteroseptal']['Contrasts']['Noe'])
                new_list['MT'].append(value['Anteroseptal']['Contrasts']['Mt'])


def prepare_data_for_saving_lite(pixel_maps, b1_map, wassr_map, t1_map, t1_r2, quesp_maps):
    data_to_save = {
        'submitted_data': st.session_state.submitted_data,
        'user_geometry': st.session_state.user_geometry,
        'log_messages': st.session_state.log_messages,
        'fits': {},
        'reference_images': {} 
    }

    # 1. Clean up ROI-based CEST Fits (Data_Dict)
    # This removes the (4000,) arrays but keeps the (53,) raw data
    if 'cest' in st.session_state.fits:
        cest_roi_fits = {}
        for roi_name, roi_data in st.session_state.fits['cest'].items():
            # Create a copy and purge the interpolated data
            lite_roi_data = dict(roi_data)
            if 'Data_Dict' in lite_roi_data:
                # Keep only raw data (short arrays)
                clean_dict = {k: v for k, v in lite_roi_data['Data_Dict'].items() 
                             if not k.endswith('_Fit') and not k.endswith('_Interp')}
                lite_roi_data['Data_Dict'] = clean_dict
            cest_roi_fits[roi_name] = lite_roi_data
        data_to_save['fits']['cest'] = cest_roi_fits

    # 2. Add Standard Maps (T1, B1, B0)
    if t1_map is not None:
        data_to_save['fits']['t1_ll_pixelwise'] = {'t1_map': t1_map, 'r2_map': t1_r2}
    if b1_map is not None:
        data_to_save['fits']['b1_map'] = b1_map
    if wassr_map is not None:
        data_to_save['fits']['b0_map'] = wassr_map

    # 3. Add Pixelwise Maps (The Parameter Maps)
    # Ensure we aren't saving any hidden 3D volumes here
    if pixel_maps is not None:
        data_to_save['fits']['cest_maps'] = pixel_maps

    # 4. Reference Images (Only 2D slices)
    for exp_type in st.session_state.processed_data:
        exp_content = st.session_state.processed_data[exp_type]
        if 'm0' in exp_content:
            data_to_save['reference_images'][exp_type] = exp_content['m0']

    return data_to_save

def save_lite_results(pixel_maps, b1_map, wassr_map, t1_map, t1_r2, quesp_maps):
    """
    Creates the directory path and saves the trimmed lite dictionary.
    """
    # 1. Get the base path from session state
    save_path = st.session_state.submitted_data["save_path"]
    
    # 2. Build the 'Raw' folder path
    file_path = os.path.join(save_path, "Raw")
    
    # 3. Create the directory if it's missing
    if not os.path.isdir(file_path):
        os.makedirs(file_path)
    
    # 4. Prepare the trimmed data
    data_to_save = prepare_data_for_saving_lite(
        pixel_maps, b1_map, wassr_map, t1_map, t1_r2, quesp_maps
    )
    
    # 5. Define final filename and dump
    pickle_path = os.path.join(file_path, "raw_data_lite.pkl")
    with open(pickle_path, "wb") as f:
        pickle.dump(data_to_save, f)
    
    return pickle_path