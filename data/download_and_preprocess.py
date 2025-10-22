import mne
import numpy as np
import os

def load_and_preprocess_subject(subject_id, data_path='./data'):
    """
    Loads and preprocesses the data for a single subject from the BCIC IV 2a dataset.

    Returns:
        - all_trials (np.array): Shape (num_trials, C, S, T)
        - all_labels (np.array): Shape (num_trials,)
    """
    # --- 1. Load Raw Data ---
    # Construct file paths for the training and evaluation GDF files
    train_path = os.path.join(data_path, f'A0{subject_id}T.gdf')
    eval_path = os.path.join(data_path, f'A0{subject_id}E.gdf')

    # Load the GDF files using mne
    raw_train = mne.io.read_raw_gdf(train_path, preload=True)
    raw_eval = mne.io.read_raw_gdf(eval_path, preload=True)

    # Combine the two runs
    raw = mne.concatenate_raws([raw_train, raw_eval])

    # --- 2. Basic Preprocessing ---
    # The paper uses 22 EEG channels, but the data contains 25 channels
    # including 3 EOG channels. We need to select the EEG channels and
    # rename them to match the standard 10-20 montage.
    channel_mapping = {
        'EEG-Fz': 'Fz',
        'EEG-0': 'FC3',
        'EEG-1': 'FC1',
        'EEG-2': 'FCz',
        'EEG-3': 'FC2',
        'EEG-4': 'FC4',
        'EEG-5': 'C5',
        'EEG-C3': 'C3',
        'EEG-6': 'C1',
        'EEG-Cz': 'Cz',
        'EEG-7': 'C2',
        'EEG-C4': 'C4',
        'EEG-8': 'C6',
        'EEG-9': 'CP3',
        'EEG-10': 'CP1',
        'EEG-11': 'CPz',
        'EEG-12': 'CP2',
        'EEG-13': 'CP4',
        'EEG-14': 'P1',
        'EEG-Pz': 'Pz',
        'EEG-15': 'P2',
        'EEG-16': 'POz'
    }
    raw.rename_channels(channel_mapping)
    raw.drop_channels(['EOG-left', 'EOG-central', 'EOG-right'])

    # Set a standard montage
    raw.set_montage('standard_1020')

    # Apply a band-pass filter
    raw.filter(l_freq=8., h_freq=30., fir_design='firwin')

    # --- 3. Extract Events ---
    events, event_id = mne.events_from_annotations(raw)

    # The event IDs for motor imagery are:
    # 'T_0' (id 7) corresponds to the start of the trial
    # 'T_1' (id 8) corresponds to left hand MI (class 1)
    # 'T_2' (id 9) corresponds to right hand MI (class 2)
    # We are interested in the trials for left and right hand
    event_mapping = {'7': 7, '8': 8, '9': 9}
    # We will epoch around the start of the MI period

    # --- 4. Create Epochs ---
    # Epoch from 0 to 4 seconds after the cue
    tmin, tmax = 0., 4.
    # We only care about left (8) and right (9) hand events
    epochs = mne.Epochs(raw, events, event_id=[event_mapping['8'], event_mapping['9']],
                        tmin=tmin, tmax=tmax, proj=False, baseline=None, preload=True)

    # --- 5. Downsample and Reshape ---
    # The paper mentions 400 time steps. The original sampling rate is 250Hz.
    # 4s * 250Hz = 1000 samples. We need to downsample.
    epochs.resample(100) # Downsample to 100 Hz -> 4s * 100Hz = 400 samples

    # Get the data as a numpy array
    # Shape: (num_trials, num_channels, num_time_points)
    data = epochs.get_data()

    # Normalize the data
    data_mean = np.mean(data)
    data_std = np.std(data)
    data = (data - data_mean) / data_std

    # Reshape into (trials, C, S, T) as per the paper
    # C=22 EEG channels, S=20, T=20. Total time points = S*T = 400
    n_trials, C, n_samples = data.shape
    S, T = 20, 20
    all_trials = data.reshape(n_trials, C, S, T)

    # --- 6. Get Labels ---
    # Convert event IDs (8, 9) to 0, 1
    all_labels = epochs.events[:, -1] - 8

    print(f"Loaded subject {subject_id}: {all_trials.shape[0]} trials")
    return all_trials, all_labels