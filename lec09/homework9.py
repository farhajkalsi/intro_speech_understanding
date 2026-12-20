import numpy as np

def VAD(waveform, Fs):
    '''
    Extract the segments that have energy greater than 10% of maximum.
    Calculate the energy in frames that have 25ms frame length and 10ms frame step.
    
    @params:
    waveform (np.ndarray(N)) - the waveform
    Fs (scalar) - sampling rate
    
    @returns:
    segments (list of arrays) - list of the waveform segments where energy is 
       greater than 10% of maximum energy
    '''
    waveform = np.asarray(waveform, dtype=float)
    frame_length, hop = int(0.025 * Fs), int(0.01 * Fs)
    if waveform.ndim != 1 or frame_length < 1 or hop < 1:
        raise ValueError("Expected mono audio and a positive sampling rate")
    if len(waveform) < frame_length:
        return []
    frames = np.lib.stride_tricks.sliding_window_view(waveform, frame_length)[::hop]
    energy = np.sum(frames ** 2, axis=1)
    active = energy > 0.1 * energy.max()
    # Padding lets us detect a region even at the start or end.
    edges = np.diff(np.pad(active.astype(int), (1, 1)))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [waveform[a * hop : b * hop if b < len(active) else len(waveform)]
            for a, b in zip(starts, stops)]

def segments_to_models(segments, Fs):
    '''
    Create a model spectrum from each segment:
    Pre-emphasize each segment, then calculate its spectrogram with 4ms frame length and 2ms step,
    then keep only the low-frequency half of each spectrum, then average the low-frequency spectra
    to make the model.
    
    @params:
    segments (list of arrays) - waveform segments that contain speech
    Fs (scalar) - sampling rate
    
    @returns:
    models (list of arrays) - average log spectra of pre-emphasized waveform segments
    '''
    frame_length, hop = int(0.004 * Fs), int(0.002 * Fs)
    if frame_length < 2 or hop < 1:
        raise ValueError("Sampling rate is too low for the analysis frames")
    models = []
    for segment in segments:
        emphasized = np.diff(np.asarray(segment, dtype=float))
        if len(emphasized) < frame_length:
            emphasized = np.pad(emphasized, (0, frame_length - len(emphasized)))
        frames = np.lib.stride_tricks.sliding_window_view(emphasized, frame_length)[::hop]
        magnitudes = np.abs(np.fft.fft(frames, axis=1))
        floor = max(0.01 * magnitudes.max(), np.finfo(float).tiny)
        log_spectra = 20 * np.log10(np.maximum(magnitudes[:, :frame_length // 2], floor))
        models.append(log_spectra.mean(axis=0))
    return models

def recognize_speech(testspeech, Fs, models, labels):
    '''
    Chop the testspeech into segments using VAD, convert it to models using segments_to_models,
    then compare each test segment to each model using cosine similarity,
    and output the label of the most similar model to each test segment.
    
    @params:
    testspeech (array) - test waveform
    Fs (scalar) - sampling rate
    models (list of Y arrays) - list of model spectra
    labels (list of Y strings) - one label for each model
    
    @returns:
    sims (Y-by-K array) - cosine similarity of each model to each test segment
    test_outputs (list of strings) - recognized label of each test segment
    '''
    if len(models) != len(labels):
        raise ValueError("Each model needs one label")
    test_models = segments_to_models(VAD(testspeech, Fs), Fs)
    if not test_models or not len(models):
        return np.zeros((len(models), len(test_models))), []
    model_matrix = np.asarray(models, dtype=float)
    test_matrix = np.asarray(test_models, dtype=float)
    dot_products = model_matrix @ test_matrix.T
    norms = np.linalg.norm(model_matrix, axis=1)[:, None] * np.linalg.norm(test_matrix, axis=1)[None, :]
    sims = np.divide(dot_products, norms, out=np.zeros_like(dot_products), where=norms > 0)
    return sims, [labels[index] for index in np.argmax(sims, axis=0)]
