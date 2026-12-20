import numpy as np

def waveform_to_frames(waveform, frame_length, step):
    '''
    Chop a waveform into overlapping frames.
    
    @params:
    waveform (np.ndarray(N)) - the waveform
    frame_length (scalar) - length of the frame, in samples
    step (scalar) - step size, in samples
    
    @returns:
    frames (np.ndarray((num_frames, frame_length))) - waveform chopped into frames
       frames[m/step,n] = waveform[m+n] only for m = integer multiple of step
    '''
    waveform = np.asarray(waveform)
    if waveform.ndim != 1 or frame_length <= 0 or step <= 0:
        raise ValueError("Expected a 1-D waveform and positive frame length and step")
    if len(waveform) < frame_length:
        return np.empty((0, frame_length), dtype=waveform.dtype)

    # Keep all complete frames, including the last one if it fits exactly.
    windows = np.lib.stride_tricks.sliding_window_view(waveform, frame_length)
    return windows[::step].copy()

def frames_to_mstft(frames):
    '''
    Take the magnitude FFT of every row of the frames matrix.
    
    @params:
    frames (np.ndarray((num_frames, frame_length))) - the speech samples
    
    @returns:
    mstft (np.ndarray((num_frames, frame_length))) - the magnitude short-time Fourier transform
    '''
    return np.abs(np.fft.fft(frames, axis=1))

def mstft_to_spectrogram(mstft):
    '''
    Convert max(0.001*amax(mstft), mstft) to decibels.
    
    @params:
    stft (np.ndarray((num_frames, frame_length))) - magnitude short-time Fourier transform
    
    @returns:
    spectrogram (np.ndarray((num_frames, frame_length)) - spectrogram 
    
    The spectrogram should be expressed in decibels (20*log10(mstft)).
    np.amin(spectrogram) should be no smaller than np.amax(spectrogram)-60
    '''
    mstft = np.asarray(mstft)
    if not mstft.size:
        return np.empty(mstft.shape, dtype=float)
    peak = float(np.max(mstft))
    if peak == 0:
        # Silence has no reference peak; use a finite, uniform floor.
        return np.full(mstft.shape, -60.0)
    floor = 0.001 * peak
    spectrogram = 20 * np.log10(np.maximum(floor, mstft))
    # Enforce the 60 dB range even with floating-point rounding.
    return np.maximum(spectrogram, np.max(spectrogram) - 60)
