import numpy as np

def major_chord(f, Fs):
    '''
    Generate a one-half-second major chord, based at frequency f, with sampling frequency Fs.

    @param:
    f (scalar): frequency of the root tone, in Hertz
    Fs (scalar): sampling frequency, in samples/second

    @return:
    x (array): a one-half-second waveform containing the chord
    
    A major chord is three notes, played at the same time:
    (1) The root tone (f)
    (2) A major third, i.e., four semitones above f
    (3) A major fifth, i.e., seven semitones above f
    '''
    t = np.arange(int(Fs / 2)) / Fs
    ratios = 2 ** (np.array([0, 4, 7]) / 12)
    return np.cos(2 * np.pi * f * ratios[:, None] * t).sum(axis=0)

def dft_matrix(N):
    '''
    Create a DFT transform matrix, W, of size N.
    
    @param:
    N (scalar): number of columns in the transform matrix
    
    @result:
    W (NxN array): a matrix of dtype='complex' whose (k,n)^th element is:
           W[k,n] = cos(2*np.pi*k*n/N) - j*sin(2*np.pi*k*n/N)
    '''
    indices = np.arange(N)
    phase = 2 * np.pi * indices[:, None] * indices / N
    return np.cos(phase) - 1j * np.sin(phase)

def spectral_analysis(x, Fs):
    '''
    Find the three loudest frequencies in x.

    @param:
    x (array): the waveform
    Fs (scalar): sampling frequency (samples/second)

    @return:
    f1, f2, f3: The three loudest frequencies (in Hertz)
      These should be sorted so f1 < f2 < f3.
    '''
    x = np.asarray(x)
    if x.ndim != 1 or len(x) < 4:
        raise ValueError("Expected a 1-D waveform with at least four samples")

    # For real audio, negative-frequency bins mirror the positive ones.
    magnitudes = np.abs(np.fft.rfft(x))
    frequencies = np.fft.rfftfreq(len(x), d=1 / Fs)
    loudest = []
    for _ in range(3):
        index = np.argmax(magnitudes)
        loudest.append(float(frequencies[index]))
        magnitudes[index] = -np.inf
    return tuple(sorted(loudest))
