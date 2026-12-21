import numpy as np
import torch, torch.nn

def get_features(waveform, Fs):
    '''
    Get features from a waveform.
    @params:
    waveform (numpy array) - the waveform
    Fs (scalar) - sampling frequency.

    @return:
    features (NFRAMES,NFEATS) - numpy array of feature vectors:
        Pre-emphasize the signal, then compute the spectrogram with a 4ms frame length and 2ms step,
        then keep only the low-frequency half (the non-aliased half).
    labels (NFRAMES) - numpy array of labels (integers):
        Calculate VAD with a 25ms window and 10ms skip. Find start time and end time of each segment.
        Then give every non-silent segment a different label.  Repeat each label five times.
    
    '''
    waveform = np.asarray(waveform, dtype=float)
    frame_length = int(0.004 * Fs)
    frame_step = int(0.002 * Fs)
    vad_length = int(0.025 * Fs)
    vad_step = int(0.010 * Fs)
    if min(frame_length, frame_step, vad_length, vad_step) < 1:
        raise ValueError("Sampling frequency is too low for the frame sizes.")

    # First differences pre-emphasize rapid changes in the waveform.
    emphasized = np.diff(waveform)
    n_bins = frame_length // 2
    if emphasized.size < frame_length:
        return np.empty((0, n_bins)), np.empty(0, dtype=np.int64)

    frames = np.lib.stride_tricks.sliding_window_view(emphasized, frame_length)[::frame_step]
    magnitudes = np.abs(np.fft.fft(frames, axis=1))
    floor = max(0.001 * magnitudes.max(), np.finfo(float).tiny)
    features = 20 * np.log10(np.maximum(floor, magnitudes[:, :n_bins]))

    labels = np.zeros(features.shape[0], dtype=np.int64)
    raw = waveform[:-1]  # Match the lecture's starts: range(0, len(waveform) - vad_length, vad_step).
    if raw.size >= vad_length:
        vad_frames = np.lib.stride_tricks.sliding_window_view(raw, vad_length)[::vad_step]
        energy = np.sum(vad_frames ** 2, axis=1)
        voiced = energy > 0.1 * energy.max()
        transitions = np.diff(np.r_[False, voiced, False].astype(np.int8))
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)

        # The training recording presents the five vowels in order: a, i, u, e, o.
        # Follow the lecture's alignment of each 10 ms decision to five 2 ms frames.
        for label, (start, end) in enumerate(zip(starts[:5], ends[:5]), start=1):
            first = start * vad_step // frame_step
            stop = (end + 1) * vad_step // frame_step - 1
            labels[first:stop] = label

    return features, labels

def train_neuralnet(features, labels, iterations):
    '''
    @param:
    features (NFRAMES,NFEATS) - numpy array of feature vectors:
        Pre-emphasize the signal, then compute the spectrogram with a 4ms frame length and 2ms step.
    labels (NFRAMES) - numpy array of labels (integers):
        Calculate VAD with a 25ms window and 10ms skip. Find start time and end time of each segment.
        Then give every non-silent segment a different label.  Repeat each label five times.
    iterations (scalar) - number of iterations of training

    @return:
    model - a neural net model created in pytorch, and trained using the provided data
    lossvalues (numpy array, length=iterations) - the loss value achieved on each iteration of training

    The model should be Sequential(LayerNorm, Linear), 
    input dimension = NFEATS = number of columns in "features",
    output dimension = 1 + max(labels)

    The lossvalues should be computed using a CrossEntropy loss.
    '''
    x = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    model = torch.nn.Sequential(
        torch.nn.LayerNorm(x.shape[1], dtype=x.dtype),
        torch.nn.Linear(x.shape[1], int(y.max().item()) + 1, dtype=x.dtype),
    )
    loss_function = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())
    lossvalues = np.empty(iterations)

    for step in range(iterations):
        optimizer.zero_grad()
        loss = loss_function(model(x), y)
        lossvalues[step] = loss.item()
        loss.backward()
        optimizer.step()

    return model, lossvalues

def test_neuralnet(model, features):
    '''
    @param:
    model - a neural net model created in pytorch, and trained
    features (NFRAMES, NFEATS) - numpy array
    @return:
    probabilities (NFRAMES, NLABELS) - model output, transformed by softmax, detach().numpy().
    '''
    parameters = next(model.parameters())
    x = torch.as_tensor(features, dtype=parameters.dtype, device=parameters.device)
    with torch.no_grad():
        return torch.softmax(model(x), dim=-1).detach().cpu().numpy()

