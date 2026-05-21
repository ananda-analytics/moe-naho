"""
@author: Ananda Francis
@file: data_pipeline.py: scrapes, separates, and preprocesses multilingual audio data into mel-spectrogram features for language classification
"""

from audio_separator.separator import Separator
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
from IPython.display import Audio
import os
from scipy.io.wavfile import write as write_wav
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
import random

# create a class object to store song information
class Song:
    '''
    purpose:
        store song information
    params:
        name: name of the song
        audio_vector: audio vector of the song
        lang: language of the song
        samplerate: sample rate of the song
        length: length of the song
    '''

    def __init__(self, name, audio_vector, lang, samplerate, length):
        self.name = name
        self.audio = audio_vector
        self.lang = lang
        self.samplerate = samplerate
        self.length = length


def process_song(separator, path, lang, sr=22050, clip_len=10):
    '''
    purpose:
        process a song and return a list of Song objects
    params:
        separator: separator object from the audio_separator library
        path: path to the song file
        lang: language of the song
        sr: sample rate (default: 22050)
        clip_len: length of the clip (default: 10)
    output:
        list of Song objects
    '''

    # separate vocals from background instrumentals
    output_names = {
        "Vocals": "vocals_output",
        "Instrumental": "instrumental_output",
    }
    output_files = separator.separate(path, output_names)

    # load song with the same samplerate as patois songs
    y, _ = librosa.load(output_files[1], sr=sr, mono=True)
    name = os.path.splitext(os.path.basename(path))[0].lower()

    # total duration in seconds
    duration = librosa.get_duration(y=y, sr=sr)
    center = duration / 2

    # find center 2-minute segment
    start = int((center - 120 / 2) * sr)
    end = int((center + 120 / 2) * sr)
    y = y[start:end]

    # split into 10-second clips (8 clips from 2-minute segment)
    clip_size = clip_len * sr
    clips = [y[i:i + clip_size] for i in range(0, len(y), clip_size) if len(y[i:i + clip_size]) == clip_size]

    # wrap into Song objects with appropriate split assignments
    return [Song(name, clip, lang, sr, clip_len) for clip in clips]


def sample_songs(mp3_files, languages, min_count):
    '''
    purpose:
        sample songs for each language to ensure class balance
    params:
        mp3_files: dictionary of Song objects by language
        languages: list of languages
        min_count: minimum number of songs to sample (based on the least number of songs in any language)
    output:
        dictionary of Song objects by language
    '''

    # sample songs for each language to ensure class balance
    for lang in languages:
        print(f"Sampling {min_count} songs for {lang} out of {len(mp3_files)}")
        song_list = mp3_files[lang]
        sampled_songs = random.sample(song_list, min_count)
        mp3_files[lang] = sampled_songs

    return mp3_files


def download_songs(languages):
    '''
    purpose:
        download songs for all languages
    params:
        languages: list of languages
    output:
        dictionary of Song objects by language
    '''

    # initialize variables
    separator = Separator()
    separator.load_model()
    mp3_files = {lang: [] for lang in languages}

    # count total number of files and clips per language
    total_files = sum(len([f for f in os.listdir(f'./dataset/{lang}') if f.endswith('.mp3')]) for lang in languages)
    processed = 0

    # process all files for each language
    for lang in languages:

        # count total number of clips per language
        clip_count = 0

        # get folder path for each language
        folder = f'./dataset/{lang}'

        # process all files in the folder
        for file in os.listdir(folder):
            if file.endswith('.mp3'):

                # get path to file
                path = os.path.join(folder, file)

                # process the song
                try:
                    clips = process_song(separator, path, lang, clip_len=10)
                    clip_count += len(clips)
                    mp3_files[lang].extend(clips)

                    # update progress
                    processed += 1
                    if processed % 50 == 0:
                        print(f"Processed {processed}/{total_files} files...")

                # handle errors during song processing
                except Exception as e:
                    print(f"Error processing {file}: {e}")

    # print completion message
    mp3_files_counts = {lang: len(mp3_files[lang]) for lang in languages}
    min_count = min(mp3_files_counts.values())
    print(f"Completed! Processed {processed} files, created {sum(mp3_files_counts.values())} clips total.")

    # return dictionary of Song objects
    sampled_songs = sample_songs(mp3_files, languages, min_count)
    return sampled_songs


# include UI to listen to songs before and after sampling to ensure there is no data corruption
def visualize_audio(audio_vector, sampling_rate=22050, seconds=None, out_dir=None):
    """
    purpose:
        visualize your 1D audio vector as playable audio
    params:
        audio_vector: 1D numpy array of raw audio data
        sampling_rate: sample rate of your audio
        seconds: number of seconds to play
        out_dir: directory to save WAV file (None = just display)
    output:
        None if just display, audio saved location if input provodied for out_dir
    """

    # play only a portion
    if seconds is not None:
        samples_to_play = int(seconds * sampling_rate)
        waveform = audio_vector[:samples_to_play]
    else:
        waveform = audio_vector

    # normalize to prevent clipping
    waveform = waveform / np.max(np.abs(waveform))

    # display the audio if no path is provided
    if out_dir is None:
        return Audio(waveform, rate=sampling_rate)

    # save the audio to a file
    os.makedirs(out_dir, exist_ok=True)
    audio_path = os.path.join(out_dir, "generated_audio.wav")

    # convert to 16-bit PCM for WAV file
    waveform_int16 = (waveform * 32767).astype(np.int16)
    write_wav(audio_path, sampling_rate, waveform_int16)
    return audio_path


def listen_to_songs(songs, languages, index=None):
    '''
    purpose:
        listen to a random song from each language
    params:
        songs: dictionary of Song objects by language
        languages: list of languages
        index: index of the song to listen to (default: None)
    output:
        None
    '''

    # listen to a random song from each language
    if index is None:
        random_index = random.randint(0, len(songs[languages[0]]) - 1)
    else:
        random_index = index
    for lang in languages:
        song = songs[lang][random_index]
        visualize_audio(song.audio)



def build_dataset(files):
    '''
    purpose:
        build a dataset from a list of Song objects
    params:
        files: list of Song objects to build the dataset from
    output:
        dictionary of features and labels for the dataset
    '''

    # intialize variables
    X, y = [], []
    curr_sr, down_sr = 22050, 12000
    hop_size = 256
    dft = 512
    mel_bins = 96


    for track in files:

        # downmix and downsample the signals to 12 kHz
        downsample = librosa.resample(y=track.audio, orig_sr=curr_sr, target_sr=down_sr)

        # extract Mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=downsample, sr=down_sr, hop_length = hop_size,
            n_fft = dft, n_mels=mel_bins
        )

        # convert to log scale (dB)
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)

        # add transposed matrix since RNN expect 3D input: samples, timesteps, features
        X.append(log_mel.T)
        y.append(track.lang)

    # convert to numpy arrays
    X = np.array(X)
    y = np.array(y)

    # encode targets
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    y_onehot = to_categorical(y_encoded)
    labels_inorder = list(encoder.classes_)

    print(f"Dataset shape: {X.shape}")
    print(f"Labels (In Order): {labels_inorder}")

    # split into train, validation and test sets
    x_train, x_eval, y_train, y_eval = train_test_split(
        X, y_onehot, test_size=0.4, random_state=42, stratify=y_encoded
    )
    y_eval_encoded = np.argmax(y_eval, axis=1)
    x_val, x_test, y_val, y_test = train_test_split(
        x_eval, y_eval, test_size=0.5, random_state=42, stratify=y_eval_encoded
    )

    # store preprocessed data
    data = {
        'labels_inorder': labels_inorder,
        'train_features': x_train, 'train_labels': y_train,
        'val_features': x_val, 'val_labels': y_val,
        'test_features': x_test, 'test_labels': y_test
    }

    print(f"Train set: {x_train.shape}")
    print(f"Validation set: {x_val.shape}")
    print(f"Test set: {x_test.shape}")

    return data


def main():

    # download songs for all languages
    languages = ['patois', 'mandarin', 'english', 'spanish', 'hindi', 'pidgin']
    downloaded_songs = download_songs(languages)

    # listen to a random song from each language
    listen_to_songs(downloaded_songs, languages)

    # build dataset
    files = [song for lang in languages for song in downloaded_songs[lang]]
    data = build_dataset(files)

    # save data as a file to load for analysis
    np.savez_compressed(
        "./language_dataset.npz",
        labels_inorder=data['labels_inorder'],
        train_features=data["train_features"],
        train_labels=data["train_labels"],
        val_features=data["val_features"],
        val_labels=data["val_labels"],
        test_features=data["test_features"],
        test_labels=data["test_labels"]
    )

if __name__ == "__main__":
    main()