# 💪 ROBUSER

A robustness evaluation benchmarking procedure for Speech Emotion Recognition (SER) 💬

## 💁 Installation guidelines

- Install FFmpeg & libasound2-dev:

```
sudo apt install ffmpeg libasound2-dev
```

- Install using uv

```
uv venv -p python3.12
source .venv/bin/activate
uv pip install "git+https://github.com/BehavioralSignalTechnologies/ser_robustness.git@v0.2.0"
```

> The dependencies have been installed 👏

### 🏷️ Versions

Pin a version (a tag) rather than `main` or a commit; the changes of every version are in the
[CHANGELOG](./CHANGELOG.md). To be notified of new versions on GitHub: Watch → Custom → Releases.

- **v0.1.0** reproduces the paper's results.
- **v0.2.0** fixes the output normalisation of `content`, which changes the paper's `content` outputs for the files
  whose negative peak is larger than their positive one; the other corruptions' defaults are unchanged.

Outputs of `compression` depend on the ffmpeg / libopus build. v0.2.0 was tested with ffmpeg 6.1 and libopus 1.3.1
(Ubuntu 22.04 packages), numpy 1.26.4 and scipy 1.16.0.

## 📰 Documentation

Before running the dataset corruption scripts you first need to download the
required noise datasets and configure the respective parameters. For detailed
documentation on how to do this, please refer to:

- Supported [Corruption types](./docs/corruption_types.md)
- [Configuration](./docs/configuration.md) parameters for the corruptions

## 📑 Supported Datasets

Currently, **RobuSER** supports the:

- [IEMOCAP](https://sail.usc.edu/iemocap/iemocap_release.htm) dataset.

> More datasets will be added soon.

## 📈 Usage

**RobuSER** provides two main approaches for applying audio corruptions:

### 🎯 Method 1: Batch Dataset Corruption (`corrupt_dataset.py`)

This method applies the same corruption types and levels to all audio files in a dataset, based on a YAML configuration file.

1. Modify the `config.yml` to specify the corruption types and levels.
2. Then you can run the `corrupt_dataset.py` script

```
usage: corrupt_dataset.py [-h] -i INPUT -o OUTPUT [-f] [-s] [-d DATASET] [-c CONFIG]

Corrupt the dataset

optional arguments:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Path of the original dataset
  -o OUTPUT, --output OUTPUT
                        Path where the corrupted versions of the dataset will be saved
  -f, --force           Force overwrite the corrupted dataset if it already exists
  -s, --skip_copy       Skip copying the original dataset to the corrupted dataset path and only generate the corrupted wav files.
  -d DATASET, --dataset DATASET
                        Name of the dataset (e.g. iemocap)
  -c CONFIG, --config CONFIG
                        Path to the YAML configuration for the corruptions
```

Example for IEMOCAP:

```
python3 -m robuser.dataset_corruption.corrupt_dataset -i <dataset_path> -o <output_path> -d iemocap
```

🚨 You can use the script to corrupt any directory (without any labels), by not providing a specific dataset with
the `-d` flag. Example:

```
python3 -m robuser.dataset_corruption.corrupt_dataset -i <dataset_path> -o <output_path> --skip_copy
```

The corrupted datasets will be saved in the specified output path.
The `robuser_config.yaml` file, with the corruption configuration, will be generated in the
corrupted dataset's root. Additionally, for certain types of corruptions, the `robuser_metadata.csv` file will also be
created.
This CSV file contains information about the applied corruptions for each original utterance, including, for instance,
the specific noise file
used for background noise corruption or the impulse response file used for impulse response corruption.


### 🎯 Method 2: Per-File Custom Corruption (`corrupt_dataset_per_file.py`)

This method allows you to apply **different corruption types and parameters to individual audio files** based on a CSV specification.

```
usage: corrupt_dataset_per_file.py [-h] -i INPUT [-f] [--info_output INFO_OUTPUT] [-w WORKERS]

Apply audio corruptions based on CSV specifications

optional arguments:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Path to the CSV file containing corruption specifications
  -f, --force           Force overwrite output files if they already exist
  --info_output INFO_OUTPUT
                        CSV with the labels and parameters applied to each output file
  -w WORKERS, --workers WORKERS
                        Number of parallel processes
```

#### CSV Format

The CSV file must contain the following columns:
- `audio_file_path`: Path to the input audio file
- `corruption_type`: Type of corruption (gaussian, compression, clipping_distortion, gain_transition, impulse_response, content, level, chain)
- `corruption_metadata`: JSON string with corruption parameters
- `output_file_path`: Path where the corrupted audio will be saved

#### Example CSV Content

```csv
audio_file_path,corruption_type,corruption_metadata,output_file_path
example.wav,content,"{""content_dataset_path"": ""datasets/ESC-50"", ""snr"": 10}",output/content_snr10.wav
example.wav,gaussian,"{""snr"": 10}",output/gaussian_snr10.wav
example.wav,gain_transition,"{""min_max_gain_db"": [-20.0,-10.0]}",output/gain_transition.wav
```

#### Corruption Metadata Examples

- **Gaussian noise**: `{"snr": 10}`
- **Compression**: `{"bit_rate": 16}`
- **Clipping distortion**: `{"max_percentile_threshold": 20}`
- **Gain transition**: `{"min_max_gain_db": [-40.0, -20.0]}`
- **Impulse response**: `{"ir_path": "/path/to/impulse/responses", "rt60_range": [0.1, 0.5]}`
- **Content noise**: `{"content_dataset_path": "/path/to/noise/dataset", "snr": 10}`
- **Level**: `{"mode": "rms", "rms_db": [-35, -15]}`
- **Chain** (several corruptions, one seed): `{"seed": 7, "steps": [{"type": "content", ...}, {"type": "level", "mode": "rms"}]}`

#### Labels: what each corruption applied

Every corruption returns what it applied (`run_with_info`), e.g. the measured SNR of `content`, the C50 / DRR / RT60
of `impulse_response`, the SDR of `clipping_distortion`, so the outputs can be used as regression targets. The
per-file mode writes them, one row per output file, to `--info_output` (default `corruption_info.csv`). An optional
`"seed"` in a row's `corruption_metadata` makes that row reproducible on its own (every random choice of the
corruption comes from it). See [Corruption types](./docs/corruption_types.md) for the options and returned fields.

```
python3 -m robuser.dataset_corruption.corrupt_dataset_per_file -i plan.csv --info_output info.csv --workers 16
```

#### Usage Example

```
python3 -m robuser.dataset_corruption.corrupt_dataset_per_file -i examples/example_corrupt_dataset_per_file.csv
```

You can also download the [examples.html](examples/examples.html) file, to listen to corrupted versions of 4
different (neutral, happy, sad, and angry) utterances.


## 📊 Evaluating the model predictions

For the supported annotated datasets, we also provide scripts to evaluate your model
predictions.
After you train your model, export the predictions to a CSV file with the following format:

```
filename,prediction
Ses01F_impro01_F000.wav,neutral
...
```

Then you can run the `evaluate.py` script:

```
usage: evaluate.py [-h] -csv PREDICTIONS -p DATA_PATH -d {iemocap}

Evaluate the model on the test set

optional arguments:
  -h, --help            show this help message and exit
  -csv PREDICTIONS, --predictions PREDICTIONS
                        Path to the predictions CSV file
  -p DATA_PATH, --data_path DATA_PATH
                        Path to the dataset
  -d {iemocap}, --dataset {iemocap}
                        Name of the dataset
```

Example for IEMOCAP:

```
python3 robuser.evaluation.evaluate -csv <predictions_path> -p <dataset_path> -d iemocap
```

## 📈 Robustness Evaluation

After you've evaluated your model on the corrupted datasets, you can calculate the Corruption Error (CE) and Relative
Corruption Error metrics.
Fill the `results/model_metrics.json` file with the error rate of your model on the clean and corrupted datasets, and then run
the `calculate_ce.py` script:

```
python3 robuser.evaluation.calculate_ce -b <baseline_metrics.json> -i results/model_metrics.json
```

Example for IEMOCAP:

```
python3 robuser.evaluation.calculate_ce -b results/iemocap_baseline_metrics.json -i results/model_metrics.json
```

The script will output the CE and relative CE metrics as defined in the section _Robustness evaluation_ of the paper.

## 📄 Errata: note on the paper

The paper,
[RobuSER: A Robustness Benchmark for Speech Emotion Recognition](https://doi.org/10.1109/ACII63134.2024.00030)
(ACII 2024), has two typos in the clean IEMOCAP results of the baseline model:

- Section V-C (page 224) gives the clean UA as 76.81%. The correct value is 78.81%, the one in Table II, from which
  every ∆UA% in that table is computed.
- Table III gives the clean error rate as 21.36%. The correct value is 21.64%: the paper defines the error rate as
  1 − WA, and the clean WA in Table II is 78.36%. `results/iemocap_baseline_metrics.json`, which `calculate_ce` uses
  for the relative CE, already holds 21.64.

## 📝 How to contribute

If you want to add support for a new dataset, please refer to the [CONTRIBUTING.md](./CONTRIBUTING.md) file.
Note that although this project is focused on SER, it can be used for any speech dataset/task such as speech
recognition, speaker recognition, etc.
