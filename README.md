# Ink2Text AI

Ink2Text AI transcribes a cropped image of one English handwritten word into editable text. It runs locally or on Streamlit Community Cloud. Three Keras recognizers learn from word-level labels using CTC. A HOG + linear SVM baseline segments and classifies characters one by one.

The IAM benchmark requires registered access. The included synthetic development workflow uses font-rendered words and holds out complete font families. Check the experiment label before interpreting any result. The development checkpoints support lowercase English characters and serve as a pipeline demonstration for the font domain.

## Start the local app

Use 64-bit Python 3.11. TensorFlow requires an AVX-capable CPU. The default installation uses CPU on Windows and Linux. To train with NVIDIA acceleration on Linux or WSL2, replace `tensorflow-cpu` with the corresponding `tensorflow[and-cuda]` release in a separate training environment. Follow the [TensorFlow GPU setup](https://www.tensorflow.org/install/pip). Allow several GB for dependencies and more for IAM data and experiments. Full IAM training is substantially more demanding than the development experiment.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` in place of `python`. On Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`. From Recognition, select a checkpoint, choose a synthetic sample or upload PNG/JPEG, optionally crop, then select **Recognize handwriting**. Use **Ctrl+Enter** to apply edits before copying or downloading. The preprocessing preview can run with an image before a checkpoint is trained.

The repository includes four synthetic development checkpoints and a small sample gallery. On Community Cloud, upload only images you are comfortable sending to the app server. Run the app on your own computer for private images.

## Streamlit Community Cloud

An eligible maintainer with admin access to the repository can deploy `app.py` from the `main` branch using Python 3.11. The bundled synthetic checkpoints, sample images, and saved evaluations are ready to use in a fresh deployment. [Deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Community Cloud terms](https://streamlit.io/terms-of-use)

## IAM preparation

1. Request/register for access through the [official IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) and follow its use and redistribution terms.
2. Place the original official word-image archive and the ASCII metadata archive containing `forms.txt` and `words.txt` in a private directory. Filenames may vary. Use the actual downloaded paths in the following command. The importer accepts ZIP and tar variants.
3. Prepare the manifest.

```bash
python -m scripts.setup_dataset --archive path/to/words.tgz --archive path/to/ascii.tgz
python -m scripts.inspect_dataset --dataset data/iam --output experiments/private/iam-statistics.json
```

For already extracted files, place both ASCII files and the word PNG tree under `data/iam` and run `python -m scripts.setup_dataset`. A different location is supported with `--directory` during setup and `--dataset` during training and evaluation. The built-in dashboard inspects the default IAM and synthetic data locations.

The importer takes the writer ID from the form annotation. It excludes segmentation flags other than `ok`, malformed or missing records, unopenable or blank images, and duplicates. It hashes the cropped, polarity-normalized grayscale ink and drops all copies of duplicates with conflicting labels. This matches exact normalized pixels. Approximate duplicates from rescanning or rescaling require additional checks. With seed 342, writer groups are deterministically shuffled into approximately 70/15/15 partitions. The proportions apply to writer counts, so word counts can differ. This project split differs from any official IAM benchmark protocol unless the same writer assignment is independently confirmed. The test set can contain symbols unseen in training, which count as errors. The vocabulary is from training only. Unsupported or too-long training and validation labels are counted in the run metadata.

Keep `data/` and `experiments/private/` private. IAM prediction exports include reference labels and sample IDs. Include only materials allowed by the dataset terms in public submissions.

## Train and evaluate

```bash
python -m scripts.train --model all --profile quick
python -m scripts.evaluate --model all --profile quick
python -m scripts.train --model all --profile full
python -m scripts.evaluate --model all --profile full
```

Valid models are `baseline`, `cnn_lstm`, `cnn_bilstm`, and `cnn_bilstm_dropout`. Quick uses up to 3,000 samples per partition, full uses all eligible images, and smoke uses up to 96 per partition and two neural epochs. Use the same bounded subset for all four models with `--samples-per-split N` on **training**. Evaluation reads the same sampling arguments from each checkpoint. TensorFlow detects GPUs. CPU runs cap batches at 16. Each evaluation records dataset and test signatures, and comparison refuses to combine mismatched signatures.

The neural checkpoints contain Adam state. To continue a compatible previous run from its best validation epoch, use `python -m scripts.train --model cnn_bilstm --profile quick --epochs 12 --resume`. This restarts callback patience and shuffling from a new training session, so results can differ from an uninterrupted run.

The baseline fits isolated glyphs from the bundled SIL Open Font License handwriting fonts. The synthetic experiment restricts those fonts to the training groups. For IAM, the supplementary glyphs give genuine class labels without inferring character positions from IAM words. There is a domain gap between font glyphs and human handwriting. The baseline and neural models share the same evaluation word images. Segmentation merges touching letters and may split fragmented strokes.

## Reproduce the synthetic development experiment

```bash
python -m scripts.setup_dataset --source synthetic --variants 2
python -m scripts.train --dataset data/synthetic --model all --profile development
python -m scripts.evaluate --dataset data/synthetic --model all --profile development
python -m pytest -q
python -m scripts.smoke_test
```

This experiment checks generalization to one held-out font family. The split shares common English word labels across groups and includes some random character strings. Its results do not estimate accuracy on IAM or on uploaded handwriting. Use the included gallery and the saved [backup demonstration](docs/backup-demo.md) to reproduce the presentation independently of IAM access.

## Project layout

| Path | Contents |
| --- | --- |
| `app.py`, `src/interface.py`, `assets/` | Six app pages, display styles, licensed fonts, and sample images |
| `src/dataset.py`, `src/synthetic.py` | Archive import, dataset assembly, validation and split logic |
| `src/preprocessing.py`, `src/augmentation.py` | Shared inference pipeline and training-only transforms |
| `src/models/`, `src/vocabulary.py`, `src/decoding.py` | HOG + SVM, three CRNNs, CTC objective, vocabulary and decoding |
| `src/training.py`, `src/evaluation.py`, `src/metrics.py` | Training, checkpointing, matched evaluation and alignment |
| `scripts/`, `configs/`, `tests/` | Command entry points, YAML profiles and tests |
| `assets/models/` | Published synthetic development checkpoints |
| `data/`, `checkpoints/` | Generated local dataset manifests and training output |
| `experiments/public/` | Synthetic results, prediction CSVs and the comparison chart |
| `artifacts/`, `docs/` | Report, PowerPoint, methods and viva preparation |

## Troubleshooting

- **Missing writer metadata or manifest:** import the IAM ASCII archive as well as the image archive, or follow the complete synthetic workflow.
- **TensorFlow DLL error on Windows:** check 64-bit Python, AVX support, and the [Visual C++ requirements in TensorFlow’s installation guide](https://www.tensorflow.org/install/pip).
- **Excessive memory or run time:** use `quick` or a smaller, common `--samples-per-split` limit. The full profile streams images. The lighter profiles can cache small partitions.
- **Missing results for a new checkpoint:** evaluate it with the same dataset and profile. The interface verifies that the saved metrics belong to the checkpoint.
- **Poor or empty output:** crop to a high-contrast single word, use an IAM-trained checkpoint when available, and verify the transcription.
- **Model files:** load only your own or otherwise trusted checkpoints. The SVM uses joblib serialization.

Inference runs on the machine hosting the app. The application processes uploads in memory. Full pages, equations, Urdu and document formatting are outside scope. See the [theory guide](docs/theory.md) for formulas, examples and references. See [viva and presentation preparation](docs/viva.md) for speaking notes and source walkthrough. Project development and drafting used AI assistance.
