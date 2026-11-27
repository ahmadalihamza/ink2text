# Presentation and Viva Preparation

## Three minute introduction

**0:00–0:45. Problem and scope.** People often have useful information in handwritten notes that they cannot search, edit, or copy directly. Our project, Ink2Text AI, takes an image of one cropped English word and turns it into editable plain text. The tool runs on the user's machine. We chose a single word because it lets us study recognition without adding page layout or line detection.

**0:45–1:30. How the recognizer works.** We convert the image to grayscale, identify the ink, resize while preserving proportions, and pad to the model’s input size. A CNN learns spatial stroke patterns. We treat the image width as time and use an LSTM to model the sequence. The main model is bidirectional, so it can use context to the left and right. CTC sums alignments between image steps and the known word during training. We can train with whole-word labels without marking each letter.

**1:30–2:15. How we compare models.** We train three neural architectures and include a HOG + SVM baseline that segments the word into apparent characters. We compare exact word accuracy and character and word error rates on the same held-out samples. Precision, recall, F1 and the confusion matrix come from aligning predicted and reference characters. We use a fixed seed, group real IAM samples by writer when available, and apply augmentation only in training.

**2:15–3:00. Evidence and limitations.** Show the results slide and name the evaluated data domain before stating figures. The development experiment uses licensed handwriting fonts and holds out whole font families. IAM evaluation requires the official dataset. In the application we can inspect a real CNN activation, see the decoder’s time steps, and correct or download the output. This system can misread unfamiliar or connected handwriting. A user’s review is part of the workflow.

## Slide speaking notes

| Slide | What to say |
| --- | --- |
| 1 | Introduce the team, CSC-342, the project’s title, and the intended use on a local computer. |
| 2 | Describe a cropped word and name two practical difficulties such as touching letters and unfamiliar writing styles. |
| 3 | Walk from selecting an image to exporting verified text. Explain why inference stays local. |
| 4 | Describe IAM as the intended human-writing dataset and identify the separate licensed-font development run. Explain why one writer belongs to one partition. |
| 5 | Follow an image through the canvas, CNN features, width-to-time transform, recurrent network and decoder. Explain why pooling preserves width in the last block. |
| 6 | Use `b b e blank e` to explain that repeated letters require a separating blank, then contrast one-direction and two-direction context as the specific experimental variable. |
| 7 | Explain the common held-out test IDs, training-only augmentation, validation checkpoint selection and the baseline’s isolated glyphs. |
| 8 | Read two measured metrics from the slide. Explain what a character deletion means and the domain of the data. A single run does not establish that dropout generalizes better. |
| 9 | Run the demonstration below. If time is short, show the transcription, one feature map, and the saved prediction record. |
| 10 | Explain the next evidence needed for human handwriting and why every transcription needs review. |

## Five minute application demo

1. **0:00–0:40.** Launch Streamlit, show Dashboard, identify the active model and name the dataset shown next to its results.
2. **0:40–1:40.** Open Recognition. Choose one of the verified synthetic gallery crops described in [the backup demo](backup-demo.md), or upload a PNG. Toggle crop and explain that a word occupying the crop is easier for the model to read.
3. **1:40–2:25.** Select the main BiLSTM and click Recognize. Read the actual prediction. Edit a character or correct a deliberate typing mistake, open Copy text and use the copy icon, then download TXT.
4. **2:25–3:30.** Open AI Processing Lab and select the same sample. Show the padded image, a CNN activation, and the change from image width to time. Pick an example with repeated letters to describe CTC.
5. **3:30–4:30.** Open Model Comparison. Identify the test set and check a same-image prediction with another architecture. Show one exact and one incorrect example via Training & Analytics.
6. **4:30–5:00.** Explain the data limitations and what would be required to report IAM performance. If the live app cannot launch, use the saved evidence in the backup demo.

## Source walkthrough

- `scripts/setup_dataset.py` parses CLI options and calls `src/dataset.py` or `src/synthetic.py`.
- `src/dataset.py` maps IAM forms to writers, validates and hashes images, and builds disjoint writer splits.
- `src/preprocessing.py` loads valid PNG/JPEG images, extracts the ink region and makes the model tensor. `src/augmentation.py` applies small training-only changes.
- `src/vocabulary.py` maps text to class IDs. `src/models/ctc.py` checks targets and computes loss. `src/decoding.py` collapses greedy paths.
- `src/models/crnn.py` builds all three neural variants using shared CNN and recurrent definitions. `src/models/baseline.py` fits the isolated-character SVM and segments word images during inference.
- `src/training.py` builds batches, logs training and checkpoints by validation loss. `src/inference.py` loads each artifact and runs prediction or activation tracing.
- `src/metrics.py` aligns text. `src/evaluation.py` writes matched evaluation artifacts and plots.
- `app.py` defines navigation. `src/interface.py` connects controls to real inference and experiment artifacts.
- `tests/` exercises preprocessing, data splits, serialization, CTC and metrics. `scripts/smoke_test.py` tests the complete experimental flow for four models.

## Viva questions and answers

1. **What problem does the project solve?** It converts one cropped English handwriting image into text that a user can review and export.
2. **Why limit the image to one word?** Page and line localization are distinct problems and require additional models, labels and evaluation.
3. **What is an ANN?** A sequence of trainable transformations that learns to map inputs to outputs by minimizing a loss.
4. **What is a convolutional kernel?** A small matrix of learned weights reused over positions to respond to local patterns.
5. **Why use grayscale?** Stroke intensity supplies the main recognition cue and one channel reduces computation.
6. **Why preserve the aspect ratio?** Anisotropic resizing stretches or compresses strokes and changes their shape.
7. **What does polarity normalization do?** It uses the border brightness to infer whether the original has dark or light ink and makes the output high ink intensity on low background.
8. **Why pad on a fixed canvas?** Training batches and the neural model expect a uniform shape. Padding preserves the aspect ratio.
9. **What does ReLU compute?** It returns zero for negative inputs and passes positive inputs unchanged.
10. **What does max pooling preserve?** It keeps the strongest response in a small neighborhood while lowering spatial resolution.
11. **Why preserve width in the third pool?** Width becomes the sequence axis, so further pooling would remove time slots needed for longer words and repeats.
12. **What does batch normalization do?** It normalizes activations and learns scale and bias. At inference it uses running training estimates.
13. **What is a time step here?** One feature vector summarized from a band of original image columns.
14. **Why permute before reshaping?** The existing height and width axes must be swapped so each sequence element corresponds to one width position.
15. **What does the LSTM forget gate control?** It chooses how much of each previous memory value to retain.
16. **What does the LSTM input gate control?** It scales candidate memory before adding it to the cell.
17. **What does the LSTM output gate control?** It scales the portion of updated memory exposed as the hidden output.
18. **What does the BiLSTM add?** A second pass over the same image sequence from right to left. The model concatenates both directions.
19. **Why is bidirectionality suitable here?** The entire crop is available before recognition, so the model has access to future image columns.
20. **Why include dropout?** Its training-time random masks discourage dependence on individual recurrent output features.
21. **Why do you disable dropout during inference?** Evaluation uses the learned network deterministically with the standard scaled-activation convention.
22. **What is an output logit?** A real-valued class score before normalization.
23. **What does softmax produce?** A distribution over classes at a given time step. A time-step score alone does not measure whole-word correctness.
24. **What is CTC?** A sequence objective that adds the probabilities of all valid paths for a target transcription.
25. **Why is the CTC blank useful?** It absorbs unused time steps and separates neighboring occurrences of a repeated letter.
26. **What is the shortest valid alignment for `book`?** Five steps, with a blank between the two `o` outputs.
27. **Why collapse repeats before removing blanks?** Removing the blank first would merge two intentional letters, such as the two `e`s in `e blank e`.
28. **What is greedy decoding?** Pick the largest class logit at each step and collapse the resulting path using CTC rules.
29. **When might beam search help?** When several modest-probability paths for the same transcription outweigh the single greedy path.
30. **How is the vocabulary learned?** The project sorts unique characters from the chosen training labels and reserves index zero for the blank.
31. **What is Adam?** An optimizer that adjusts gradient steps using running first and second moments.
32. **Why select a checkpoint by validation loss?** Validation monitors how the learned model behaves on held-out training-time evidence, leaving the test set for final evaluation.
33. **What does early stopping do?** It ends fitting when validation loss fails to improve for the configured number of epochs.
34. **Why split by writer?** Words from the same writer share stroke habits. Writer grouping better measures generalization to unfamiliar handwriting.
35. **How do you handle pixel-identical duplicates?** Hash exact cropped normalized ink, remove duplicates, and keep contradictory labels out of all partitions.
36. **Why augment training only?** The model benefits from more variation while the validation and test measurements retain an unchanged input distribution.
37. **What is HOG?** A vector of local edge-orientation histograms normalized in spatial blocks.
38. **What does the SVM do?** It classifies a glyph’s HOG vector using learned margins and reconstructs a word from the ordered predictions.
39. **Where did the baseline get character labels?** It rendered individual known characters using the licensed supplementary fonts.
40. **What breaks column-projection segmentation?** Connected characters can appear in one occupied range, while separated parts of one character can form multiple ranges.
41. **What is an edit alignment?** One optimal sequence of character pairings and gaps that explains how the prediction differs from the reference.
42. **How do you calculate CER?** Sum character edits across the test set and divide by the total number of reference characters.
43. **When is WER equal to one minus word accuracy?** For an isolated reference word and a prediction containing at most one token.
44. **How are insertions and deletions shown?** The aligned confusion matrix inserts a gap in the reference for an insertion and in the prediction for a deletion.
45. **How do precision and recall react to an extra letter?** An insertion contributes a false positive, lowering precision while leaving the recall denominator unchanged.
46. **What evidence supports synthetic development results?** All four saved checkpoint evaluations use the same held-out font images and retain per-image predictions. Real handwriting needs its own study.
47. **How do you measure latency?** Warm up once, then time image preprocessing and prediction for a single test image at a time. Model loading is outside the timer.
48. **Does low training loss mean the model works on IAM?** It means the model fits its training domain. IAM performance requires held-out IAM writers and actual evaluation.
49. **How are uploads handled?** The local Streamlit session holds the bytes for preprocessing and inference. The application does not write uploaded images to disk.
50. **What is the original contribution here?** An implemented, explainable pipeline and reproducible comparison of four recognizers for the same word-recognition task.
51. **Why might WER and CER tell different stories?** A single wrong letter causes a word-level error even when most characters in that word are correct.
52. **How did AI assist the work?** It helped develop code, tests, documentation and academic artifacts. The team should verify the implementation and findings and follow the instructor’s disclosure requirements.

See [theory and references](theory.md) for equations and worked examples.
