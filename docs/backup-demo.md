# Backup Demonstration

These saved BiLSTM predictions come from a held-out font in the synthetic development run.
Checkpoint file `model-01cf6e9676da.keras`. The evaluation used 360 images.

| Input | Test sample | Reference | Saved prediction |
| --- | --- | --- | --- |
| [Crop](../assets/samples/about.png) | `gochihand-00-0000` | `about` | `about` |
| [Crop](../assets/samples/angle.png) | `gochihand-00-0004` | `angle` | `angle` |
| [Crop](../assets/samples/apple.png) | `gochihand-00-0005` | `apple` | `apple` |
| [Crop](../assets/samples/above.png) | `gochihand-00-0001` | `above` | `abowe` |
| [Crop](../assets/samples/after.png) | `gochihand-00-0002` | `after` | `atter` |

Open a crop, read its saved prediction, and show how a user could correct the text.
Use the results slide to connect the sample errors to CER and WER.

[Source prediction CSV](../experiments/public/synthetic/development/cnn_bilstm/predictions.csv)
