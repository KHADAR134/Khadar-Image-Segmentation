# Does preserving scene context help small objects?

`Khadar-scene-context-crops.ipynb` trains a five-class segmentation model (background, person, car, chair, clock) on crops centred on one annotated object at a time, and asks whether keeping more of the scene around that object helps the small objects when the model is later applied to whole images.

Three arms are compared. They differ only in the margin of the crop window, which is the window side divided by the longer side of the anchor object: tight, medium and wide. Every arm receives the same sequence of anchor objects, the same flips, the same network (ResNet-18 encoder with a U-Net decoder), the same loss and the same number of updates, and each arm is trained with three seeds. All models are scored on full test images at original resolution, with the annotated objects grouped into small, medium and large. A pretrained DeepLabV3 MobileNetV3 from torchvision is scored in the same way as an external reference.

## Data placement

The notebook needs two inputs.

1. `RMDS_segmentation_dataset_semA_2026.zip`, or its extracted content (`annotations.json` and the `images` folder).
2. The Gemini test images, either as a folder named `gemini` or as `Gemini-images.zip`. The images and `prompts.txt` are in the `gemini` folder of this submission, and `Gemini-images.zip` sits beside the notebook.

Put them next to the notebook, or in `/content` on Colab. If the notebook cannot find them on Colab it opens an upload prompt.

## Running on Google Colab

1. Open the notebook in Colab and choose Runtime, Change runtime type, T4 GPU.
2. Upload the dataset zip and `Gemini-images.zip` through the Files panel.
3. Choose Runtime, Run all.
4. The timing cell in section 6 prints the projected total run time before training starts. The expected runtime is the value printed by that cell. On a Tesla T4 it projected 57 min, and the recorded run took 58.6 minutes from the first cell to packaging, of which 54.3 min were training.
5. The last cell zips the `evidence` folder and starts the download of `context_margin_evidence.zip`.

`CLEAN_START = True` in the first code cell removes the `evidence` and `checkpoints` folders of an earlier session before anything runs. If the session drops during training, set it to `False` and run all again. Finished runs are then reused when their stored settings hash matches, and their epoch logs are printed again from the saved history.

To run outside Colab, install the packages in `requirements.txt` and run the notebook from a folder that contains the two inputs. A GPU is used when one is available, otherwise the CPU.

## Run order

The notebook is meant to be run top to bottom. Its sections are:

1. Settings and working folders
2. Data and labels built from the annotation file
3. Duplicate screen, 70/15/15 split and object size statistics
4. The context sampler, with a table of what its rules do to objects of each size and a figure of matched anchors
5. Model, loss weights and the shared anchor stream
6. Timing pilot and training of the nine runs
7. Convergence check
8. Selection on validation
9. Test scores on full images, accuracy by object size, paired bootstrap, pretrained comparator
10. Facts for the discussion, helped and hurt images, scale probe on validation
11. Inference function and Gemini images
12. Packaging

## Output files

Everything is written to `evidence/`.

| File | Content |
|---|---|
| `config.json`, `environment.json` | Settings of the run with their hash, package versions and GPU name |
| `duplicates.json` | Result of the difference-hash screen |
| `split_train_ids.json`, `split_val_ids.json`, `split_test_ids.json` | Image IDs of each split |
| `split_class_table.csv` | Images and pixel shares per class and split, and the share of each split's clock pixels held by one image |
| `eda_object_sizes_train.csv` | Training objects per class and size stratum |
| `sampler_geometry_train.csv` | Applied margin, floor and padding rates, object share of the crop and enlargement per arm and stratum |
| `class_weights.json` | Loss weights fitted on the training pixels |
| `anchor_schedule_digests.json` | Digest of the anchor sequence of each seed, shared by all arms |
| `timing_pilot.json` | Measured seconds per update and per validation pass, and the projected run time |
| `runs/<arm>_s<seed>/history.json` | Per-epoch log of a run (loss, learning rate, validation scores, seconds) |
| `runs/<arm>_s<seed>/val_confusion_per_image.npy` | Validation confusion matrices at the best epoch |
| `runs/<arm>_s<seed>/test_confusion_per_image.npz` | Test confusion matrices, one 5 x 5 matrix per image at original resolution |
| `convergence_table.csv` | Best epoch, late change of validation mIoU and clock epochs per run |
| `validation_by_run.csv`, `selection.json` | Validation scores and the selected arm and run |
| `selected_model.pt` | Weights of the selected run |
| `test_by_run.csv`, `test_by_arm_mean_sd.csv`, `test_class_metrics_by_arm.csv` | Test IoU, Dice, precision and recall |
| `test_object_scores.csv` | Recall and local IoU of every test object for every run |
| `test_accuracy_by_object_size.csv`, `test_local_iou_by_class_and_size.csv` | Accuracy by object size |
| `paired_bootstrap_contrasts.csv`, `paired_bootstrap_contrasts.json` | Differences between arms with bootstrap intervals and seed agreement |
| `comparator_table.csv`, `comparator_test_confusion_per_image.npz` | Scores of the pretrained comparator next to the three arms |
| `facts_per_class.csv`, `facts_per_image_small_objects.csv` | Per-class and per-image differences of the main contrast |
| `validation_scale_probe.csv` | Validation scores when the full image is rescaled before the network |
| `predictions/` | Output of the example call of the inference function |
| `gemini/`, `gemini_predicted_class_shares.csv` | Label map and overlay for every Gemini image, and the predicted class shares |
| `figures/` | All figures shown in the notebook |

The figures are `eda-object-size-by-class.png`, `eda-sampler-geometry.png`, `eda-matched-anchor-crops.png`, `training-curves.png`, `test-accuracy-by-object-size.png`, `test-helped-and-hurt-gallery.png`, `validation-scale-probe.png` and `gemini-predictions.png`.

## Inference on a new image

After the notebook has run, call the function defined in section 11:

```python
labels = predict_image("my_photo.jpg")
```

It applies the evaluation transform, returns the label map at the size of the original file (0 background, 1 person, 2 car, 3 chair, 4 clock) and writes `my_photo_labels.png` and `my_photo_overlay.png`, the second with a class legend, to `evidence/predictions/`. A different output folder can be given with `out_dir`. In a new session, run sections 1 to 5 first with `CLEAN_START = False` and keep `evidence/selected_model.pt` in place, then run the first cell of section 11.
