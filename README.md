# YOLO Reflectance Panel Detection 

This repository contains an instance segmentation pipeline designed to segment plots
on a winter wheat field trial using a custom  YOLO-v11m-seg (Jocher et al., 2024) model.
One image contains 6 plots as shown in the figure below, which is a segmented image from the test dataset.

<p align="center">
  <img src="test_img_result/date_9-6-2024_13.0.11_1_sample_plot_seg.png" alt="test_img" width="600">
</p>

The individual masks for the 6 plots can be found in the [test_img_result](test_img_result) folder.

The model was converted to the ONNX format which reduced the model size from 43.06MB to 22.57MB, reducing the computational
requirements.


## Final Model Results

### Validation Predictions vs. Ground Truth
To evaluate the model's performance on unseen data, here is a comparison between the ground truth labels and the model's actual predictions on a validation batch:

| Ground Truth (`val_batch0_labels.jpg`)                     | Model Predictions (`val_batch0_pred.jpg`)                     |
|------------------------------------------------------------|---------------------------------------------------------------|
| ![Ground Truth](runs/segment/train5/val_batch0_labels.jpg) | ![Model Predictions](runs/segment/train5/val_batch0_pred.jpg) |

### Training Metrics
The training logs show steady convergence and a strong mean Average Precision (mAP):

![Training Results](runs/segment/train5/results.png)

### Class Performance (Confusion Matrix)

![Confusion Matrix](runs/segment/train5/confusion_matrix.png) 

#### Performance Insights:
* **High Precision & Recall:** The model successfully detected all the valid panels (191 true positives), 
 demonstrating exceptional localization and classification capability.
* **Minimal False Negatives:** Only 1 plot was missed by the model (classified as background), proving strong reliability across the dataset.
* **Low Background Noise:** The model generated only 4 false positives (4 ghost detections) across the entire
validation set, demonstrating high robustness against background clutter.
Any such false positives are eliminated from the resulting mask sets by the downstream processing pipeline.


### Test Performance

* Test Data Precision: 0.999
* Test Data Recall: 0.979
* Test Data mAP 50-95: 0.817
* Test Data mAP 50: 0.993

