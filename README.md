# Complete Guide to TorChange: PyTorch Change Detection Library

## What is TorChange?

TorChange is a unified change representation learning benchmark library built on PyTorch. It provides:

- **Out-of-box model implementations** for contemporary change detection algorithms
- **Optimized training utilities** like multi-GPU sync dice loss
- **Standard metrics** and score trackers with wandb support
- **Datasets** for remote sensing change detection benchmarking
- **Latest research** including zero-shot change detection, generative change models, and semantic change detection

The library is maintained by Zhuo Zheng (Stanford/Wuhan University) and uses the **EVer** (Earth Vision) engine as its default training framework.

## Table of Contents

1. **What is TorChange?**  
   – Brief intro to the library and its purpose.

2. **Installation & Setup**  
   – One‑liner `pip install torchange` (if available) or clone instructions.  
   – Environment setup (conda, dependencies).

3. **Architecture Overview**
    - Torchange and EVer folder structure.

4. **Quick Start: Zero‑Shot Change Detection**  
   – Minimal working example with `AnyChange`.

5. **Using Pretrained Models via `torch.hub`**  
   – How to load and run inference with hub models.

6. **Change Detection Datasets**  
   – Using built‑in loaders for WHU-CD, xBD, etc.

7. **Training with the EVer Engine**  
   – Explain the EVer config system and how to launch a training job.

8. **Model Zoo: From Basic to Advanced**  
   – Overview of available models (e.g., vanilla siamese, Changen2) and when to use them.

9. **Complete Training Pipeline Example**  
   – End‑to‑end script with data loading, model, training loop, and validation.

10. **Evaluation & Metrics**  
   – How to compute standard change detection metrics (F1, IoU, etc.) using `torchange` / EVer.

11. **Advanced: Changen2 Foundation Model**  
    – Fine‑tuning the Changen2 backbone on custom data.

12. **Integration with GeoAI for Geospatial Workflows**  
    – Combining TorChange with geospatial libraries (rasterio, GDAL, etc.) for real‑world pipelines.

13. **Tips & Best Practices**  
    – Practical advice for data preparation, model selection, avoiding common pitfalls.

14. **Sliding Window Inference for Large Satellite Images**  
    – Code to tile large images, run inference, and stitch results.

15. **Synchronized Augmentation Pipeline with Albumentations**  
    – Example of applying identical transforms to image pairs.

16. **Dataset Loaders: WHU-CD and xBD**  
    – Detailed usage of these specific loaders.

17. **Full Model Examples Using Real TorChange APIs**  
    – Showcasing different architectures with actual library calls.

18. **Training with `torchange`'s Built‑in Losses**  
    – Using specialized losses (e.g., contrastive, dice) out‑of‑the‑box.

19. **Complete EVer Config‑Based Training**  
    – A working config file and how to run it.

20. **Multi‑GPU DDP Training**  
    – Distributed training setup with code.

21. **ONNX Export and Inference**  
    – Export a trained model to ONNX and run inference in production.

22. **WandB + TensorBoard Logging**  
    – Integration examples for experiment tracking.

23. **`torchange` / EVer Metrics in Validation Loops**  
    – How to compute and log metrics during training.

24. **Changen2 Pretrained Backbone: Proper Fine‑Tuning Pipeline**  
    – Step‑by‑step fine‑tuning of Changen2 with a custom head.