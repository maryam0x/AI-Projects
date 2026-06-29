---

# Team Information
**Team Name:** أفضل تمور

**Institution:** Umm Al-Qura University 
**Team Members:**
- Riham Hussein Wan-Deraman, Computer Science and Artificial Intelligence Department
- Maryam Ayman Ajabnoor, Computer Science and Artificial Intelligence Department
- Sara Saeed Al-Ghamdi, Data Science Department
- Farah Maher Bukhari, Software Engineering Department

---

# Overview

The objective of this challenge was to classify 13 varieties of Saudi organic dates from images; a complex fine-grained visual classification problem, given the high inter-class visual similarity between certain date varieties.

Our final pipeline is based on a fine-tuned **ConvNeXt-Base** architecture pretrained on **ImageNet-22k**, achieving a strong generalization performance on the Private Leaderboard. The solution combines layer-wise learning rate decay, Mixup augmentation, Stochastic Weight Averaging (SWA), Test-Time Augmentation (TTA), and careful regularization tuning to deliver robust classification on unseen test data.

---

# Implementation Environment

The solution was implemented in Python using PyTorch and the `timm` library:

- **timm** for loading pretrained ConvNeXt architectures
- **PyTorch** for model training, optimization, and inference
- **Pandas & NumPy** for data handling
- **Scikit-learn** for stratified splitting
- **Hardware:** Kaggle GPU T4

**Key Configuration:**
Image Size: 224×224 | Batch Size: 32 | Epochs: 80 | Base LR: 3e-4

---

# Data Preprocessing & Validation Strategy

**Image Preprocessing:**
Images were resized to 256×256 and stored on disk. During training, a `RandomCrop(224)` was applied on-the-fly to introduce spatial diversity without distorting the texture features critical for date classification.

**Augmentation Strategy (Training Only):**
Augmentations were carefully selected based on the visual nature of date images:
- `RandomHorizontalFlip(p=0.5)` — valid since dates appear in both orientations
- `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02)` — simulates natural lighting variation
- `RandomGrayscale(p=0.05)` — encourages texture-based rather than color-only learning

---

# Training & Inference Strategy

**Backbone — ConvNeXt-Base (ImageNet-22k):**
ConvNeXt-Base pretrained on ImageNet-22k (`convnext_base.fb_in22k_ft_in1k`) was selected over smaller variants. The 22k pretraining provides richer feature representations across 22,000 categories, which transfers well to fine-grained agricultural classification.

**Layer-wise Learning Rate Decay:**
Rather than applying a uniform learning rate, we assigned progressively higher learning rates to deeper layers:

```python
{"params": model.stem.parameters(),      "lr": base_lr * 0.008},
{"params": model.stages[0].parameters(), "lr": base_lr * 0.02},
{"params": model.stages[1].parameters(), "lr": base_lr * 0.05},
{"params": model.stages[2].parameters(), "lr": base_lr * 0.2},
{"params": model.stages[3].parameters(), "lr": base_lr * 0.5},
{"params": model.head.parameters(),      "lr": base_lr},
```

This preserves the general low-level features learned during pretraining while allowing task-specific adaptation in the upper layers.

**Mixup Augmentation (α=0.4):**
Training images were blended in pairs with soft labels, preventing the model from memorizing specific training examples and forcing it to learn smoother decision boundaries:

```python
x̃ = λ·x₁ + (1-λ)·x₂ ,  ỹ = λ·y₁ + (1-λ)·y₂
```

**Regularization:**
- `weight_decay=0.05` -> determined through iterative experimentation to be the optimal value; higher values (0.15) over-regularized the model, lower values (0.02) led to overfitting
- `drop_path_rate=0.4` -> stochastic depth for additional regularization
- Gradient clipping (`max_norm=1.0`) for training stability

**LR Scheduling — Warmup + Cosine Annealing:**
A 5-epoch linear warmup followed by cosine annealing prevented instability in early training and allowed smooth convergence toward a stable minimum.

**Stochastic Weight Averaging (SWA):**
SWA was applied from epoch 55 onward, averaging model weights across the final training epochs to find a flatter, more generalizable minimum in the loss landscape.

**Test-Time Augmentation (TTA × 8):**
During inference, each test image was evaluated 8 times — once with a center crop and 7 times with random crops and horizontal flips. Softmax probabilities were averaged across all passes, reducing prediction variance and yielding a free accuracy boost.

---

# Results

| Configuration | Public Score | Hidden Score
|--------------|-------------|-------------|
| ConvNext-Tiny (our baseline) | 0.860 | 0.852 |
| ConvNext-Base + basic fine-tuning | 0.898 | 0.865 |
| **ConvNext-Base + optimal regularization (final)** | **0.913** | **0.887** |

---

# Lessons Learned — What Didn't Work

**1. Aggressive Augmentation:**
`RandomVerticalFlip` and `RandomRotation(15)` initially seemed reasonable but caused the model to learn unrealistic orientations, hurting test performance. Their removal improved generalization.

**2. Over-regularization:**
Increasing `weight_decay` to 0.15 and `label_smoothing=0.1` simultaneously over-constrained the model on our small dataset, reducing accuracy. Tuning one regularizer at a time was critical.

**3. EfficientNetV2-M Ensemble:**
An ensemble with EfficientNetV2-M was attempted but degraded performance; the weaker second model pulled predictions away from the stronger ConvNext's decisions.

**4. Not Submitting the SWA Model & Misjudging the ConvNeXt-Large Configuration — A Missed Opportunity:**

These were our two most significant strategic mistakes.

First, throughout the competition we consistently submitted predictions from the **final epoch model** rather than the **SWA model**. Our analysis revealed that with `weight_decay=0.05`, the SWA model outperformed the final model. By not systematically evaluating and submitting the SWA model across all configurations, we likely left performance on the table — particularly on the Private Leaderboard where generalization matters most.

Second, and more critically, we trained a **ConvNeXt-Large** configuration with `weight_decay=0.03` that achieved a Public Score of **0.90343**. We chose not to submit it as our final entry, reasoning that our ConvNeXt-Base configuration's Public Score of **0.913** was clearly superior. However, this reasoning proved flawed; the Private (Hidden) Leaderboard told a different story. The ConvNeXt-Large model achieved a Hidden Score of **0.89483**, while our submitted ConvNeXt-Base model scored lower on the same hidden set. This reveals a classic overfitting-to-public-leaderboard trap: the higher Public Score did not generalize as well to the unseen Private set. The ConvNeXt-Large with moderate regularization (`weight_decay=0.03`) had actually learned more robust features that transferred better to new data, despite appearing weaker on the Public set.

The key lesson: **a higher Public Score does not guarantee a higher Private Score**

---

# Acknowledgements

We would like to thank the organizers of the SODA Challenge and Umm Al-Qura University for providing this valuable opportunity to tackle a real-world Saudi agricultural classification problem.

---
