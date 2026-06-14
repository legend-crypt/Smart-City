# CleanVision AI — Smart City Sanitation Monitor

A computer vision pipeline that classifies street-level images into three sanitation categories and optimizes the resulting model for CPU edge deployment using pruning, quantization, and torch script export.

## Task

Given an image of a street scene, predict one of three labels:

| Label     | Description                 |
| --------- | --------------------------- |
| `clean`   | No litter or waste visible  |
| `litter`  | Litter or scattered waste   |
| `recycle` | Recyclable material present |

## Dataset

| Split | Samples |
| ----- | ------- |
| Train | 3,782   |
| Dev   | 100     |
| Test  | 117     |

Images are resized to 224×224 and normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Training applies random rotation, horizontal flip, and color jitter for augmentation.

## Model

A ResNet-18 backbone (`QATResNet18`) rearranged to be quantization-aware:

- Conv-BN-ReLU patterns are placed inside `nn.Sequential` blocks so they can be fused in-place before quantization.
- Residual additions use `FloatFunctional` instead of `+` to support QAT-aware skip connections.
- Optional `QuantStub` / `DeQuantStub` wrappers for full static quantization.

Weights are initialized from the ImageNet-pretrained torchvision ResNet-18 via a key-remapping loader.

## Optimization Experiments

### 1. Unstructured Pruning (L1)

|              | Global Sparsity | Test Accuracy |
| ------------ | --------------- | ------------- |
| Base         | 0%              | 99.15%        |
| Pruned (50%) | 50%             | 33.33%        |

50% L1 unstructured pruning collapsed accuracy — the pruned weights reduce storage but do not yield wall-clock speedup without sparse kernel support, and the accuracy loss at this sparsity level is too large to be practical without re-training.

### 2. Dynamic INT8 Quantization (Linear layers only)

|              | Latency (ms/batch) | Accuracy |
| ------------ | ------------------ | -------- |
| FP32         | 457                | 99.15%   |
| INT8 dynamic | 459                | 99.15%   |

Quantizing only `nn.Linear` layers preserves accuracy perfectly but gives no measurable speedup on this model because the bottleneck is in the convolutional layers.

### 3. Quantization-Aware Training (QAT) + Static INT8

Full pipeline: fuse Conv-BN-ReLU → attach fake-quant observers → fine-tune 1 epoch → convert to real INT8.

|                 | Latency (ms/batch) | Model Size | Accuracy |
| --------------- | ------------------ | ---------- | -------- |
| FP32 base       | 660                | 42.72 MB   | 99.15%   |
| QAT INT8        | 525                | 10.85 MB   | 99.15%   |
| **Improvement** | **−20.5%**         | **−74.6%** | **0%**   |

QAT achieves the best result: 4× size reduction and 20% faster inference at no accuracy cost.

### 4. TorchScript Export

The model is serialized to `model_scripted.pt` using `torch.jit.script` for deployment outside the Python runtime.

```python
scripted = torch.jit.script(model.eval())
scripted.save("model_scripted.pt")

# Load and run anywhere
loaded = torch.jit.load("model_scripted.pt")
output = loaded(input_tensor)
```

TorchScript was chosen over ONNX because PyTorch eager-mode INT8 models (from `torch.quantization.convert`) cannot be exported to ONNX — ops such as `quantized::batch_norm2d` and `quantized::add` have no ONNX opset equivalents. TorchScript preserves the quantized kernels as-is and runs natively with the PyTorch C++ runtime (`libtorch`), making it suitable for mobile and embedded edge targets.

## Project Files

| File                           | Description                                               |
| ------------------------------ | --------------------------------------------------------- |
| `smart-city.ipynb`             | Main notebook — all experiments                           |
| `utils.py`                     | Model definition, training loop, evaluation, benchmarking |
| `street_classifier_weights.pt` | Pre-trained FP32 weights (starting point)                 |
| `best_model.pt`                | Best checkpoint saved during QAT fine-tuning              |
| `fine_tuned_qat_model.pt`      | Final QAT model before INT8 conversion                    |
| `quantized_int8_model.pt`      | Converted INT8 model state dict                           |
| `base_model_weights.pt`        | FP32 weights for size comparison                          |
| `int8_model_weights.pt`        | INT8 weights for size comparison                          |
| `model_scripted.pt`            | TorchScript-serialized model (generated on run)           |

## Requirements

```
torch
torchvision
onnx
tqdm
matplotlib
numpy
```

## Usage

Open `smart-city.ipynb` and run cells top to bottom. The notebook is self-contained — it trains, evaluates, and exports all models sequentially.
