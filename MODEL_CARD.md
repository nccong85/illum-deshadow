# Model card: illum-deshadow 256, v1.0.0

| | |
|---|---|
| Task | Estimate the shading of a photographed document page |
| Architecture | U-Net, about 4.3 M parameters |
| Input | `[1, 3, 256, 256]` float32, BGR planes, 0..1. Resize the whole page with area averaging, ignoring aspect ratio |
| Output | `[1, 3, 256, 256]` float32 shading map, BGR planes |
| Use | `page / max(upsampled shading, 0.05)` |
| Licence | Weights: [CC BY-SA 4.0](models/LICENSE). Commercial licence without ShareAlike: [sales@pbsolutions.io](mailto:sales@pbsolutions.io) |

The tensor layout above is for the ONNX file. Read the input and output details of the TFLite file from the interpreter.

## Files

Checksums are in `models/SHA256SUMS`. On 7 real pages the TFLite fp16 output differed from ONNX by at most 6.3e-4.
The fp16 file failed on iOS with TensorFlow Lite 2.17. It works with LiteRT 2.3.0 and the XNNPACK delegate enabled
explicitly.

## Intended use

Shadow and uneven-light removal on photos of printed or handwritten pages, cropped to the page. It is not meant for
natural scenes or for forensic work, where changing pixel values is not acceptable.

## Evaluation and limits

See [README.md](README.md#results). Scores cover two small public test sets, 48 images in total.
