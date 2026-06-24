"""
@author: Lochana Marasinghe
@date: 2/27/2026
@description:

 Do following before running this script:

 .pt to onnx conversion command:
# yolo export model=models/plot-segmentation-best.pt format=onnx  device=CPU simplify=True

 Then preprocess before quantization
 python -m onnxruntime.quantization.preprocess --input models/plot-segmentation-best.onnx --output models/plot-segmentation-best_preprocessed.onnx


"""

from onnxruntime.quantization import quantize_dynamic, QuantType

input_model = "models/plot-segmentation-best_preprocessed.onnx"
output_model = "models/plot-segmentation-best_int8.onnx"

quantize_dynamic(
    model_input=input_model,
    model_output=output_model,
    weight_type=QuantType.QInt8  # INT8 weights
)

print("Quantized model saved:", output_model)