#!/usr/bin/env python3
"""
convert_model_to_onnx.py
Converts the Kaggle csi_multitask_model.keras to ONNX format
so onnxruntime can use it on the Raspberry Pi.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          '..', 'csi_multitask_model.keras')
onnx_output = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'csi_multitask_model.onnx')

print(f"Loading {model_path} ...")
model = tf.keras.models.load_model(model_path)

print("Input  shape :", model.input_shape)
print("Output shapes:", model.output_shape)
print("Output names :", [o.name for o in model.outputs])

# Install tf2onnx if needed
try:
    import tf2onnx
    import onnx
except ImportError:
    print("Installing tf2onnx and onnx ...")
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'tf2onnx', 'onnx'])
    import tf2onnx
    import onnx

spec = (tf.TensorSpec(shape=[None, 400, 30], dtype=tf.float32, name="input"),)
print("\nConverting to ONNX (opset 13) ...")
onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
onnx.save(onnx_model, onnx_output)
print(f"\nSaved: {onnx_output}")

# Quick verification
import onnxruntime as ort
import numpy as np
sess = ort.InferenceSession(onnx_output)
print("\n--- ONNX model verification ---")
for inp in sess.get_inputs():
    print(f"  Input  : {inp.name}  shape={inp.shape}  type={inp.type}")
for out in sess.get_outputs():
    print(f"  Output : {out.name}  shape={out.shape}  type={out.type}")

# Quick inference test with random data
dummy = np.random.randn(1, 400, 30).astype(np.float32)
outputs = sess.run(None, {"input": dummy})
print(f"\nTest inference outputs:")
print(f"  occupancy_out : {outputs[0][0][0]:.4f}")
print(f"  movement_out  : {outputs[1][0][0]:.4f}")
print(f"  hr_out (BPM)  : {outputs[2][0][0]:.4f}")
print("\nConversion complete!")
