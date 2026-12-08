# Bundled embedding model

`all-MiniLM-L6-v2-onnx/` is produced by `scripts/vendor_minilm_onnx.sh`
(export from the HF MiniLM snapshot) and copied into share zips / PyInstaller
builds so first search works **offline** without torch.

Runtime loads `model.onnx` via onnxruntime (same vectors as the old torch path).
Optional: set `SHELF_EMBED_QUANT=1` to use the smaller `model.int8.onnx`.

Do not commit the weight files. The vendor / export script creates them.

Legacy `all-MiniLM-L6-v2/` (safetensors) is only needed on the **builder**
machine to run the export — it is not required at runtime.
