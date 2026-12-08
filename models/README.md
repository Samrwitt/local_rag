# Bundled embedding model

`all-MiniLM-L6-v2/` is filled by `scripts/vendor_minilm.sh` (from your Hugging Face cache)
and copied into share zips / PyInstaller builds so first search works **offline**.

Do not commit the weight files. The vendor script / share builder creates them.
