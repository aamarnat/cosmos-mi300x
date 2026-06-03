"""
Optional: install as sitecustomize.py to auto-apply patches on any Python startup.
Copy to: $(python -c "import site; print(site.getsitepackages()[0])")/sitecustomize.py
"""
from cosmos_rocm.patch_loader import apply_all_patches
apply_all_patches()
