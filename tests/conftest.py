"""Run from the ComfyUI root: python -m pytest custom_nodes/<this folder>/tests -q --import-mode=importlib"""
import importlib.util
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACK.parents[1]))  # ComfyUI root, for comfy_api

spec = importlib.util.spec_from_file_location("temporal_mask_tools", PACK / "__init__.py", submodule_search_locations=[str(PACK)])
module = importlib.util.module_from_spec(spec)
sys.modules["temporal_mask_tools"] = module
spec.loader.exec_module(module)
