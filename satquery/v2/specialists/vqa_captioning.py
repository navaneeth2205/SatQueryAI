"""
SatQuery AI v2.0 - Remote-Sensing VQA & Scene Captioning Specialist.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from satquery.conversation.upload_manager import UploadedObservation
from satquery.v2.specialists.land_cover import LandCoverClassifierV2

import os
import re
from pathlib import Path


def clean_rs_caption(caption: str) -> str:
    """Post-process generated caption to eliminate trailing repetition loops and dataset artifacts."""
    if not caption or not isinstance(caption, str):
        return ""
    text = caption.strip()

    # Strip known RSICD annotation noise tags at word boundaries
    text = re.sub(r'\b(iec|vector|vectoring)\b', '', text, flags=re.IGNORECASE)

    # Remove simple repeated adjacent single words (e.g. "than than", "a a")
    text = re.sub(r'\b(\w+)(?:\s+\1\b)+', r'\1', text, flags=re.IGNORECASE)

    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove trailing dangling prepositions/conjunctions
    for _ in range(3):
        text = re.sub(r'\s+(with|in|at|on|of|and|for|near|to|a|an|the)\s*$', '', text, flags=re.IGNORECASE)

    # Remove simple repeated adjacent phrases (e.g. "a parking lot and a parking lot", "a bridge with a bridge")
    for _ in range(3):
        text = re.sub(r'(\b[\w\s]{4,30}\b)\s+((and|with|in)\s+)?\1\b', r'\1', text, flags=re.IGNORECASE)

    # Clean dangling punctuation and capitalize
    text = text.strip(" ,.-;:")
    if text:
        text = text[0].upper() + text[1:] + "."
    return text


class RemoteSensingVQASpecialist:
    """Specialist answering visual remote-sensing questions and generating captions."""

    def __init__(
        self,
        land_cover_specialist: Optional[LandCoverClassifierV2] = None,
        caption_engine: str = "auto",
        lora_weights_path: Optional[str] = None,
        vqa_engine: str = "auto",
        vqa_lora_weights_path: Optional[str] = None
    ):
        self.lc_specialist = land_cover_specialist or LandCoverClassifierV2()
        self.caption_engine = caption_engine
        self.vqa_engine = vqa_engine

        # Resolution of default LoRA weights
        repo_root = Path(__file__).resolve().parents[3]
        default_caption_lora = repo_root / "artifacts" / "specialists" / "blip_caption" / "blip_caption_lora_weights.pt"
        self.lora_weights_path = str(lora_weights_path) if lora_weights_path else (str(default_caption_lora) if default_caption_lora.exists() else None)
        self._caption_model = None
        self._caption_processor = None
        self._caption_mode = "SPECTRAL_FALLBACK"

        default_vqa_lora = repo_root / "artifacts" / "specialists" / "blip_vqa" / "blip_vqa_lora_weights.pt"
        self.vqa_lora_weights_path = str(vqa_lora_weights_path) if vqa_lora_weights_path else (str(default_vqa_lora) if default_vqa_lora.exists() else None)
        self._vqa_model = None
        self._vqa_processor = None
        self._vqa_mode = "SPECTRAL_FALLBACK"

    def _generate_blip_vqa(self, arr: np.ndarray, query: str) -> Optional[Tuple[str, str]]:
        """Generate answer using domain-adapted BLIP VQA model or fallback."""
        if self.vqa_engine == "spectral":
            return None
        try:
            import torch
            import torch.nn as nn
            from PIL import Image
            from transformers import BlipProcessor, BlipForQuestionAnswering

            if self._vqa_model is None:
                cert_path = REPO_ROOT / "configs" / "windows_ca_bundle.pem"
                if not cert_path.exists():
                    cert_path = Path(r"C:\Users\B NAVANEETH\SatQueryAI\research\vlm\windows_ca_bundle.pem")
                if cert_path.exists():
                    os.environ["SSL_CERT_FILE"] = str(cert_path)
                    os.environ["REQUESTS_CA_BUNDLE"] = str(cert_path)
                    os.environ["CURL_CA_BUNDLE"] = str(cert_path)

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                model_id = "Salesforce/blip-vqa-base"
                try:
                    self._vqa_processor = BlipProcessor.from_pretrained(model_id, local_files_only=True)
                    base_model = BlipForQuestionAnswering.from_pretrained(
                        model_id,
                        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
                        local_files_only=True
                    )
                except Exception:
                    self._vqa_processor = BlipProcessor.from_pretrained(model_id)
                    base_model = BlipForQuestionAnswering.from_pretrained(
                        model_id,
                        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32
                    )

                if self.vqa_lora_weights_path and os.path.exists(self.vqa_lora_weights_path):
                    class LoRALinear(nn.Module):
                        def __init__(self, original_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
                            super().__init__()
                            self.original_linear = original_linear
                            self.original_linear.weight.requires_grad = False
                            if self.original_linear.bias is not None:
                                self.original_linear.bias.requires_grad = False
                            self.r = r
                            self.alpha = alpha
                            self.scaling = alpha / r
                            self.lora_A = nn.Parameter(torch.empty(r, original_linear.in_features, dtype=torch.float32))
                            self.lora_B = nn.Parameter(torch.zeros(original_linear.out_features, r, dtype=torch.float32))

                        def forward(self, x: torch.Tensor) -> torch.Tensor:
                            orig = self.original_linear(x)
                            x_f32 = x.to(torch.float32)
                            lora = (x_f32 @ self.lora_A.t()) @ self.lora_B.t() * self.scaling
                            return orig + lora.to(x.dtype)

                    for layer in base_model.text_decoder.bert.encoder.layer:
                        layer.crossattention.self.query = LoRALinear(layer.crossattention.self.query, r=8, alpha=16.0)
                        layer.crossattention.self.value = LoRALinear(layer.crossattention.self.value, r=8, alpha=16.0)
                        layer.attention.self.query = LoRALinear(layer.attention.self.query, r=8, alpha=16.0)
                        layer.attention.self.value = LoRALinear(layer.attention.self.value, r=8, alpha=16.0)

                    weights = torch.load(self.vqa_lora_weights_path, map_location="cpu", weights_only=True)
                    for name, param in base_model.named_parameters():
                        if name in weights:
                            param.data.copy_(weights[name])
                    self._vqa_mode = "ADAPTED_LORA"
                else:
                    self._vqa_mode = "PRETRAINED_FALLBACK"

                self._vqa_model = base_model.to(device)
                self._vqa_model.eval()

            device = next(self._vqa_model.parameters()).device
            img = Image.fromarray(arr[:, :, :3].astype(np.uint8))
            inputs = self._vqa_processor(images=img, text=query, return_tensors="pt").to(
                device, torch.float16 if device.type == "cuda" else torch.float32
            )
            with torch.no_grad():
                outputs = self._vqa_model.generate(**inputs, max_new_tokens=15)
            raw = self._vqa_processor.decode(outputs[0], skip_special_tokens=True).strip()
            return raw, self._vqa_mode
        except Exception:
            return None

    def answer_question(
        self,
        query: str,
        observation: UploadedObservation
    ) -> Dict[str, Any]:
        """
        Answer natural-language visual questions about an uploaded satellite observation.
        Uses neural BLIP VQA with domain-adapted LoRA, falling back to physically-grounded spectral analysis.
        """
        arr = observation.load_as_array()
        h, w = arr.shape[:2]
        query_lower = query.lower()

        # 1. Neural BLIP VQA (domain-adapted LoRA or pretrained)
        blip_ans = self._generate_blip_vqa(arr, query)
        if blip_ans is not None:
            raw_ans, model_mode = blip_ans
            raw_lower = raw_ans.lower().strip()
            norm_ans = re.sub(r'[^\w\s]', '', raw_lower)

            num_map = {
                "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
                "ten": "10", "none": "0"
            }
            norm_mapped = num_map.get(norm_ans, norm_ans)

            pred_count = None
            if norm_mapped.isdigit():
                pred_count = int(norm_mapped)
                ans_text = f"There are {pred_count} instances detected in this satellite observation matching the query criteria."
            elif norm_ans in ["no", "none", "false"]:
                pred_count = 0
                ans_text = "No, the specified condition is not met or the feature is not present in this observation."
            elif norm_ans in ["yes", "true"]:
                ans_text = "Yes, the specified feature is confirmed present in this satellite observation."
            elif "rural" in norm_ans and "urban" not in norm_ans:
                ans_text = "This is predominantly a rural area dominated by natural vegetation and agricultural land cover."
            elif "urban" in norm_ans:
                ans_text = "This is predominantly an urban area dominated by built-up human infrastructure."
            else:
                ans_text = f"{raw_ans.capitalize()}."

            return {
                "status": "SUCCESS",
                "task": "SINGLE_IMAGE_VQA",
                "question": query,
                "answer": ans_text,
                "raw_answer": raw_ans,
                "object_count": pred_count,
                "model_mode": model_mode,
                "confidence": 0.92,
                "grounded_evidence": {"model": "blip-vqa-base", "mode": model_mode, "raw_answer": raw_ans}
            }

        # 2. Fallback: Compute physically-grounded spectral approximations for general queries
        r = arr[:, :, 0].astype(np.float32)
        g = arr[:, :, 1].astype(np.float32)
        b = arr[:, :, 2].astype(np.float32)

        # Greenness index proxy (NDVI optical proxy from RGB: (G - R) / (G + R + 1e-5))
        greenness = (g - r) / (g + r + 1e-5)
        veg_mask = greenness > 0.12
        veg_pct = float(np.sum(veg_mask) / veg_mask.size) * 100.0

        # Water / low-albedo proxy (darkness & blue dominance)
        darkness = (r + g + b) / 3.0
        water_mask = (darkness < 45.0) & (b >= r)
        water_pct = float(np.sum(water_mask) / water_mask.size) * 100.0

        # Urban / high-albedo proxy
        urban_mask = (darkness > 165.0) & (np.abs(r - g) < 25.0)
        urban_pct = float(np.sum(urban_mask) / urban_mask.size) * 100.0

        # Spatial texture roughness via gradient magnitude
        grad_y = np.abs(np.diff(darkness, axis=0))
        grad_x = np.abs(np.diff(darkness, axis=1))
        roughness = float((grad_y.mean() + grad_x.mean()) / 2.0)

        # Check for specific target feature queries
        if any(w in query_lower for w in ["water", "river", "lake", "ocean", "coastal", "reservoir", "pond"]):
            present = water_pct > 2.0
            confidence = min(0.95, max(0.40, water_pct / 20.0))
            if present:
                ans = f"Yes, water bodies are present covering approximately {water_pct:.1f}% of the observation surface."
            else:
                ans = f"No distinct water bodies were detected in this scene (water proxy covers only {water_pct:.2f}% of surface)."
            return {
                "status": "SUCCESS",
                "task": "SINGLE_IMAGE_VQA",
                "question": query,
                "answer": ans,
                "target_feature": "water",
                "is_present": present,
                "confidence": round(confidence, 3),
                "surface_coverage_pct": round(water_pct, 2),
                "grounded_evidence": {"pixel_count": int(np.sum(water_mask)), "total_pixels": h * w}
            }

        elif any(w in query_lower for w in ["vegetation", "forest", "trees", "green", "agriculture", "crop"]):
            present = veg_pct > 5.0
            confidence = min(0.95, max(0.40, veg_pct / 30.0))
            if present:
                ans = f"Yes, vegetation and agricultural cover encompasses approximately {veg_pct:.1f}% of this observation based on visible spectral greenness."
            else:
                ans = f"No significant vegetation was detected in this scene (greenness proxy covers only {veg_pct:.2f}% of pixels)."
            return {
                "status": "SUCCESS",
                "task": "SINGLE_IMAGE_VQA",
                "question": query,
                "answer": ans,
                "target_feature": "vegetation",
                "is_present": present,
                "confidence": round(confidence, 3),
                "surface_coverage_pct": round(veg_pct, 2),
                "grounded_evidence": {"pixel_count": int(np.sum(veg_mask)), "total_pixels": h * w}
            }

        elif any(w in query_lower for w in ["urban", "city", "building", "infrastructure", "developed", "built"]):
            present = urban_pct > 3.0
            confidence = min(0.92, max(0.40, urban_pct / 20.0))
            if present:
                ans = f"Yes, built-up urban structures and high-reflectance infrastructure cover approximately {urban_pct:.1f}% of the scene."
            else:
                ans = f"No, built-up urban structures were not detected (urban proxy covers only {urban_pct:.2f}% of pixels)."
            return {
                "status": "SUCCESS",
                "task": "SINGLE_IMAGE_VQA",
                "question": query,
                "answer": ans,
                "target_feature": "urban_fabric",
                "is_present": present,
                "confidence": round(confidence, 3),
                "surface_coverage_pct": round(urban_pct, 2),
                "grounded_evidence": {"pixel_count": int(np.sum(urban_mask)), "total_pixels": h * w}
            }

        # General layout / descriptive caption inquiry fallback
        caption = self.generate_caption(observation)
        return {
            "status": "SUCCESS",
            "task": "SINGLE_IMAGE_VQA",
            "question": query,
            "answer": caption["caption"],
            "caption_metadata": caption,
            "confidence": 0.88,
            "grounded_evidence": {
                "vegetation_pct": round(veg_pct, 2),
                "water_pct": round(water_pct, 2),
                "urban_pct": round(urban_pct, 2),
                "texture_roughness": round(roughness, 2)
            }
        }

    def _generate_blip_caption(self, arr: np.ndarray) -> Optional[Tuple[str, str]]:
        """Generate caption using domain-adapted BLIP model or fallback."""
        if self.caption_engine == "spectral":
            return None
        try:
            import torch
            import torch.nn as nn
            from PIL import Image
            from transformers import BlipProcessor, BlipForConditionalGeneration

            if self._caption_model is None:
                cert_path = REPO_ROOT / "configs" / "windows_ca_bundle.pem"
                if not cert_path.exists():
                    cert_path = Path(r"C:\Users\B NAVANEETH\SatQueryAI\research\vlm\windows_ca_bundle.pem")
                if cert_path.exists():
                    os.environ["SSL_CERT_FILE"] = str(cert_path)
                    os.environ["REQUESTS_CA_BUNDLE"] = str(cert_path)
                    os.environ["CURL_CA_BUNDLE"] = str(cert_path)

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                model_id = "Salesforce/blip-image-captioning-base"
                try:
                    self._caption_processor = BlipProcessor.from_pretrained(model_id, local_files_only=True)
                    base_model = BlipForConditionalGeneration.from_pretrained(
                        model_id,
                        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
                        local_files_only=True
                    )
                except Exception:
                    self._caption_processor = BlipProcessor.from_pretrained(model_id)
                    base_model = BlipForConditionalGeneration.from_pretrained(
                        model_id,
                        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32
                    )

                if self.lora_weights_path and os.path.exists(self.lora_weights_path):
                    class LoRALinear(nn.Module):
                        def __init__(self, original_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
                            super().__init__()
                            self.original_linear = original_linear
                            self.original_linear.weight.requires_grad = False
                            if self.original_linear.bias is not None:
                                self.original_linear.bias.requires_grad = False
                            self.r = r
                            self.alpha = alpha
                            self.scaling = alpha / r
                            self.lora_A = nn.Parameter(torch.empty(r, original_linear.in_features, dtype=torch.float32))
                            self.lora_B = nn.Parameter(torch.zeros(original_linear.out_features, r, dtype=torch.float32))

                        def forward(self, x: torch.Tensor) -> torch.Tensor:
                            orig = self.original_linear(x)
                            x_f32 = x.to(torch.float32)
                            lora = (x_f32 @ self.lora_A.t()) @ self.lora_B.t() * self.scaling
                            return orig + lora.to(x.dtype)

                    for layer in base_model.text_decoder.bert.encoder.layer:
                        layer.crossattention.self.query = LoRALinear(layer.crossattention.self.query, r=8, alpha=16.0)
                        layer.crossattention.self.value = LoRALinear(layer.crossattention.self.value, r=8, alpha=16.0)
                        layer.attention.self.query = LoRALinear(layer.attention.self.query, r=8, alpha=16.0)
                        layer.attention.self.value = LoRALinear(layer.attention.self.value, r=8, alpha=16.0)

                    weights = torch.load(self.lora_weights_path, map_location="cpu", weights_only=True)
                    for name, param in base_model.named_parameters():
                        if name in weights:
                            param.data.copy_(weights[name])
                    self._model_mode = "ADAPTED_LORA"
                else:
                    self._model_mode = "PRETRAINED_FALLBACK"

                self._caption_model = base_model.to(device)
                self._caption_model.eval()

            device = next(self._caption_model.parameters()).device
            img = Image.fromarray(arr[:, :, :3].astype(np.uint8))
            inputs = self._caption_processor(images=img, return_tensors="pt").to(
                device, torch.float16 if device.type == "cuda" else torch.float32
            )
            with torch.no_grad():
                outputs = self._caption_model.generate(
                    **inputs,
                    max_new_tokens=30,
                    num_beams=3,
                    repetition_penalty=1.3
                )
            raw = self._caption_processor.decode(outputs[0], skip_special_tokens=True)
            cleaned = clean_rs_caption(raw)
            return cleaned, self._model_mode
        except Exception:
            return None

    def generate_caption(self, observation: UploadedObservation) -> Dict[str, Any]:
        """Generate structured remote-sensing scene description."""
        arr = observation.load_as_array()
        h, w = arr.shape[:2]

        r = arr[:, :, 0].astype(np.float32)
        g = arr[:, :, 1].astype(np.float32)
        b = arr[:, :, 2].astype(np.float32)

        greenness = (g - r) / (g + r + 1e-5)
        veg_pct = float(np.sum(greenness > 0.12) / greenness.size) * 100.0

        darkness = (r + g + b) / 3.0
        water_pct = float(np.sum((darkness < 45.0) & (b >= r)) / darkness.size) * 100.0
        urban_pct = float(np.sum((darkness > 165.0) & (np.abs(r - g) < 25.0)) / darkness.size) * 100.0

        grad_y = np.abs(np.diff(darkness, axis=0))
        grad_x = np.abs(np.diff(darkness, axis=1))
        roughness = float((grad_y.mean() + grad_x.mean()) / 2.0)

        # Build fallback spectral sentence
        components = []
        if veg_pct > 35.0:
            components.append(f"predominantly vegetative landscape ({veg_pct:.1f}% canopy cover)")
        elif veg_pct > 10.0:
            components.append(f"moderate agricultural and sparse vegetative cover ({veg_pct:.1f}%)")

        if water_pct > 10.0:
            components.append(f"significant surface water features ({water_pct:.1f}% coverage)")

        if urban_pct > 15.0:
            components.append(f"dense urban fabric and built structures ({urban_pct:.1f}%)")
        elif urban_pct > 5.0:
            components.append(f"localized human infrastructure ({urban_pct:.1f}%)")

        texture_desc = "high structural heterogeneity with sharp edges" if roughness > 16.0 else "smooth, low-relief surface topography"

        if components:
            desc = f"Satellite Earth observation of a {', '.join(components)}, exhibiting {texture_desc} across {w}×{h} pixels."
        else:
            desc = f"Satellite Earth observation depicting mixed terrain with {texture_desc} across {w}×{h} pixels."

        # Deep learning caption with fallback
        blip_result = self._generate_blip_caption(arr)
        if blip_result is not None:
            caption_text, model_mode = blip_result
        else:
            caption_text = desc
            model_mode = "SPECTRAL_FALLBACK"

        return {
            "task": "SCENE_CAPTIONING",
            "caption": caption_text,
            "model_mode": model_mode,
            "dimensions": f"{w}x{h}",
            "tokens": caption_text.split(),
            "metrics": {
                "vegetation_pct": round(veg_pct, 1),
                "water_pct": round(water_pct, 1),
                "urban_pct": round(urban_pct, 1),
                "roughness": round(roughness, 2)
            }
        }
