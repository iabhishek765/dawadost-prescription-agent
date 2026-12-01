import os
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_DIR = os.path.join("models", "trocr_prescription_ft")


class ExplainablePrescriptionOCR:
    def __init__(self, model_dir: str = MODEL_DIR, confidence_threshold: float = 0.80):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.confidence_threshold = confidence_threshold

        if not os.path.exists(os.path.join(model_dir, "config.json")):
            raise FileNotFoundError(
                f"Fine-tuned TrOCR weights not found in '{model_dir}'. "
                "Please extract trocr_prescription_ft.zip into models/trocr_prescription_ft/ first."
            )

        self.processor = TrOCRProcessor.from_pretrained(model_dir)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            model_dir, attn_implementation="eager"
        ).to(self.device)
        self.model.eval()

    def detect_text_lines(self, image_pil: Image.Image):
        """
        Detects individual handwritten medicine rows using Horizontal Ink Projection Profiling:
        1. Masks out top clinic header (top 22%), bottom signature footer (bottom 14%), and
           left-margin curly brackets/notes (left 22%) so multi-row brackets never merge lines.
        2. Finds horizontal ink bands (peaks) separated by whitespace rows.
        3. Filters out pure dosage-timing sub-lines (e.g., '1 - 0 - 1 x 5 days') when needed
           and crops each medicine row cleanly.
        """
        img_rgb = np.array(image_pil.convert("RGB"))
        h, w, _ = img_rgb.shape

        # If image is already a single cropped word/line, return directly
        if h < 180 and w / max(h, 1) > 1.3:
            return [(0, 0, w, h)], [image_pil.convert("RGB")]

        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 14
        )

        # Remove only full-page printed horizontal dividers (> 60% of page width)
        full_line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.60), 1))
        printed_dividers = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, full_line_kernel)
        ink = cv2.subtract(thresh, printed_dividers)

        # Focus on the main Rx body region (exclude top header 23%, bottom footer 14%, and left margin brackets 22%)
        y_start, y_end = int(h * 0.23), int(h * 0.86)
        x_start, x_end = int(w * 0.22), int(w * 0.95)
        roi = ink[y_start:y_end, x_start:x_end]

        # Horizontal ink projection (count ink pixels per row)
        row_sums = np.sum(roi > 0, axis=1)
        # Smooth slightly to bridge small vertical gaps inside cursive letters
        smooth_sums = np.convolve(row_sums, np.ones(5) / 5.0, mode="same")
        ink_threshold = max(8, (x_end - x_start) * 0.015)

        in_band = False
        band_start = 0
        raw_bands = []
        for idx, val in enumerate(smooth_sums):
            if val > ink_threshold and not in_band:
                in_band = True
                band_start = idx
            elif val <= ink_threshold and in_band:
                in_band = False
                if idx - band_start >= 12:
                    raw_bands.append((band_start, idx))
        if in_band and (len(smooth_sums) - band_start) >= 12:
            raw_bands.append((band_start, len(smooth_sums)))

        boxes = []
        for b_top, b_bot in raw_bands:
            band_roi = roi[b_top:b_bot, :]
            col_sums = np.sum(band_roi > 0, axis=0)
            active_cols = np.where(col_sums > 0)[0]
            if len(active_cols) == 0:
                continue

            c_left = int(active_cols[0])
            c_right = int(active_cols[-1])
            bw = c_right - c_left
            bh = b_bot - b_top

            if bw < w * 0.12 or bh < 14:
                continue

            pad_x, pad_y = 8, 5
            x1 = max(0, x_start + c_left - pad_x)
            y1 = max(0, y_start + b_top - pad_y)
            x2 = min(w, x_start + c_right + pad_x)
            y2 = min(h, y_start + b_bot + pad_y)
            boxes.append((x1, y1, x2, y2))

        if not boxes:
            boxes = [(0, 0, w, h)]

        crops = [Image.fromarray(img_rgb[y1:y2, x1:x2]) for (x1, y1, x2, y2) in boxes]
        return boxes, crops

    def _generate_attention_heatmap(self, crop_pil: Image.Image, cross_attentions) -> Image.Image:
        """
        Extracts decoder cross-attention over ViT encoder image patches and blends a Jet
        heatmap onto the cropped handwriting line for visual explainability (XAI).
        """
        crop_rgb = np.array(crop_pil.convert("RGB"))
        ch, cw, _ = crop_rgb.shape

        if not cross_attentions:
            return crop_pil

        # Safely average every generation step's last decoder layer over all non-patch dims
        # so every vector has exact length = src_len (577 ViT tokens: 1 CLS + 24x24 patches)
        step_maps = []
        for step_attn in cross_attentions:
            if not step_attn:
                continue
            last_layer = step_attn[-1]
            if not isinstance(last_layer, torch.Tensor) or last_layer.ndim < 2:
                continue
            reduce_dims = tuple(range(last_layer.ndim - 1))
            patch_vec = last_layer.mean(dim=reduce_dims).detach().cpu().numpy()
            step_maps.append(patch_vec)

        if not step_maps:
            return crop_pil

        # Keep only vectors matching the modal source patch length (577)
        target_len = step_maps[0].shape[0]
        aligned_maps = [m for m in step_maps if m.shape[0] == target_len]
        patch_scores = np.mean(np.stack(aligned_maps, axis=0), axis=0)

        # Drop CLS token (index 0) -> remaining 576 patches form a 24x24 ViT spatial grid
        if len(patch_scores) == 577:
            patch_scores = patch_scores[1:]

        grid_size = int(np.sqrt(len(patch_scores)))
        if grid_size * grid_size == len(patch_scores):
            attn_grid = patch_scores.reshape(grid_size, grid_size)
        else:
            attn_grid = patch_scores.reshape(1, -1)

        attn_norm = (attn_grid - attn_grid.min()) / (attn_grid.max() - attn_grid.min() + 1e-8)
        heatmap_resized = cv2.resize(attn_norm.astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(crop_rgb, 0.58, heatmap_color, 0.42, 0)
        return Image.fromarray(overlay)

    def recognize_line(self, crop_pil: Image.Image) -> dict:
        """Runs fine-tuned TrOCR on a single cropped line and returns text, confidence, XAI heatmap, and HITL flag."""
        pixel_values = self.processor(crop_pil.convert("RGB"), return_tensors="pt").pixel_values.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                max_new_tokens=24,
                num_beams=1,
                output_scores=True,
                output_attentions=True,
                return_dict_in_generate=True,
            )

        pred_text = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0].strip()

        token_probs = []
        for step_logits in outputs.scores:
            probs = torch.softmax(step_logits, dim=-1)
            max_prob = probs.max(dim=-1).values.item()
            token_probs.append(max_prob)

        mean_confidence = float(np.mean(token_probs)) if token_probs else 0.0
        needs_verification = mean_confidence < self.confidence_threshold
        heatmap_img = self._generate_attention_heatmap(crop_pil, outputs.cross_attentions)

        return {
            "text": pred_text,
            "confidence": round(mean_confidence, 4),
            "needs_verification": needs_verification,
            "crop_image": crop_pil,
            "heatmap_image": heatmap_img,
        }

    def process_prescription(self, image_pil: Image.Image) -> dict:
        """Full Layer 1 pipeline: detects lines, runs TrOCR + XAI on each, and draws bounding boxes."""
        boxes, crops = self.detect_text_lines(image_pil)
        annotated = np.array(image_pil.convert("RGB")).copy()
        results = []

        for idx, (box, crop) in enumerate(zip(boxes, crops), start=1):
            line_res = self.recognize_line(crop)
            line_res["line_id"] = idx
            line_res["bbox"] = box
            results.append(line_res)

            x1, y1, x2, y2 = box
            color = (220, 53, 69) if line_res["needs_verification"] else (25, 135, 84)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                f"L{idx}: {line_res['text']} ({line_res['confidence']*100:.0f}%)",
                (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        return {
            "annotated_image": Image.fromarray(annotated),
            "lines": results,
        }