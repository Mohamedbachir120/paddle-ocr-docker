from fastapi import FastAPI, UploadFile, File
import numpy as np
from PIL import Image
import io
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()
ocr = None


def get_ocr():
    global ocr
    if ocr is None:
        logger.info("Initializing PaddleOCR...")
        from paddleocr import PaddleOCR
        ocr = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            use_gpu=False,
            show_log=False
        )
        logger.info("PaddleOCR ready!")
    return ocr


def parse_result(result):
    """Parse OCR result — handles both v2 and v3 output formats"""
    parsed = []

    if not result:
        return parsed

    # PaddleOCR v2 format: result[0] = list of [bbox, (text, conf)]
    # PaddleOCR v3 format: result is an object with .rec_texts, etc.

    try:
        # Try v2 format first
        if isinstance(result, list) and result[0] is not None:
            for line in result[0]:
                if isinstance(line, (list, tuple)) and len(line) == 2:
                    bbox = line[0]
                    text = line[1][0]
                    conf = line[1][1]
                    parsed.append({
                        "bbox": bbox,
                        "text": str(text),
                        "confidence": round(float(conf), 4)
                    })
    except (IndexError, TypeError, KeyError):
        pass

    # Try v3 format if v2 didn't work
    if not parsed:
        try:
            # v3 returns generator of Result objects
            if hasattr(result, '__iter__'):
                for item in result:
                    if hasattr(item, 'rec_texts'):
                        for i, text in enumerate(item.rec_texts):
                            entry = {"text": str(text)}
                            if hasattr(item, 'rec_scores') and i < len(item.rec_scores):
                                entry["confidence"] = round(float(item.rec_scores[i]), 4)
                            if hasattr(item, 'dt_polys') and i < len(item.dt_polys):
                                entry["bbox"] = item.dt_polys[i].tolist()
                            parsed.append(entry)
        except Exception as e:
            logger.warning(f"v3 parse attempt: {e}")

    return parsed


@app.get("/health")
def health_check():
    return {"status": "running"}


@app.get("/ready")
def ready_check():
    return {"ocr_loaded": ocr is not None}


@app.post("/ocr")
async def ocr_image(file: UploadFile = File(...)):
    try:
        engine = get_ocr()

        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Resize large images
        max_side = 2000
        w, h = image.size
        if max(w, h) > max_side:
            ratio = max_side / max(w, h)
            new_w, new_h = int(w * ratio), int(h * ratio)
            image = image.resize((new_w, new_h), Image.LANCZOS)
            logger.info(f"Resized: {w}x{h} → {new_w}x{new_h}")

        img_array = np.array(image)

        # Run OCR
        result = engine.ocr(img_array)
        logger.info(f"Raw result type: {type(result)}")

        parsed = parse_result(result)

        return {
            "filename": file.filename,
            "count": len(parsed),
            "results": parsed
        }

    except Exception as e:
        logger.error(f"OCR failed: {e}", exc_info=True)
        return {
            "filename": file.filename,
            "error": str(e),
            "results": []
        }