# The Scenario

# A client sends you a CSV of raw image URLs with bounding boxes in COCO format. Your job:

#     Download metadata for each image (simulated via async).
#     Validate every annotation with Pydantic.
#     Convert bounding boxes to YOLO format with NumPy.
#     Export as JSONL and YOLO .txt files.
#     Generate a QA report (class distribution, confidence stats) with pandas.

import asyncio
import json 
import time 
from pathlib import Path 
from typing import Any 

import numpy as np
import pandas as pd 
from pydantic import BaseModel, Field, field_validator, ValidationError, model_validator

RAW_DATA = [
    {"image_id": "img_001", "url": "http://example.com/1.jpg", "label": "cat", "confidence": 0.95, "bbox": [10, 20, 50, 50]},
    {"image_id": "img_002", "url": "http://example.com/2.jpg", "label": "dog", "confidence": 0.82, "bbox": [5, 15, 80, 80]},
    {"image_id": "img_003", "url": "http://example.com/3.jpg", "label": "cat", "confidence": 0.91, "bbox": [0, 0, 30, 30]},
    {"image_id": "img_004", "url": "http://example.com/4.jpg", "label": "bird", "confidence": 0.88, "bbox": [100, 100, 20, 20]},
    {"image_id": "img_005", "url": "http://example.com/5.jpg", "label": "dog", "confidence": 0.75, "bbox": [20, 20, 40, 40]},
]

def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

class BoundingBox(BaseModel):
    x: float = Field(ge=0)
    y: float  = Field(ge=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)

    @model_validator(mode="before")
    @classmethod
    def handle_bbox_dimensions_list(cls, data: Any) -> Any:
        if isinstance(data, list) and len(data) == 4:
            return {'x': data[0], 'y': data[1], 'width': data[2], 'height': data[3]}
        return data

    def to_array(self) -> list[float]:
        return [self.x, self.y, self.width, self.height]

class Annotation(BaseModel):
    image_id: str
    url: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox

    @field_validator("label")
    @classmethod
    def check_label(cls, v) -> str:
        if not v:
            raise ValueError("label must not be empty",)
        else:
            return v

    def to_coco(self) -> dict:
        return {
            "image_id": self.image_id,
            "url": self.url,
            "confidence": self.confidence,
            "bbox": [self.bbox.x, self.bbox.y, self.bbox.width, self.bbox.height]
        }

async def fetch_image_metadata(image_id: str) -> dict:
    await asyncio.sleep(0.2) # simulated latency
    return {"image_id": image_id, "downloaded": True, "size_kb": 150}

async def download_all_metadata(image_ids: list[str]) -> list[dict]:
    start = time.time()
    requests = [fetch_image_metadata(image_id) for image_id in image_ids]
    results = await asyncio.gather(*requests)
    print(f'Downloaded metadata for {len(results)} images in {(time.time() - start):.2f}s')
    return results

def process_annotations(raw_records: list[dict]) -> tuple[list[Annotation], pd.DataFrame]:
    valid_annotations = []
    for record in raw_records:
        try:
            valid_annotations.append(Annotation(**record))
        except ValidationError as e:
            print(f"Warning: skipping invalid record for {record.get('image_id', '?')}: {e.errors()[0]['msg']}")
    print(f'Total valid annotations: {len(valid_annotations)}')
    df_input = [{
        'image_id': a.image_id,
        'label': a.label,
        'confidence': a.confidence,
        'x': a.bbox.x,
        'y': a.bbox.y,
        'width': a.bbox.width,
        'height': a.bbox.height
    } for a in valid_annotations]
    df = pd.DataFrame(df_input)
    return (valid_annotations, df)

def coco_to_yolo(coco_boxes: np.ndarray, img_w: float, img_h: float) -> np.ndarray:
    """
    coco_boxes: (N, 4) array of [x, y, w, h] in absolute pixels
    returns: (N, 4) array of [cx, cy, w, h] normalized 0-1
    """
    yolo = coco_boxes.copy()
    yolo[:, 0] = (coco_boxes[:, 0] + coco_boxes[:, 2] / 2) / img_w # cx
    yolo[:, 1] = (coco_boxes[:, 1] + coco_boxes[:, 3] / 2) / img_h # cy
    yolo[:, 2] = coco_boxes[:, 2] / img_w # w
    yolo[:, 3] = coco_boxes[:, 3] / img_h # h
    return yolo

def save_yolo(yolo_boxes: np.ndarray, annotations: list[Annotation], label_map: dict, path: Path) -> None:
    label_ids = [label_map[a.label] for a in annotations]
    lines = [f'{label_ids[i]} {box[0]} {box[1]} {box[2]} {box[3]}\n' for i, box in enumerate(yolo_boxes)]
    with open(path, 'w') as f:
        for l in lines:
            f.write(l)
    print(f'Saved YOLO labels to {path}')

def save_coco(annotations: list[Annotation], path: Path):
    with open(path, 'w') as f:
        for a in annotations:
            f.write(json.dumps(a.to_coco()) + '\n')
    print(f'Saved JSONL to {path}')

async def main():
    ids = [x["image_id"] for x in RAW_DATA]
    metadata = await download_all_metadata(ids) 
    (valid_annotations, df) = process_annotations(RAW_DATA)
    coco_boxes = np.array([a.bbox.to_array() for a in valid_annotations])
    yolo_boxes = coco_to_yolo(coco_boxes, 640, 480)
    path = ensure_dir(Path('output') / 'labels.txt')
    label_map = {"cat": 0, "dog": 1, "bird": 2}
    print('Class distribution:')
    print(df["label"].value_counts())
    print('Mean confidence:')
    print(df.groupby("label")["confidence"].mean())
    save_yolo(yolo_boxes, valid_annotations, label_map, path)
    path = ensure_dir(Path('output') / 'annotations.jsonl')
    save_coco(valid_annotations, path)
    path = ensure_dir(Path('output') / 'report.csv')
    report = df.groupby("label")["confidence"].agg(["mean", "count"]).reset_index()
    report.to_csv(path, index=False)
    print(f"Saved report to {path}")

asyncio.run(main())