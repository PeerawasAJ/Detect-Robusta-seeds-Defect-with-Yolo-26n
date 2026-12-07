"""Day 3 inference and shared runtime; all local helpers are included."""
import sys
sys.dont_write_bytecode = True
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","4")


# ========================================================================
# coffee_mask_io.py
"""Mask and polygon routines inherited from Day 2."""
import math
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

CLASSES = ['black', 'broken', 'good', 'husk', 'immature', 'parchment', 'shell']

COLORS = [(70,95,220),(235,120,45),(65,165,95),(150,95,190),
          (190,175,35),(40,170,185),(220,80,145)]

def collect_images(path):
    if not path.exists():
        raise ValueError(f'Input not found: {path}')
    candidates = [path] if path.is_file() else path.rglob('*')
    images = sorted((p for p in candidates if p.is_file() and p.suffix.lower() in
                     {'.jpg','.jpeg','.png'}), key=lambda p:p.name.casefold())
    if not images:
        raise ValueError('Input contains no JPG/JPEG/PNG images')
    for attribute in ['name', 'stem']:
        if len({getattr(p,attribute).casefold() for p in images}) != len(images):
            raise ValueError('Input filenames and stems must be unique across subdirectories')
    return images

def native_region(raw, image_size):
    """Undo letterbox and project one bounding region, avoiding N full-size masks."""
    width,height=image_size
    mh,mw=raw.shape
    if (mh,mw)!=(height,width):
        gain=min(mw/width,mh/height)
        px,py=(mw-width*gain)/2,(mh-height*gain)/2
        left,top=round(px-.1),round(py-.1)
        right,bottom=round(mw-px+.1),round(mh-py+.1)
        raw=raw[top:bottom,left:right]
    if not raw.size or not np.any(raw):
        return None
    points=cv2.findNonZero(raw.astype('uint8'))
    x,y,w,h=cv2.boundingRect(points)
    if raw.shape==(height,width):
        return (x,y,x+w,y+h),raw[y:y+h,x:x+w]
    lh,lw=raw.shape
    x0,y0=max(0,x-1),max(0,y-1)
    x1,y1=min(lw,x+w+1),min(lh,y+h+1)
    sx,sy=width/lw,height/lh
    bx0,by0=max(0,math.floor(x0*sx)),max(0,math.floor(y0*sy))
    bx1,by1=min(width,math.ceil(x1*sx)),min(height,math.ceil(y1*sy))
    matrix=np.array([[sx,0,sx*(x0+.5)-.5-bx0],
                     [0,sy,sy*(y0+.5)-.5-by0]],dtype='float32')
    native=cv2.warpAffine(raw[y0:y1,x0:x1].astype('float32'),matrix,(bx1-bx0,by1-by0),
                          flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)>.5
    return (bx0,by0,bx1,by1),native

def masks_and_polygons(result, image_size, minimum_unclaimed_fraction=.25):
    width,height = image_size
    ids = np.zeros((height,width),'uint16')
    objects = []
    changes = dict(fragment_pixels_removed=0,hole_pixels_filled=0,detections_rejected=0,
                   overlap_duplicates_rejected=0)
    if result.masks is None:
        return ids, objects, changes
    scores = result.boxes.conf.cpu().numpy()
    if len(scores) != len(result.masks.data):
        raise ValueError('Model mask and box counts differ')
    for index in np.argsort(-scores,kind='stable'):
        raw = result.masks.data[int(index)].cpu().numpy() > .5
        projected=native_region(raw,image_size)
        if projected is None:
            changes['detections_rejected']+=1
            continue
        (x0,y0,x1,y1),raw=projected
        local_ids=ids[y0:y1,x0:x1]
        visible = (raw & (local_ids == 0)).astype('uint8')
        if int(visible.sum()) < minimum_unclaimed_fraction*int(raw.sum()):
            changes['detections_rejected'] += 1
            changes['overlap_duplicates_rejected'] += 1
            continue
        contours,_ = cv2.findContours(visible,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        if not contours:
            changes['detections_rejected'] += 1
            continue
        contour = max(contours,key=cv2.contourArea)
        filled = np.zeros(visible.shape,'uint8')
        cv2.drawContours(filled,[contour],-1,1,-1)
        polygon = contour.reshape(-1,2)
        # The required JSON allows one polygon. Explicitly clean fragmented
        # predictions rather than outputting a polygon inconsistent with PNG.
        # Never fill a hole occupied by an earlier higher-confidence instance.
        if len(polygon) < 3 or cv2.contourArea(contour) < 1 or np.any((filled > 0) & (local_ids > 0)):
            changes['detections_rejected'] += 1
            continue
        if len(objects) >= 65535:
            raise ValueError('Too many instances for uint16 mask')
        changes['fragment_pixels_removed'] += int(np.count_nonzero(visible & (filled == 0)))
        changes['hole_pixels_filled'] += int(np.count_nonzero(filled & (visible == 0)))
        number = len(objects)+1
        label = str(result.names[int(result.boxes.cls[int(index)])])
        if label not in CLASSES:
            raise ValueError(f'Unexpected model class: {label}')
        local_ids[filled > 0] = number
        objects.append(dict(id=number, **{'class':label}, polygon=(polygon+np.array([x0,y0])).tolist()))
    return ids,objects,changes

def save_outputs(stage, path, image, ids, objects):
    Image.fromarray(ids).save(stage/'seg_mask'/(path.stem+'.png'))
    rgb = np.array(image)
    for obj in objects:
        color = np.array(COLORS[CLASSES.index(obj['class'])])
        polygon = np.array(obj['polygon'],'int32')
        x,y,w,h = cv2.boundingRect(polygon)
        region = ids[y:y+h,x:x+w] == obj['id']
        patch=rgb[y:y+h,x:x+w]
        patch[region] = (.65*patch[region]+.35*color).astype('uint8')
        cv2.polylines(rgb,[polygon],True,tuple(int(v) for v in color),max(1,image.height//900))
        text=f"{obj['id']}:{obj['class']}"
        text_width=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,1,1)[0][0]
        scale=max(.3,min(1.,image.height/2000,max(w,50)/max(1,text_width)))
        cv2.putText(rgb,text,(x,max(15,y-5)),
                    cv2.FONT_HERSHEY_SIMPLEX,scale,(20,20,20),max(1,round(scale)),cv2.LINE_AA)
    Image.fromarray(rgb).save(stage/'vis'/(path.stem+'.jpg'),quality=92)


# ========================================================================
# ncnn_coffee_backend.py
"""Fixed 640x640 YOLO26n-seg NCNN FP32 inference, without importing PyTorch."""
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import ncnn


class CPUArray:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def numpy(self):
        return self.values


def suppress(rows, threshold, classes, max_det=300):
    """Class-aware NMS on raw xywh/class/mask output, matching the PT baseline."""
    scores = rows[:, 4:4+classes]
    labels = scores.argmax(axis=1)
    confidence = scores[np.arange(len(rows)), labels]
    selected = confidence > threshold
    rows, labels, confidence = rows[selected], labels[selected], confidence[selected]
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= rows[:, 2:4]/2
    boxes[:, 2:4] += boxes[:, :2]
    order = np.argsort(-confidence, kind='stable')
    # Ultralytics NMS offsets class boxes by max_wh=7680.
    shifted = boxes + labels[:, None].astype(np.float32)*7680
    areas = np.maximum(shifted[:, 2]-shifted[:, 0], 0)*np.maximum(shifted[:, 3]-shifted[:, 1], 0)
    kept = []
    while len(order) and len(kept) < max_det:
        index = int(order[0]); kept.append(index)
        other = order[1:]
        low = np.maximum(shifted[index, :2], shifted[other, :2])
        high = np.minimum(shifted[index, 2:], shifted[other, 2:])
        intersection = np.maximum(high-low, 0).prod(axis=1)
        overlap = intersection/np.maximum(areas[index]+areas[other]-intersection, 1e-7)
        order = other[overlap <= 0.7]
    kept = np.asarray(kept, dtype=np.int32)
    return boxes[kept], confidence[kept], labels[kept], rows[kept, 4+classes:]


class LazyMasks:
    """Decode one model-size mask at a time instead of an N x 640 x 640 stack."""
    def __init__(self, prototype, coefficients, boxes):
        self.prototype = prototype.reshape(32, -1)
        self.prototype_shape = prototype.shape[1:]
        self.height, self.width = (v*4 for v in self.prototype_shape)
        self.coefficients, self.boxes = coefficients, boxes

    def __len__(self):
        return len(self.boxes)

    def __getitem__(self, index):
        logits = (self.coefficients[index] @ self.prototype).reshape(self.prototype_shape)
        expanded = cv2.resize(logits, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        raw = np.zeros((self.height, self.width), dtype=bool)
        x0, y0, x1, y1 = np.clip(np.ceil(self.boxes[index]), 0, [self.width,self.height,self.width,self.height]).astype(np.int32)
        if x1 > x0 and y1 > y0:
            raw[y0:y1, x0:x1] = expanded[y0:y1, x0:x1] > 0
        return CPUArray(raw)


class CoffeeNCNN:
    def __init__(self, directory, names, threads=4, shape=(640,640)):
        self.shape = tuple(shape)
        self.names = dict(enumerate(names))
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_vulkan_compute = False
        self.net.opt.use_fp16_packed = False
        self.net.opt.use_fp16_storage = False
        self.net.opt.use_fp16_arithmetic = False
        self.net.opt.use_bf16_storage = False
        directory = Path(directory).resolve()
        if self.net.load_param_mem((directory/'model.ncnn.param').read_text(encoding='utf-8')):
            raise ValueError('NCNN could not load model.ncnn.param')
        # An ASCII relative filename also works in Unicode Windows workspaces.
        previous = Path.cwd()
        try:
            os.chdir(directory)
            status = self.net.load_model('model.ncnn.bin')
        finally:
            os.chdir(previous)
        if status:
            raise ValueError('NCNN could not load model.ncnn.bin')
        self.input_names = list(self.net.input_names())
        self.output_names = sorted(self.net.output_names())
        if len(self.input_names) != 1 or len(self.output_names) != 2:
            raise ValueError('Unexpected NCNN graph input/output count')

    def preprocess(self, image):
        rgb = np.asarray(image)
        height, width = rgb.shape[:2]
        target_h, target_w = self.shape
        scale = min(target_h/height, target_w/width)
        size = (round(width*scale), round(height*scale))
        if size != (width, height):
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
        dw, dh = (target_w-size[0])/2, (target_h-size[1])/2
        rgb = cv2.copyMakeBorder(rgb, round(dh-.1), round(dh+.1), round(dw-.1), round(dw+.1),
                                 cv2.BORDER_CONSTANT, value=(114,114,114))
        return np.ascontiguousarray(rgb.transpose(2,0,1), dtype=np.float32)/255

    def predict(self, image, confidence=.25):
        sample = self.preprocess(image)
        with self.net.create_extractor() as extractor:
            if extractor.input(self.input_names[0], ncnn.Mat(sample)):
                raise ValueError('NCNN rejected model input')
            outputs = []
            for name in self.output_names:
                status, value = extractor.extract(name)
                if status:
                    raise ValueError('NCNN failed extracting '+name)
                outputs.append(np.array(value, copy=True))
        predictions, prototype = outputs
        h, w = self.shape
        anchors = sum((h//stride)*(w//stride) for stride in [8,16,32])
        if predictions.shape == (1,43,anchors):
            predictions = predictions[0]
        if prototype.shape == (1,32,h//4,w//4):
            prototype = prototype[0]
        if predictions.shape != (43,anchors) or prototype.shape != (32,h//4,w//4):
            raise ValueError(f'Unexpected model outputs: {predictions.shape}, {prototype.shape}')
        if not all(np.isfinite(value).all() for value in [predictions,prototype]):
            raise ValueError('NCNN returned nonfinite model outputs')
        boxes, scores, labels, coefficients = suppress(predictions.T, confidence, 7)
        masks = SimpleNamespace(data=LazyMasks(prototype,coefficients,boxes)) if len(boxes) else None
        return SimpleNamespace(names=self.names, masks=masks,
                               boxes=SimpleNamespace(conf=CPUArray(scores), cls=labels))


class CoffeeModels:
    """Use the original stride-aligned rectangle where a matching export exists."""
    def __init__(self, weights, variants, names, threads=4):
        self.models = {tuple(v['shape']): CoffeeNCNN(weights/v['model_file'],names,threads,v['shape']) for v in variants}
        if (640,640) not in self.models:
            raise ValueError('Missing square NCNN fallback model')

    def shape_for(self,image):
        width,height=image.size
        gain=min(640/width,640/height)
        rw,rh=round(width*gain),round(height*gain)
        shape=(rh+(640-rh)%32,rw+(640-rw)%32)
        return shape if shape in self.models else (640,640)

    def predict(self,image,confidence=.25):
        return self.models[self.shape_for(image)].predict(image,confidence)


# ========================================================================
# coffee_engine.py
"""Resident NCNN inference for the organizer's per-image HTTP pipeline."""
import hashlib
import io
import json
import os
from pathlib import Path
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
import cv2
from PIL import Image,ImageOps

class CoffeeEngine:
    def __init__(self,weights):
        weights=Path(weights).resolve()
        config=json.loads((weights/'config.json').read_text(encoding='utf-8'))
        if config.get('backend')!='ncnn' or config.get('classes')!=CLASSES or config.get('imgsz')!=640:
            raise ValueError('The integration client requires the validated seven-class NCNN 640 weights')
        self.confidence=float(config.get('confidence',.25))
        self.minimum=float(config.get('minimum_unclaimed_fraction',.25))
        threads=int(config.get('cpu_threads',4))
        if not 0<self.confidence<1 or not 0<=self.minimum<=1 or not 1<=threads<=64:
            raise ValueError('Invalid inference configuration')
        variants=config['models']
        if len(variants)!=3 or {tuple(v['shape']) for v in variants}!={(640,640),(640,480),(480,640)}:
            raise ValueError('Expected the three validated NCNN graph shapes')
        for variant in variants:
            folder=(weights/variant['model_file']).resolve()
            if not folder.is_relative_to(weights):raise ValueError('Model path outside weights')
            if set(variant['files_sha256'])!={'model.ncnn.param','model.ncnn.bin','metadata.yaml'}:
                raise ValueError('Missing model checksum entries')
            for name,digest in variant['files_sha256'].items():
                file=(folder/name).resolve()
                if not file.is_relative_to(folder) or hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
                    raise ValueError('Model checksum mismatch')
        cv2.setNumThreads(1)
        self.network=CoffeeModels(weights,variants,CLASSES,threads)

    def warmup(self):
        for (height,width),network in self.network.models.items():
            network.predict(Image.new('RGB',(width,height),(114,114,114)),self.confidence)

    def predict_bytes(self,content):
        start=time.perf_counter()
        with Image.open(io.BytesIO(content)) as original:
            image=ImageOps.exif_transpose(original).convert('RGB')
        result=self.network.predict(image,self.confidence)
        ids,objects,changes=masks_and_polygons(result,image.size,self.minimum)
        latency=max(0,int(round((time.perf_counter()-start)*1000)))
        return image,ids,objects,changes,latency


# ========================================================================
# infer.py
"""Day 3: local seven-class instance masks, polygons, and per-image MQTT JSON."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
import cv2
from PIL import Image, ImageOps

def summary(name, objects, latency):
    counts=dict.fromkeys(CLASSES,0)
    for obj in objects:
        counts[obj['class']]+=1
    total=sum(counts.values())
    return dict(image=name,latency_ms=int(round(latency)),counts=counts,
                defect_ratio=(total-counts['good'])/total if total else 0.0)

def run(args):
    paths=collect_images(args.input)
    out,weights,inp=args.out.resolve(),args.weights.resolve(),args.input.resolve()
    if args.out.is_symlink():
        raise ValueError('Symlink output is not supported')
    for protected in [weights,inp]:
        if out==protected or out.is_relative_to(protected) or protected.is_relative_to(out):
            raise ValueError('Input, weights, output must be separate')
    # A fresh result folder prevents mixing runs or deleting unrelated user files.
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output must be empty; choose a fresh --out')
    config=json.loads((weights/'config.json').read_text(encoding='utf-8'))
    confidence=float(config.get('confidence',.25))
    minimum=float(config.get('minimum_unclaimed_fraction',.25))
    if config['classes']!=CLASSES or not 0<confidence<1 or not 0<=minimum<=1:
        raise ValueError('Invalid class map or thresholds')
    cv2.setNumThreads(1)
    if config['backend']=='ncnn':
        for variant in config['models']:
            folder=(weights/variant['model_file']).resolve()
            if not folder.is_relative_to(weights): raise ValueError('Model outside weights')
            for name,checksum in variant['files_sha256'].items():
                file=(folder/name).resolve()
                if not file.is_relative_to(folder) or hashlib.sha256(file.read_bytes()).hexdigest()!=checksum:
                    raise ValueError('Model checksum mismatch')
        network=CoffeeModels(weights,config['models'],CLASSES,int(config.get('cpu_threads',4)))
        predict=lambda image: network.predict(image,confidence)
    elif config['backend']=='pytorch':
        runtime=out.parent/'.day3_runtime'
        for key in ['YOLO_CONFIG_DIR','MPLCONFIGDIR','TORCH_HOME']:
            (runtime/key).mkdir(parents=True,exist_ok=True)
            os.environ.setdefault(key,str(runtime/key))
        os.environ['YOLO_AUTOINSTALL']='false'
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2)
        path=(weights/config['model_file']).resolve()
        if not path.is_relative_to(weights) or not path.is_file(): raise ValueError('Invalid model file')
        network=YOLO(str(path),task='segment')
        if set(network.names.values())!=set(CLASSES): raise ValueError('Wrong model classes')
        predict=lambda image: network.predict(image,imgsz=640,conf=confidence,device='cpu',verbose=False)[0]
    else:
        raise ValueError('Unknown backend')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.day3-',dir=out.parent) as temporary:
        stage=Path(temporary)
        for folder in ['seg_mask','vis','mqtt']: (stage/folder).mkdir()
        records=[]
        for path in paths:
            start=time.perf_counter()
            with Image.open(path) as source:
                image=ImageOps.exif_transpose(source).convert('RGB')
            result=predict(image)
            ids,objects,changes=masks_and_polygons(result,image.size,minimum)
            save_outputs(stage,path,image,ids,objects)
            # Includes read, preprocessing, model, polygon generation and PNG/overlay writes.
            elapsed=(time.perf_counter()-start)*1000
            message=summary(path.name,objects,elapsed)
            (stage/'mqtt'/(path.stem+'.json')).write_text(json.dumps(message),encoding='utf-8')
            records.append(dict(image_name=path.name,objects=objects))
            print(f'{path.name}: {len(objects)} beans, {elapsed:.1f} ms; {changes}',flush=True)
        (stage/'predictions.json').write_text(json.dumps(records,separators=(',',':')),encoding='utf-8')
        out.mkdir(exist_ok=True)
        for file in stage.iterdir(): shutil.move(str(file),str(out/file.name))
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['input','weights','out']: p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    try: run(a)
    except Exception as exc:
        print('ERROR:',exc,file=sys.stderr)
        return 1
    return 0

if __name__=='__main__': raise SystemExit(main())
