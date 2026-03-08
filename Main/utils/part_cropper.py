#part_cropper.py
import os
from PIL import Image
from ultralytics import YOLO

class PartCropper:
    def __init__(self, model_path='/app/PartCropper/weights1.pt'):
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"❌ 部位検出モデルの読み込みに失敗しました: {e}")
            self.model = None

    def detect_and_create_part_variants(self, fullbody_image_pil):
        """
        部位を検出し、処理バリエーションを生成して、
        PIL Imageオブジェクトのリストとして返すジェネレータ関数。
        """
        if self.model is None: return

        results = self.model(fullbody_image_pil, verbose=False, conf=0.5)
        result = results[0]
        bboxes, class_ids, class_names = result.boxes.xyxy, result.boxes.cls, self.model.names
        
        counters = {'body': 1, 'face': 1}

        for i in range(len(bboxes)):
            part_name = class_names[int(class_ids[i])]
            bbox = tuple(map(int, bboxes[i].tolist()))
            cropped_part = fullbody_image_pil.crop(bbox)
            
            target_part, variants = None, []
            
            if 'body' in part_name:
                target_part = 'body'
                w, h = cropped_part.size
                variants = [
                    cropped_part, 
                    cropped_part.resize((int(w*1.2), int(h*1.2))).crop((int(w*0.1), int(h*0.1), int(w*1.1), int(h*1.1))), 
                    cropped_part.crop((0, 0, w//2, h)), 
                    cropped_part.crop((w//2, 0, w, h))
                ]
            elif any(p in part_name for p in ['face', 'ear', 'horn']):
                target_part = 'face'
                if 'face' in part_name:
                    w, h = cropped_part.size
                    variants = [cropped_part, cropped_part.crop((0, 0, w, h//2))]
                else:
                    variants = [cropped_part]
            
            if not target_part: continue

            print(f"\n検出ラベル'{part_name}'を'{target_part}'として処理します。 -> {len(variants)}種類のバリエーションを生成。")
            for variant_img in variants:
                # 情報をyieldで返す
                yield {
                    'name': target_part, 
                    'img': variant_img, 
                    'count': counters[target_part]
                }
                counters[target_part] += 1
    
    def detect_parts(self, image_pil):
        if self.model is None:
            return []
        results = self.model(image_pil, verbose=False, conf=0.25) 
        result = results[0]
        
        detected_list = []
        if result.boxes is not None:
            bboxes, class_ids, confs, class_names = result.boxes.xyxy, result.boxes.cls, result.boxes.conf, self.model.names
            for i in range(len(bboxes)):
                detected_list.append({
                    'name': class_names[int(class_ids[i])],
                    'box': tuple(map(int, bboxes[i].tolist())),
                    'conf': float(confs[i])
                })
        return detected_list
