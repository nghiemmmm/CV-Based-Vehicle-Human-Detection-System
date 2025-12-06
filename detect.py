import argparse
import os
import platform
import shutil
import time
from pathlib import Path

import cv2
import torch
import torch.backends.cudnn as cudnn
from numpy import random
from torchvision.transforms.functional import hflip
from ensemble_boxes import weighted_boxes_fusion

from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import (
    check_img_size, non_max_suppression, apply_classifier,
    scale_coords, xyxy2xywh, plot_one_box, strip_optimizer
)
from utils.torch_utils import select_device, load_classifier, time_synchronized


# ========== 1️⃣ Hàm Weighted Boxes Fusion ==========
def apply_wbf(predictions, scores, labels, iou_thr=0.55, skip_box_thr=0.0001):
    """Gộp nhiều kết quả dự đoán từ TTA hoặc nhiều mô hình."""
    boxes, scores, labels = weighted_boxes_fusion(
        predictions, scores, labels,
        weights=None, iou_thr=iou_thr, skip_box_thr=skip_box_thr
    )
    return boxes, scores, labels


# ========== 2️⃣ Hàm chạy TTA (flip ngang) ==========
def run_tta(model, img, device, half, conf_thres, iou_thres, classes=None, agnostic=False):
    preds, all_boxes, all_scores, all_labels = [], [], [], []

    # --- Ảnh gốc ---
    pred = model(img)[0]
    pred = non_max_suppression(pred, conf_thres, iou_thres, classes=classes, agnostic=agnostic)
    preds.append(pred)

    # --- Ảnh lật ngang ---
    flipped = hflip(img)
    pred_flip = model(flipped)[0]
    pred_flip = non_max_suppression(pred_flip, conf_thres, iou_thres, classes=classes, agnostic=agnostic)

    # Chuyển toạ độ box từ ảnh lật ngang về hệ gốc
    for det in pred_flip:
        if det is not None and len(det):
            det[:, [0, 2]] = img.shape[3] - det[:, [2, 0]]
    preds.append(pred_flip)

    # --- Gom kết quả từ 2 ảnh (gốc + lật) ---
    for pred in preds:
      # Mỗi lần TTA trả về là 1 list (vì non_max_suppression trả về list)
        if isinstance(pred, list):
              pred = pred[0]  # lấy tensor đầu tiên

    if pred is not None and len(pred):
        boxes = pred[:, :4].cpu().numpy() / img.shape[2]  # chuẩn hoá
        scores = pred[:, 4].cpu().numpy().tolist()
        labels = pred[:, 5].cpu().numpy().astype(int).tolist()

        all_boxes.append(boxes)
        all_scores.append(scores)
        all_labels.append(labels)

    # Áp dụng Weighted Boxes Fusion nếu có nhiều kết quả augment
    if len(all_boxes) > 1:
        boxes, scores, labels = apply_wbf(all_boxes, all_scores, all_labels)
        boxes = torch.tensor(boxes) * img.shape[2]
        scores = torch.tensor(scores)
        labels = torch.tensor(labels)

        det = torch.cat((boxes, scores.unsqueeze(1), labels.unsqueeze(1)), 1)
        return [det.to(device)]
    else:
        # Nếu chỉ có 1 augment, đảm bảo trả về đúng tensor
        single_pred = preds[0]
        if isinstance(single_pred, list):
            single_pred = single_pred[0]
        return [single_pred]



# ========== 3️⃣ Hàm detect chính ==========
def detect(save_img=False):
    out, source, weights, view_img, save_txt, imgsz = \
        opt.output, opt.source, opt.weights, opt.view_img, opt.save_txt, opt.img_size
    webcam = source == '0' or source.startswith('rtsp') or source.startswith('http') or source.endswith('.txt')

    device = select_device(opt.device)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    half = device.type != 'cpu'

    # Load model
    model = attempt_load(weights, map_location=device)
    imgsz = check_img_size(imgsz, s=model.stride.max())
    if half:
        model.half()

    # Dataloader
    vid_path, vid_writer = None, None
    if webcam:
        view_img = True
        cudnn.benchmark = True
        dataset = LoadStreams(source, img_size=imgsz)
    else:
        save_img = True
        dataset = LoadImages(source, img_size=imgsz)

    # Names & colors
    names = model.module.names if hasattr(model, 'module') else model.names
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in range(len(names))]

    # Run inference
    t0 = time.time()
    img = torch.zeros((1, 3, imgsz, imgsz), device=device)
    _ = model(img.half() if half else img)

    for path, img, im0s, vid_cap in dataset:
        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        t1 = time_synchronized()

        # --- 🔹 Chạy inference có TTA + WBF ---
        pred = run_tta(model, img, device, half, opt.conf_thres, opt.iou_thres,
                       classes=opt.classes, agnostic=opt.agnostic_nms)

        t2 = time_synchronized()

        # Process detections
        for i, det in enumerate(pred):
            if webcam:
                p, s, im0 = path[i], '%g: ' % i, im0s[i].copy()
            else:
                p, s, im0 = path, '', im0s

            save_path = str(Path(out) / Path(p).name)
            txt_path = str(Path(out) / Path(p).stem)+ ('_%g' % dataset.frame if dataset.mode == 'video' else '')

            s += '%gx%g ' % img.shape[2:]
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]

            if det is not None and len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, -1].unique():
                    n = (det[:, -1] == c).sum()
                    s += '%g %ss, ' % (n, names[int(c)])

                # Write results
                for *xyxy, conf, cls in det:
                    if save_txt:
                        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
                        with open(txt_path + '.txt', 'a') as f:
                            f.write(('%g ' * 5 + '\n') % (cls, *xywh))
                    if save_img or view_img:
                        label = f'{names[int(cls)]} {conf:.2f}'
                        plot_one_box(xyxy, im0, label=label, color=colors[int(cls)], line_thickness=2)

            print('%sDone. (%.3fs)' % (s, t2 - t1))

            if view_img:
                cv2.imshow(p, im0)
                if cv2.waitKey(1) == ord('q'):
                    raise StopIteration

            if save_img:
                if dataset.mode == 'images':
                    cv2.imwrite(save_path, im0)
                else:
                    if vid_path != save_path:
                        vid_path = save_path
                        if isinstance(vid_writer, cv2.VideoWriter):
                            vid_writer.release()
                        fourcc = 'mp4v'
                        fps = vid_cap.get(cv2.CAP_PROP_FPS)
                        w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
                    vid_writer.write(im0)

    if save_txt or save_img:
        print('Results saved to %s' % Path(out))
        if platform.system() == 'Darwin' and not opt.update:
            os.system('open ' + save_path)

    print('Done. (%.3fs)' % (time.time() - t0))


# ========== 4️⃣ CLI ==========
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='yolov4-p7.pt', help='model path(s)')
    parser.add_argument('--source', type=str, default='inference/images', help='source')
    parser.add_argument('--output', type=str, default='inference/output', help='output folder')
    parser.add_argument('--img-size', type=int, default=640, help='inference size')
    parser.add_argument('--conf-thres', type=float, default=0.4, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.5, help='IoU threshold for NMS/WBF')
    parser.add_argument('--device', default='', help='cuda device or cpu')
    parser.add_argument('--view-img', action='store_true', help='display results')
    parser.add_argument('--save-txt', action='store_true', help='save txt labels')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--update', action='store_true', help='update all models')
    opt = parser.parse_args()
    print(opt)

    with torch.no_grad():
        detect()
