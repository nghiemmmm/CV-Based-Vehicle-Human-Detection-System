# CV-Based Vehicle & Human Detection System

## Mục lục

* [Giới thiệu](#giới-thiệu)
* [Tính năng nổi bật](#tính-năng-nổi-bật)
* [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
* [Pipeline dữ liệu](#pipeline-dữ-liệu)
* [Kết quả & Đánh giá](#kết-quả--đánh-giá)
* [Công nghệ sử dụng](#công-nghệ-sử-dụng)
* [Cách chạy project](#cách-chạy-project)
* [Thành viên thực hiện](#thành-viên-thực-hiện)
* [Link dự án](#link-dự-án)

---

## Giới thiệu

Hệ thống real-time phát hiện phương tiện và con người dựa trên Computer Vision, tối ưu cho các bài toán phát hiện đối tượng trong video và phục vụ thi đấu AI Contest.

## Tính năng nổi bật

* Phát hiện real-time xe cộ và người đi bộ.
* Tối ưu detection với **YOLOv4-Scale + TAA + WBF**.
* Cải thiện phát hiện vật thể nhỏ qua **SAHI**.
* Hệ thống ổn định, dễ tích hợp vào pipeline video.

## Kiến trúc hệ thống

* Mô hình YOLOv4-Scale được tuỳ chỉnh lại module detection.
* Luồng xử lý tối ưu: Input video → Preprocessing → YOLOv4-Scale + SAHI → Tracking (tùy chọn) → Render output.

## Pipeline dữ liệu
* Link dataset : https://data.kitware.com/#collection/56f56db28d777f753209ba9f/folder/56f57e748d777f753209bed6
* Sử dụng ảnh từ **VIRAT Dataset**.
* Augmentation bằng **Albumentations**.
* Chọn ảnh theo chủ đề bằng **BLIP**.
* Tối ưu hóa để tăng tỉ lệ xuất hiện đối tượng nhỏ.

## Kết quả & Đánh giá

* Cải thiện **1–2% mAP** cho small object.
* Tốc độ xử lý real-time tuỳ GPU.

## Công nghệ sử dụng

* **YOLOv4-Scale**
* **PyTorch**
* **Albumentations**
* **SAHI**
* **BLIP**
* **OpenCV**
* **VIRAT Dataset**

## Cách chạy project

```bash
# Clone repo
git clone https://github.com/nghiemmmm/CV-Based-Vehicle-Human-Detection-System.git
cd SCALEDYOLOV4

# Cài đặt thư viện
pip install -r requirements.txt

# Chạy demo\python detect.py --source test.mp4
```

## Thành viên thực hiện

* Nhóm gồm **3 thành viên**.
* Vai trò của bạn: phát triển detection module và tối ưu small-object.

## Link dự án

Link GitHub: https://github.com/nghiemmmm/CV-Based-Vehicle-Human-Detection-System