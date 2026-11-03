import os
import glob


def convert_yolo_seg_to_bbox(label_dir):
    """
    Hàm chuyển đổi các nhãn YOLO Segmentation (Polygon) thành Object Detection (Bounding Box)
    """
    # Lấy tất cả các file .txt trong thư mục
    txt_files = glob.glob(os.path.join(label_dir, "*.txt"))

    # Bỏ qua file classes.txt nếu có
    txt_files = [f for f in txt_files if not f.endswith('classes.txt')]

    converted_count = 0

    for txt_file in txt_files:
        with open(txt_file, 'r') as f:
            lines = f.readlines()

        new_lines = []
        needs_rewrite = False

        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue

            # Nếu dòng có đúng 5 giá trị -> Đã là chuẩn Bounding Box, giữ nguyên
            if len(parts) == 5:
                new_lines.append(line.strip())
                continue

            # Nếu dòng có nhiều hơn 5 giá trị -> Nó là Segmentation (Polygon)
            if len(parts) > 5:
                needs_rewrite = True
                class_id = parts[0]

                # Chuyển các tọa độ còn lại thành mảng float
                coords = [float(p) for p in parts[1:]]

                # Lấy riêng các giá trị x (vị trí chẵn) và y (vị trí lẻ)
                x_coords = coords[0::2]
                y_coords = coords[1::2]

                # Tìm tọa độ biên (min, max)
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)

                # Chuyển sang định dạng YOLO Bounding Box: x_center, y_center, width, height
                x_center = (x_min + x_max) / 2.0
                y_center = (y_min + y_max) / 2.0
                width = x_max - x_min
                height = y_max - y_min

                # Tạo dòng mới (giới hạn 6 chữ số thập phân cho gọn)
                new_line = f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                new_lines.append(new_line)

        # Nếu phát hiện ra dòng cần convert, tiến hành ghi đè lại file
        if needs_rewrite:
            with open(txt_file, 'w') as f:
                f.write('\n'.join(new_lines) + '\n')
            converted_count += 1

    print(
        f"[{label_dir}]: Đã xử lý {len(txt_files)} file txt. Đã convert {converted_count} file Segmentation sang Bbox.")


# ================= CÁCH SỬ DỤNG =================
# Điền đường dẫn thư mục chứa nhãn của bạn vào đây:
dataset_folders = [
    r"D:\UNI\Do_an_tot_nghiep\Yolo_data_filter\merged_dataset\train\labels",
    r"D:\UNI\Do_an_tot_nghiep\Yolo_data_filter\merged_dataset\valid\labels",
    r"D:\UNI\Do_an_tot_nghiep\Yolo_data_filter\merged_dataset\test\labels"
]

for folder in dataset_folders:
    if os.path.exists(folder):
        convert_yolo_seg_to_bbox(folder)
    else:
        print(f"Cảnh báo: Không tìm thấy thư mục {folder}")