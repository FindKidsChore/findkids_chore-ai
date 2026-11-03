import os
import shutil
from pathlib import Path
from roboflow import Roboflow

# ==========================================
# 1. CẤU HÌNH DANH SÁCH 2 CLASS CHUẨN CỦA LEAD
# ==========================================
TARGET_CLASSES = {
    0: "bed_made",
    1: "bed_unmade",
    2: "tidy_room",
    3: "messy_room",
    4: "folded_clothes",
    5: "unfolded_clothes",
    6: "tidy_desk",
    7: "messy_desk",
    8: "pet_bowl_full",
    9: "pet_bowl_empty",
    10: "washed_dishes",
    11: "unwashed_dishes",
    12: "trash_taken_out",
    13: "trash_not_taken_out"
}

# ==========================================
# 2. BẢNG ÁNH XẠ CHO TỪNG BỘ DATASET ĐƯỢC GIỮ LẠI
# ==========================================
DATASET_CONFIGS = {
    # Dọn giường
    "bed-made-unmade": {
        "workspace": "bedidentification",
        "project": "bed-made-unmade",
        "version": 1,
        "folder_name": "bed-made-unmade-1",
        "class_map": {
            0: 0,  # made -> bed_made
            1: 1   # unmade -> bed_unmade
        }
    },

    # Dọn dẹp phòng
    "messy-vs-clean": {
        "workspace": "naura-khalisa-lekyo",
        "project": "messy-vs-clean-a7zu5",
        "version": 1,
        "folder_name": "messy-vs-clean-a7zu5-1",
        "class_map": {
            0: 2,  # clean -> tidy_room
            1: 3   # messy -> messy_room
        }
    },
    "mess-detection": {
        "workspace": "test-ayd3q",
        "project": "mess-detection",
        "version": 1,
        "folder_name": "mess-detection-1",
        "class_map": {
            0: 2,  # Clean -> tidy_room
            1: 3  # scattered-items -> messy_room
        }
    },

    # Gấp quần áo
    "folded-clothes": {
        "workspace": "tc-c",
        "project": "folded-clothes",
        "version": 1,
        "folder_name": "folded-clothes-1",
        "class_map": {
            0: 4  # "Retail Apparel Item detection - v1 2024-04-26 1:36am" -> folded_clothes
        }
    },
    "shirts-apparel": {
        "workspace": "noah-kuntner-umodm",
        "project": "shirts-tc9pn",
        "version": 10,
        "folder_name": "shirts-tc9pn-10",
        "class_map": {
            # --- Nhóm quần áo gấp gọn (ID: 4) ---
            0: 4,  # folded pants -> folded_clothes
            1: 4,  # folded shirt -> folded_clothes

            # --- Nhóm quần áo chưa gấp / dạng phẳng / treo (ID: 5) ---
            2: 5,  # front jeans long -> unfolded_clothes
            3: 5,  # front jeans short -> unfolded_clothes
            4: 5,  # front pants -> unfolded_clothes
            5: 5,  # front pants long -> unfolded_clothes
            6: 5,  # front pants short -> unfolded_clothes
            7: 5,  # front shirt -> unfolded_clothes
            8: 5,  # front shirt long -> unfolded_clothes
            9: 5,  # front tshirt -> unfolded_clothes
            10: 5,  # side pants -> unfolded_clothes
            11: 5  # side shirt -> unfolded_clothes
        }
    },
    "costume-12212": {
        "workspace": "palm280144",
        "project": "costume-12212",
        "version": 1,
        "folder_name": "costume-12212-1",
        "class_map": {
            1: 5,  # pant -> unfolded_clothes
            2: 5  # shirt -> unfolded_clothes
        }
    },

    # Dọn bàn
    "desk-clean": {
        "workspace": "helmfolk",
        "project": "desk-clean-fynvb",
        "version": 9,
        "folder_name": "desk-clean-fynvb-9",
        "class_map": {
            0: 7  # Dirty -> messy_desk
        }
    },
    "office-desk": {
        "workspace": "1-cvbtv",
        "project": "office-desk",
        "version": 5,
        "folder_name": "office-desk-5",
        "class_map": {
            0: 6  # desk -> tidy_desk
        }
    },

    # Cho thú cưng ăn
    "pet-bowl-detection": {
        "workspace": "mohammed-yasin",
        "project": "pet-food-empty-bowl-detection",
        "version": 2,
        "folder_name": "pet-food-empty-bowl-detection-2",
        "class_map": {
            0: 9,  # empty -> pet_bowl_empty
            1: 8   # not_empty -> pet_bowl_full
        }
    },
    "dog-food": {
        "workspace": "songhm7",
        "project": "dogfood",
        "version": 1,
        "folder_name": "dogfood-1",
        "class_map": {
            0: 9,  # empty -> pet_bowl_empty
            1: 8   # full -> pet_bowl_full
        }
    },
    "pet-flnst": {
        "workspace": "project-oftnd",
        "project": "pet-flnst",
        "version": 3,
        "folder_name": "pet-flnst-3",
        "class_map": {
            0: 9,  # bowl (khay/bát trống như ảnh mẫu) -> pet_bowl_empty
            1: 8   # full (đã có đồ ăn) -> pet_bowl_full
        }
    },
    "beppe-pet-bowl": {
        "workspace": "dronelab",
        "project": "beppe",
        "version": 2,
        "folder_name": "beppe-2",
        "class_map": {
            0: 9,  # Empty-Bowl -> pet_bowl_empty
            1: 8   # Full-Bowl -> pet_bowl_full
        }
    },

    # Rửa chén bát
    "plates-and-glasses": {
        "workspace": "ai-concepts-iutna",
        "project": "plates-and-glasses-v2-9xwop",
        "version": 4,
        "folder_name": "plates-and-glasses-v2-9xwop-4",
        "class_map": {
            1: 11,  # Dirty plate -> unwashed_dishes
            2: 10,  # Empty glass -> washed_dishes
            3: 10,  # Empty plate -> washed_dishes
            # 4: 11,  # Finish plate -> unwashed_dishes
            5: 11,  # Full glass (ly đang dùng/chưa dọn) -> unwashed_dishes
            6: 11,  # Full plate -> unwashed_dishes
            7: 10  # Glass-plate (ly/đĩa sạch) -> washed_dishes
        }
    },
    "4protest1": {
        "workspace": "4pro",
        "project": "4protest1",
        "version": 2,
        "folder_name": "4protest1-2",
        "class_map": {
            1: 11,  # dirty -> unwashed_dishes
            2: 10  # clean -> washed_dishes
        }
    },
    "dishes-clean-dirty-p1": {
        "workspace": "new-workspace-s9cyw",
        "project": "project1-hy4ym",
        "version": 8,
        "folder_name": "project1-hy4ym-8",
        "class_map": {
            0: 11,  # dirty -> unwashed_dishes
            1: 10   # clean -> washed_dishes
        }
    },

    # Đổ rác
    "trash-can-ri8989": {
        "workspace": "ri8989",
        "project": "trash-can-b7art",
        "version": 4,
        "folder_name": "trash-can-b7art-4",
        "class_map": {
            0: 12  # trash -> trash_taken_out
        }
    },
    "garbage-bin": {
        "workspace": "64200202-64200309",
        "project": "garbage-bin-eqvjd",
        "version": 5,
        "folder_name": "garbage-bin-eqvjd-5",
        "class_map": {
            0: 12,  # bin  -> trash_taken_out
            1: 13   # full  -> trash_not_taken_out
        }
    },

    # other
    "unclean-room": {
        "workspace": "loc-60-9pvlt",
        "project": "unclean-room",
        "version": 1,
        "folder_name": "unclean-room-1",
        "class_map": {
            1: 1,  # dirty_bed -> bed_unmade
            2: 3,  # dirty_floor -> messy_room
            3: 7  # dirty_table -> messy_desk
        }
    },
}

# Định nghĩa các thư mục đích ở root
RAW_DIR = Path("./raw_datasets")
MERGED_DIR = Path("./merged_dataset")

# Tạo thư mục chứa dataset thô nếu chưa có
RAW_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. HÀM XỬ LÝ, LỌC VÀ CHUYỂN ĐỔI FILE NHÃN (YOLO)
# ==========================================
def process_and_merge_labels(source_lbl_dir, source_img_dir, class_map, dataset_name, split):
    src_lbl_path = Path(source_lbl_dir)
    src_img_path = Path(source_img_dir)

    # Định nghĩa đường dẫn đích phân tập (train/valid/test) trong merged_dataset
    dest_img_dir = MERGED_DIR / split / "images"
    dest_lbl_dir = MERGED_DIR / split / "labels"

    dest_img_dir.mkdir(parents=True, exist_ok=True)
    dest_lbl_dir.mkdir(parents=True, exist_ok=True)

    updated_count = 0
    deleted_count = 0

    for label_file in src_lbl_path.glob("*.txt"):
        corresponding_image_formats = [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]
        image_file = None

        for ext in corresponding_image_formats:
            temp_img = src_img_path / f"{label_file.stem}{ext}"
            if temp_img.exists():
                image_file = temp_img
                break

        if not image_file:
            continue

        valid_lines = []
        with open(label_file, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue

            old_class_id = int(parts[0])

            if old_class_id in class_map:
                new_class_id = class_map[old_class_id]
                parts[0] = str(new_class_id)
                valid_lines.append(" ".join(parts))

        if len(valid_lines) > 0:
            new_filename = f"{dataset_name}_{label_file.stem}"
            new_label_path = dest_lbl_dir / f"{new_filename}.txt"
            new_image_path = dest_img_dir / f"{new_filename}{image_file.suffix}"

            with open(new_label_path, "w") as f:
                f.write("\n".join(valid_lines) + "\n")

            shutil.copy(image_file, new_image_path)
            updated_count += 1
        else:
            deleted_count += 1

    print(
        f"[{dataset_name} | {split}] Đã xử lý: {updated_count} ảnh hợp lệ | Đã lọc bỏ: {deleted_count} ảnh không chứa class mục tiêu."
    )


# ==========================================
# 4. CHƯƠNG TRÌNH CHÍNH (MAIN EXECUTION)
# ==========================================
def main():
    ROBOFLOW_API_KEY = "XZV7uHxMLjo6MmxFD1dp"

    if ROBOFLOW_API_KEY == "YOUR_ROBOFLOW_API_KEY":
        print("⚠️ Vui lòng điền Roboflow API Key của bạn trước khi chạy!")
        return

    rf = Roboflow(api_key=ROBOFLOW_API_KEY)

    for ds_name, config in DATASET_CONFIGS.items():
        # Kiểm tra xem dataset này đã được merge thành công trước đó chưa
        marker_file = RAW_DIR / f".processed_{ds_name}"
        if marker_file.exists():
            print(f"\n⏩ Đã xử lý [{ds_name}] từ trước, bỏ qua để tiết kiệm thời gian.")
            continue

        # ĐƯỜNG DẪN KIỂM TRA LOCAL BÊN TRONG FOLDER RAW_DATASETS
        folder_name = config.get("folder_name", f"{config['project']}-{config['version']}")
        local_ds_path = RAW_DIR / folder_name

        if local_ds_path.exists():
            print(f"\n📂 Phát hiện bộ dữ liệu [{ds_name}] đã có sẵn tại {local_ds_path}. Tiến hành xử lý luôn...")
            downloaded_path = local_ds_path
        else:
            print(f"\n🌐 Không tìm thấy dữ liệu local. Đang tải từ Roboflow về thư mục raw_datasets...")
            try:
                # Chuyển hướng thư mục làm việc tạm thời sang raw_datasets để thư viện Roboflow tải thẳng vào đây
                current_cwd = os.getcwd()
                os.chdir(RAW_DIR)

                project = rf.workspace(config["workspace"]).project(config["project"])
                dataset = project.version(config["version"]).download("yolov8")

                # Trả lại thư mục làm việc gốc sau khi tải xong
                os.chdir(current_cwd)
                downloaded_path = RAW_DIR / Path(dataset.location).name
            except Exception as e:
                os.chdir(current_cwd)
                print(f"❌ Lỗi khi tải {ds_name}: {e}")
                continue

        # Xử lý lọc nhãn và gộp dữ liệu
        try:
            for split in ["train", "valid", "test"]:
                img_dir = downloaded_path / split / "images"
                lbl_dir = downloaded_path / split / "labels"

                if img_dir.exists() and lbl_dir.exists():
                    process_and_merge_labels(img_dir.parent / "labels", img_dir, config["class_map"], f"{ds_name}",
                                             split)

            # Đánh dấu là đã hoàn tất xử lý cho dataset này
            marker_file.touch()

        except Exception as e:
            print(f"❌ Lỗi khi xử lý dữ liệu của {ds_name}: {e}")

    # ==========================================
    # 5. TẠO FILE CLASSES.TXT CHO TỪNG THƯ MỤC CON
    # ==========================================
    for split in ["train", "valid", "test"]:
        split_lbl_dir = MERGED_DIR / split / "labels"
        if split_lbl_dir.exists():
            classes_file_path = split_lbl_dir / "classes.txt"
            with open(classes_file_path, "w") as f:
                for idx in sorted(TARGET_CLASSES.keys()):
                    f.write(f"{TARGET_CLASSES[idx]}\n")
            print(f"📝 Đã tạo file classes.txt tại: {classes_file_path}")

    # ==========================================
    # 6. TẠO FILE DATA.YAML TỔNG CHO YOLO
    # ==========================================
    data_yaml_path = MERGED_DIR / "data.yaml"
    with open(data_yaml_path, "w") as f:
        f.write("names:\n")
        for idx in sorted(TARGET_CLASSES.keys()):
            f.write(f"  - {TARGET_CLASSES[idx]}\n")
        f.write(f"nc: {len(TARGET_CLASSES)}\n")
        f.write("train: train/images\n")
        f.write("val: valid/images\n")
        f.write("test: test/images\n\n")

    print(f"📝 Đã tạo file cấu hình huấn luyện tại: {data_yaml_path}")

    print("\n==========================================")
    print("✅ HOÀN THÀNH QUY TRÌNH TỔNG HỢP & DỌN DẸP")
    print(f"📍 Dataset thô lưu tại: {RAW_DIR.resolve()}")
    print(f"📍 Dataset sạch đã merge lưu tại: {MERGED_DIR.resolve()}")
    print("==========================================")


if __name__ == "__main__":
    main()