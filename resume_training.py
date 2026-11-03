from ultralytics import YOLO

if __name__ == '__main__':
    # 1. Trỏ trực tiếp đường dẫn mô hình vào file last.pt của thư mục lần chạy trước
    # (Nếu lúc nãy bạn đặt tên là v2 thì nhớ sửa lại đuôi household_chores_v2 cho đúng nhé)
    model = YOLO(r'D:\UNI\Do_an_tot_nghiep\Yolo_data_filter\runs\detect\household_chores_v1\weights\last.pt')

    # 2. Bật chế độ resume=True.
    # YOLO sẽ tự động nhớ lại mức batch=8, workers=2, và chạy tiếp từ Epoch 26
    results = model.train(resume=True)