from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov8n.pt')

    results = model.train(
        data=r'D:\UNI\Do_an_tot_nghiep\Yolo_data_filter\merged_dataset\data.yaml',
        epochs=100,
        imgsz=640,          # Kích thước ảnh
        batch=8,
        device=0,
        workers=2,          # Số luồng CPU dùng để nạp data
        project=r'D:\UNI\Do_an_tot_nghiep\Yolo_data_filter\runs\detect',
        name='household_chores_v1'
    )