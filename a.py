import splitfolders
import os

# --- CẤU HÌNH ---
# Đường dẫn đến thư mục dataset gốc (chứa các thư mục con theo từng loại rác)
input_folder = "garbage_classification" 

# Đường dẫn đến thư mục đầu ra mong muốn
output_folder = "dataset" 

# Tỉ lệ chia (Train : Validation : Test)
# Ở đây mình chia 80% Train, 20% Validation. (Test = 0)
split_ratio = (0.8, 0.2) 

# --- THỰC THI ---
def split_data():
    # Kiểm tra xem thư mục đầu vào có tồn tại không
    if not os.path.exists(input_folder):
        print(f"loi '{input_folder}'")
        return

    print("start...")
    
    try:
        # seed=1337 để đảm bảo mỗi lần chạy đều chia giống nhau (dễ tái lập kết quả)
        splitfolders.ratio(input_folder, output=output_folder, 
                           seed=1337, ratio=split_ratio, group_prefix=None)
        
        print("------------------------------------------------")
        print(" done!")
        print(f" newdata: {output_folder}")
        print(f" ti le: Train={split_ratio[0]*100}%, Val={split_ratio[1]*100}%")
        
        # Đếm sơ bộ số lượng ảnh sau khi chia (tùy chọn)
        print("\nthong ke:")
        for split in ['train', 'val']:
            path = os.path.join(output_folder, split)
            if os.path.exists(path):
                total_files = sum([len(files) for r, d, files in os.walk(path)])
                print(f"  - {split}: {total_files} ảnh")
                
    except Exception as e:
        print(f"errol: {e}")

if __name__ == "__main__":
    # Bạn nhớ sửa lại đường dẫn 'input_folder' ở trên cho đúng với máy bạn nhé!
    # Ví dụ: input_folder = "D:/Downloads/garbage_classification_12_classes"
    split_data()
