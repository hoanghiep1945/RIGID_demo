RIGID - AI Generated Image Detection (Modified Version)
Giới thiệu

Repository này là phiên bản đã được chỉnh sửa của phương pháp RIGID nhằm phục vụ cho việc thực nghiệm trong đồ án phát hiện ảnh do AI sinh. So với phiên bản gốc sử dụng Jupyter Notebook, phiên bản này đã được chuyển đổi sang dạng Python script để có thể chạy trực tiếp bằng dòng lệnh, giúp đơn giản hóa quy trình triển khai và dễ dàng tích hợp vào pipeline thực nghiệm tổng thể.

Phiên bản hiện tại hỗ trợ sử dụng dataset tùy chỉnh của nhóm (Benchmark_Dataset_Nhom6) và được thiết kế để so sánh trực tiếp với các phương pháp khác như B-Free và WaRPAD.

Cài đặt môi trường

Trước hết, cần tạo môi trường ảo để quản lý thư viện:

python -m venv venv

Kích hoạt môi trường:

venv\Scripts\activate

Sau đó cài đặt các thư viện cần thiết:

pip install numpy scikit-learn matplotlib pillow pandas
pip install torch torchvision
Cấu trúc thư mục

Dữ liệu đầu vào cần được tổ chức theo cấu trúc sau:

RIGID-main/
├── RIGID.py
├── README.md
├── gen_images/
│   ├── real/
│   └── fake/

Trong đó:

Thư mục real chứa ảnh thật
Thư mục fake chứa ảnh được sinh bởi AI

Lưu ý rằng không được lồng thêm thư mục con bên trong hai thư mục này, tất cả ảnh phải nằm trực tiếp trong real và fake.

Cách chạy

Sau khi hoàn tất cài đặt và chuẩn bị dữ liệu, có thể chạy chương trình bằng lệnh:

python RIGID.py

Chương trình sẽ tự động đọc dữ liệu từ thư mục gen_images, thực hiện suy luận và in ra kết quả đánh giá.

Nguyên lý hoạt động

RIGID là một phương pháp thuộc nhóm training-free, không yêu cầu huấn luyện mô hình trước khi suy luận. Phương pháp này dựa trên giả định rằng ảnh do AI sinh sẽ có độ ổn định đặc trưng thấp hơn so với ảnh thật khi bị nhiễu.

Quy trình xử lý bao gồm:

Trích xuất đặc trưng của ảnh bằng mô hình DINOv2
Thêm nhiễu Gaussian vào ảnh đầu vào
Trích xuất lại đặc trưng từ ảnh đã bị nhiễu
Tính cosine similarity giữa hai đặc trưng
Sử dụng giá trị similarity để phân biệt ảnh thật và ảnh AI-generated
Kết quả đầu ra

Sau khi chạy, chương trình sẽ hiển thị các thông tin sau:

Tổng số ảnh được sử dụng
Số lượng ảnh real và fake
Giá trị similarity trung bình của từng lớp
Các chỉ số đánh giá bao gồm:
AUROC
FPR95
Average Precision (AP)
Accuracy
Precision
Recall
F1-score

Ví dụ kết quả:

========== RIGID RESULTS ==========
AUROC   : 0.6062
Accuracy: 0.5850
F1-score: 0.6251
Lưu ý

Chương trình có thể chạy trên CPU mà không cần GPU. Tuy nhiên, do sử dụng mô hình DINOv2 có kích thước lớn, thời gian xử lý có thể khá lâu trên máy không có CUDA.

Để giảm thời gian chạy, có thể giới hạn số lượng ảnh xử lý bằng cách chỉnh tham số trong code:

MAX_IMAGES = 300
Dataset sử dụng

Thực nghiệm được thực hiện trên bộ dữ liệu Benchmark_Dataset_Nhom6 do nhóm xây dựng, bao gồm:

500 ảnh thật
500 ảnh được sinh bởi AI

Dữ liệu được tổ chức lại theo định dạng phù hợp với ImageFolder để đảm bảo tương thích với framework.

Nhận xét

Kết quả thực nghiệm cho thấy phương pháp RIGID đạt hiệu năng không cao trên dataset của nhóm. Các chỉ số như AUROC và Accuracy chỉ nhỉnh hơn mức ngẫu nhiên, cho thấy khả năng phân biệt giữa ảnh thật và ảnh AI-generated còn hạn chế.

Nguyên nhân có thể đến từ việc RIGID là phương pháp không sử dụng huấn luyện, do đó phụ thuộc mạnh vào giả định về sự khác biệt đặc trưng giữa hai loại ảnh. Khi các ảnh AI đạt chất lượng cao và gần giống ảnh thật, giả định này không còn đúng, dẫn đến hiệu năng suy giảm.

Ghi chú

Phiên bản này được chỉnh sửa nhằm phục vụ mục đích thực nghiệm học thuật, đặc biệt là trong việc so sánh giữa các hướng tiếp cận training-free và learning-based trong bài toán phát hiện ảnh AI-generated.