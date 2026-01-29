# InSAR PS Plotter for QGIS

Plugin này cho phép hiển thị biểu đồ chuỗi thời gian (time-series) của các điểm PS khi click vào chúng trên bản đồ QGIS.

## Tính năng

- Hỗ trợ dữ liệu **1D** (giá trị vô hướng).
- Hỗ trợ dữ liệu **3D decomposition** (giá trị dạng mảng/vector chuỗi như `[val1, val2, val3, val4]`).
- Tự động nhận diện các cột `DYYYYMMDD`.
- Ưu tiên hiển thị thành phần **Vertical (Up)** từ dữ liệu 3D (giống logic của `plot_csv_ps.py`).

## Cách cài đặt

1. Copy thư mục `insar_ps_plotter` vào thư mục plugin của QGIS:
   - Windows: `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\`
2. Khởi động lại QGIS.
3. Vào `Plugins` -> `Manage and Install Plugins` -> Tìm `InSAR PS Plotter` và tích chọn để kích hoạt.

## Cách sử dụng

1. Mở lớp dữ liệu Vector (Shapefile hoặc GeoPackage) chứa các điểm PS.
2. Click vào biểu tượng plugin trên thanh công cụ.
3. Click vào một điểm PS trên bản đồ để xem biểu đồ.

### Thông tin thêm

Phát triển bởi Antigravity
