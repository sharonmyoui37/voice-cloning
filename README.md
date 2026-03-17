# Mô tả notebook `tts_openvoice_pipeline.ipynb`

Notebook này xây dựng một pipeline Text-to-Speech (TTS) tiếng Trung theo hướng voice cloning, dùng VITS pretrained và speaker embedding 512 chiều.

## 1) Khởi tạo môi trường

- Import thư viện: `numpy`, `pandas`, `torch`, cùng tùy chọn ghi audio (`soundfile`, `torchaudio`).
- Thiết lập seed để tái lập kết quả.
- Tự chọn thiết bị chạy (`cuda` nếu có, ngược lại `cpu`).

## 2) Đọc dữ liệu đầu vào

- Đọc 2 file CSV:
  - `data/chinese_phonemes_input.csv`: chứa `text_index`, `phonemes`.
  - `data/speaker_embeddings.csv`: chứa `audio_index` và 512 cột embedding `dim_*`.
- Kiểm tra tính hợp lệ cột dữ liệu.
- Tạo `embed_map`: ánh xạ `audio_index -> vector embedding 512-d`.

## 3) Chuẩn bị mô hình VITS

- Nạp checkpoint và config từ:
  - `checkpoints/vits_chinese/vits_bert_model.pth`
  - `checkpoints/vits_chinese/bert_vits.json`
- Nạp mã nguồn từ repo:
  - `checkpoints/vits_chinese_repo`
- Khởi tạo `SynthesizerTrn`, load trọng số, chuyển sang chế độ eval và đẩy lên device.
- Suy ra số speaker (`n_speakers`) từ checkpoint hoặc dùng giá trị mặc định khi thiếu `emb_g.weight`.

## 4) Biến đổi embedding thành style giọng nói

Notebook tạo một khối xử lý để dùng **toàn bộ 512 chiều embedding**:

- Chuẩn hóa theo thống kê toàn tập (mean/std).
- PCA để lấy các thành phần chính (`pc0..pc11`).
- Trích đặc trưng thống kê + phổ (moment, quantile, entropy, dải tần).
- Ánh xạ sang các tham số điều khiển giọng:
  - `noise_scale`, `length_scale`
  - `pitch_scale`, `energy_scale`
  - `tilt_db`, `brightness`
  - formant (`formant1_hz`, `formant2_hz`, gain, bandwidth)
  - `dyn_gamma`

Ngoài ra có hàm hash embedding -> `sid` để chọn speaker id một cách xác định (deterministic).

## 5) Sinh audio

Quy trình mỗi dòng dữ liệu:

1. Tokenize chuỗi phoneme.
2. Chuyển pinyin+tone sang chuỗi phone theo từ điển của repo VITS.
3. Dùng VITS infer waveform thô (`noise_scale`, `length_scale`, `sid`).
4. Hậu xử lý waveform:
   - pitch-like transform,
   - spectral coloring (tilt/brightness/formant),
   - dynamic shaping,
   - scale năng lượng,
   - normalize và clip.
5. Lưu file `.wav` vào thư mục `audio_output/`.

## 6) Chạy end-to-end và thống kê

- Duyệt tối đa `MAX_ROWS` (đang đặt 80, có thể `None` để xuất toàn bộ).
- Nếu thiếu embedding theo `text_index`, notebook fallback theo modulo danh sách speaker.
- Ghi log tiến độ mỗi 20 dòng.
- In tổng kết:
  - số file lưu thành công / bỏ qua,
  - số `sid` duy nhất đã dùng,
  - min/max của các tham số style.

## Kết quả đầu ra

- Nhiều file wav đặt tại thư mục `audio_output/` (tên theo `text_index.wav`).
- Console log về tiến độ và dải tham số style để kiểm tra mức độ đa dạng giọng.
