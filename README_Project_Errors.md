# Cac Loi Da Gap Trong Qua Trinh Lam Du An OpenVoice

File nay tong hop cac loi da gap khi setup va chay pipeline `OpenVoice V2` trong repo nay, kem nguyen nhan va cach tranh lap lai.

## 1. Loi `AssertionError` Trong MeloTTS Khi Chay Sample Demo

### Dau hieu

Loi xay ra khi chay:

```python
ov2 = load_openvoice_v2(device=DEVICE)
demo_row = dataset_df.iloc[0]
demo_out = run_single_openvoice_sample(demo_row, ov2, audio_col, text_col)
print(f"Demo output saved to: {demo_out}")
```

Traceback vo tai:
- `melo.text.chinese.g2p()`
- assert `len(word2ph) == len(text)`

### Nguyen nhan

Text tieng Trung trong parquet co tron:
- chu Latin, vi du `Elena`
- dau cau dac biet, vi du `——`

Bo Chinese G2P cua Melo rat de vo voi cac chuoi text kieu nay.

### Cach da sua

Da them ham sanitize text truoc khi goi `tts_to_file()` trong notebook:
- bo chu Latin va so
- doi mot so dau cau la ve dang an toan hon
- loai bo ky tu la de tranh crash

### Bai hoc rut ra

- Khong nen dua thang text raw vao TTS neu du lieu co kha nang bi tron ngon ngu
- Nen co buoc normalize/sanitize text truoc inference

## 2. Hieu Nham Rang Loi Nam O `load_openvoice_v2`

### Dau hieu

Nhieu luc nhin ben ngoai thay cell demo vo ngay sau:

```python
ov2 = load_openvoice_v2(device=DEVICE)
```

nen de nghi la model load loi.

### Nguyen nhan that

Model load duoc.
Loi that xay ra o buoc:
- `run_single_openvoice_sample(...)`
- ben trong `synthesize_base_audio(...)`
- cu the la khi `melo_tts.tts_to_file(...)` xu ly text

### Bai hoc rut ra

- Can doc den dong cuoi traceback truoc khi sua
- Khong nen ket luan theo vi tri cell, phai lan theo stack trace

## 3. README Ban Dau Tro Sai Path Repo

### Dau hieu

README cu con tro den cac duong dan kieu:
- `d:/voice-cloning/...`

trong khi workspace hien tai la:
- `d:/OpenVoice/...`

### Tac hai

- Gay roi khi mo file tu link trong README
- Lam nguoi doc nghi dang dung repo khac

### Cach da sua

Da cap nhat lai README de dung voi repo hien tai va notebook hien tai.

### Bai hoc rut ra

- Moi khi copy tai lieu tu repo cu sang repo moi, phai ra soat tat ca path noi bo

## 4. `requirements` Khong Con Khop Voi Moi Truong Dang Chay

### Dau hieu

Hai file:
- [requirements.txt](/d:/OpenVoice/requirements.txt)
- [requirements-openvoice.txt](/d:/OpenVoice/requirements-openvoice.txt)

chua phan anh dung env dang chay duoc.

Co package pin cu, co package optional nhung khong can cho pipeline hien tai, va co package version khong con giong env `.venv310`.

### Tac hai

- De tao ra env moi bi lech voi env da test
- Gay kho debug khi nguoi khac cai theo file requirements nhung ket qua khac notebook hien tai

### Cach da sua

Da cap nhat:
- `requirements.txt` thanh bo toi thieu de chay notebook
- `requirements-openvoice.txt` thanh bo package da verify tu env dang chay

### Bai hoc rut ra

- Sau khi da chay on, nen dong bo ngay tai lieu va requirements
- Khong de file requirements tro thanh "lich su thu nghiem" qua lau

## 5. Nhieu Virtual Environment Gay Nham Lan

### Dau hieu

Trong repo co nhieu env:
- `.venv`
- `.venv310`

Va co luc chay lenh bang env khac env notebook.

### Vi du da gap

Khi doc parquet bang `.venv`, bi:
- `ModuleNotFoundError: No module named 'pandas'`

nhung notebook thuc te dang chay trong `.venv310`.

### Tac hai

- De chan doan sai rang project thieu package
- Mat thoi gian vi dang debug nham environment

### Bai hoc rut ra

- Can xac dinh ro notebook dang gan voi kernel nao
- Nen thong nhat 1 env chinh cho du an hoac ghi ro trong README

## 6. Du Lieu Dau Vao Khong Nen Gia Dinh Qua Som

### Dau hieu

Luc dau tai lieu mo ta cot text la `text`, nhung parquet thuc te dang dung cot:
- `text_zh`

### Tac hai

- De ghi sai huong dan
- De viet helper theo gia dinh khong dung data that

### Cach da xu ly

Notebook da dung danh sach candidate columns:
- `audio`
- `text`
- `text_zh`
- `zh_text`
- `target_text`
- `sentence`

### Bai hoc rut ra

- Nen inspect schema file dau vao truoc khi viet tai lieu hay helper
- Neu co the, luon viet fallback cho ten cot

## 7. Qua Tin Vao Package Upstream

### Dau hieu

Trong notebook da co xu ly workaround khi khoi tao `ToneColorConverter`.

### Nguyen nhan

Ban OpenVoice trong env co van de forward `kwargs` khi khoi tao class, nen khong nen gia dinh upstream se chay tron tru ngay.

### Cach da xu ly

Notebook khoi tao converter an toan hon bang:
- `ToneColorConverter.__new__(...)`
- `OpenVoiceBaseClass.__init__(...)`

roi moi load checkpoint.

### Bai hoc rut ra

- Voi repo upstream dang thay doi, nen uu tien code defensively
- Khi da co workaround chay on, nen ghi lai vao README va notebook comment

## 8. Ket Luan Ngan

Nhung loi lon nhat cua du an nay den tu 4 nhom:
- du lieu dau vao khong sach
- tai lieu lech voi code that
- environment bi nham
- package upstream co hanh vi khong on dinh

Neu lam lai tu dau, workflow an toan hon se la:

1. Xac nhan env dang dung
2. Inspect schema du lieu that
3. Chay 1 sample nho
4. Doc traceback den tan ham gay loi
5. Khi chay on thi cap nhat ngay README va requirements
