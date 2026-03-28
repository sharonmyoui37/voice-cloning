# OpenVoice Qwen Pipeline Trong Repo Nay

Tai lieu nay mo ta notebook `openvoice_qwen_pipeline.ipynb` theo dung kieu pipeline tung khung, de ban de theo doi luc chay va luc danh gia.

Notebook chinh:
- [openvoice_qwen_pipeline.ipynb](/d:/voice-cloning/openvoice_qwen_pipeline.ipynb)

Muc tieu:
- dau vao speaker: audio reference trong parquet
- dau vao noi dung: text tieng Trung
- bo sung them text preprocessing truoc TTS
- dau ra: audio tieng Trung mang mau giong cua speaker reference

## Khung 1: Tong quan pipeline

Pipeline `openvoice_qwen` giu xuong song giong `openvoice_v2`, nhung chen them mot lop text preprocessing:

1. doc parquet
2. tim cot audio va cot text
3. tach reference audio ra file `.wav` tam
4. lam sach text bang rule-based
5. tuy chon rewrite text bang `Qwen`
6. dung `MeloTTS` sinh base speech
7. dung `OpenVoice V2` doi tone color
8. luu audio output va bang log text trung gian

## Khung 2: Doc du lieu dau vao

Notebook tu dong tim:
- cot audio: `audio` hoac `reference_audio`
- cot text: `text`, `text_zh`, `zh_text`, `target_text`, `sentence`
- cot row id: `audio_index`, `id`, `index`

Sau do tao:
- `runtime_row_id`

Day la cot khoa chinh de:
- dat ten file
- merge bang danh gia
- doi chieu output voi parquet goc

## Khung 3: Rut reference audio

Tuong tu notebook `openvoice_v2`, audio reference trong parquet se duoc:
- rut payload
- ghi ra `.wav` tam

Ham chinh:
- `extract_audio_payload(...)`
- `write_reference_wav(...)`

## Khung 4: Text preprocessing

Day la phan khac nhau lon nhat so voi `openvoice_v2`.

Notebook giu lai 4 tang text:
- `raw_text`
- `rule_text`
- `qwen_text`
- `final_text`

Muc dich:
- theo doi Qwen co thuc su giup TTS ro loi hon khong
- so sanh voi baseline khong co Qwen

Trong ban dang chay hien tai:
- batch 10 file dau tien uu tien `use_qwen=False`
- muc tieu la ra audio on dinh truoc khi benchmark

## Khung 5: Load Qwen, MeloTTS, OpenVoice V2

Notebook se co 2 nhom model:

1. text frontend
- `Qwen/Qwen2.5-3B-Instruct`

2. speech pipeline
- `MeloTTS-Chinese`
- `OpenVoice V2`

Ban hien tai da duoc sua de uu tien asset local:
- [\\.cache\\openvoice_assets\\melo_tts_chinese](/d:/voice-cloning/.cache/openvoice_assets/melo_tts_chinese)
- [\\.cache\\openvoice_assets\\chinese_roberta](/d:/voice-cloning/.cache/openvoice_assets/chinese_roberta)

Nho do:
- giam phu thuoc mang
- giam nguy co fail luc chay notebook

## Khung 6-8: Sinh audio

Notebook co:
- helper text preprocessing
- helper synth 1 sample
- batch run 10 file dau tien

Batch run luu:
- file audio
- cac cot log text
- trang thai `ok/skip`
- thong bao loi neu co

File tong hop batch:
- [audio_output/openvoice_qwen_v2/openvoice_qwen_v2_outputs.csv](/d:/voice-cloning/audio_output/openvoice_qwen_v2/openvoice_qwen_v2_outputs.csv)

Audio output:
- [audio_output/openvoice_qwen_v2](/d:/voice-cloning/audio_output/openvoice_qwen_v2)

## Khung 9: Speaker Cosine Similarity

Khung nay so sanh:
- audio goc trong parquet
- audio output cua nhanh `openvoice_qwen`

Metric:
- `speaker_cosine_similarity`

Backend uu tien:
1. `SpeechBrain`
2. fallback `OpenVoice SE`

File ket qua:
- [audio_output/openvoice_qwen_v2/openvoice_qwen_v2_first10_speaker_cosine.csv](/d:/voice-cloning/audio_output/openvoice_qwen_v2/openvoice_qwen_v2_first10_speaker_cosine.csv)

## Khung 10-11: ASR + CER

Khung nay danh gia do ro loi:
- dua audio output vao ASR
- lay transcript du doan
- tinh `CER`
- tinh `intelligibility_score`

Mac dinh:
- `openai/whisper-large-v3`

Notebook ban nay da duoc sua de:
- khong can `accelerate`
- khong can `ffmpeg`
- doc waveform bang `soundfile`
- resample bang `librosa`

File ket qua:
- [audio_output/openvoice_qwen_v2/openvoice_qwen_v2_cer_eval.csv](/d:/voice-cloning/audio_output/openvoice_qwen_v2/openvoice_qwen_v2_cer_eval.csv)

## Khung 12: Tong hop ket qua

Khung cuoi merge:
- ket qua batch synth
- speaker cosine
- ASR + CER

File tong hop cuoi:
- [audio_output/openvoice_qwen_v2/openvoice_qwen_v2_first10_full_eval.csv](/d:/voice-cloning/audio_output/openvoice_qwen_v2/openvoice_qwen_v2_first10_full_eval.csv)

## Thu Muc Output

Tat ca output cua nhanh `openvoice_qwen` nam trong:
- [audio_output/openvoice_qwen_v2](/d:/voice-cloning/audio_output/openvoice_qwen_v2)

Bao gom:
- `*_openvoice_qwen_v2.wav`
- `openvoice_qwen_v2_outputs.csv`
- `openvoice_qwen_v2_first10_speaker_cosine.csv`
- `openvoice_qwen_v2_cer_eval.csv`
- `openvoice_qwen_v2_first10_full_eval.csv`

## Y Nghia Nghien Cuu

`openvoice_qwen` khong nham thay doi kien truc OpenVoice.

No nham tra loi cau hoi he thong:
- text preprocessing co giup TTS/voice cloning ro loi hon khong
- Qwen co giup hon rule-based cleaning khong
- nen giu `raw`, `rule-based`, hay `Qwen-processed` lam pipeline chinh

Do do, notebook nay phu hop cho:
- benchmark nghien cuu chi phi thap
- so sanh pipeline
- ablation study khong can retrain

## Moi Truong Chay

Moi truong tham chieu:
- Python `3.10.x`
- env: `.venv310`

Neu can cai package:

```powershell
.venv310\Scripts\python -m pip install -r requirements.txt
```

Neu can upstream package:

```powershell
.venv310\Scripts\python -m pip install git+https://github.com/myshell-ai/MeloTTS.git --no-deps
.venv310\Scripts\python -m pip install git+https://github.com/myshell-ai/OpenVoice.git --no-deps
```
