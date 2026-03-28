# OpenVoice V2 Pipeline Trong Repo Nay

Tai lieu nay mo ta notebook `openvoice_v2_pipeline.ipynb` theo dung kieu pipeline tung khung, de ban mo vao la biet phan nao dung de lam gi.

Notebook chinh:
- [openvoice_v2_pipeline.ipynb](/d:/voice-cloning/openvoice_v2_pipeline.ipynb)

Muc tieu:
- dau vao speaker: audio reference trong parquet
- dau vao noi dung: text tieng Trung
- dau ra: audio tieng Trung mang mau giong cua speaker reference

## Khung 1: Tong quan pipeline

Pipeline `openvoice_v2` chay theo luong:

1. doc parquet
2. tim cot audio va cot text
3. tach reference audio ra file `.wav` tam
4. dung `MeloTTS` sinh base speech tieng Trung
5. dung `OpenVoice V2 ToneColorConverter` doi tone color theo speaker reference
6. luu file audio vao [audio_output/openvoice_v2](/d:/voice-cloning/audio_output/openvoice_v2)

## Khung 2: Doc du lieu dau vao

Notebook tu dong tim:
- cot audio: `audio` hoac `reference_audio`
- cot text: `text`, `text_zh`, `zh_text`, `target_text`, `sentence`
- cot row id: `audio_index`, `id`, `index`

Sau do notebook tao cot:
- `runtime_row_id`

Cot nay duoc dung de:
- dat ten file output
- doi chieu ket qua danh gia
- merge cac bang ket qua cuoi cung

Du lieu mac dinh:
- [dev-00000-of-00001.parquet](/d:/voice-cloning/dev-00000-of-00001.parquet)

## Khung 3: Rut reference audio

Do cot audio trong parquet thuong la dict chua bytes, notebook se:
- doc payload audio
- ghi ra file `.wav` tam trong thu muc temp

Ham chinh:
- `extract_audio_payload(...)`
- `write_reference_wav(...)`

## Khung 4: Load OpenVoice V2 va MeloTTS

Notebook load:
- `MeloTTS` de sinh speech nen bang tieng Trung
- `ToneColorConverter` cua OpenVoice V2 de clone mau giong

Checkpoint OpenVoice V2 mac dinh:
- [checkpoints_v2/converter/config.json](/d:/voice-cloning/checkpoints_v2/converter/config.json)
- [checkpoints_v2/converter/checkpoint.pth](/d:/voice-cloning/checkpoints_v2/converter/checkpoint.pth)
- [checkpoints_v2/base_speakers/ses](/d:/voice-cloning/checkpoints_v2/base_speakers/ses)

Neu checkpoint o noi khac, co the set:

```python
os.environ["OPENVOICE_CHECKPOINTS_V2"] = r"D:/duong_dan_den/checkpoints_v2"
```

## Khung 5: Sinh 1 sample

Khung nay dung de xac nhan:
- MeloTTS sinh duoc speech nen
- OpenVoice convert duoc tone color
- file output sinh ra dung thu muc

Ham chinh:
- `run_single_openvoice_sample(...)`

Output demo co dang:
- `{runtime_row_id}_openvoice_v2.wav`

## Khung 6-7: Batch run 10 file dau tien

Batch run di qua `dataset_df` va luu:
- audio output
- bang tong hop `runtime_row_id` va `output_path`

File tong hop batch:
- [audio_output/openvoice_v2/openvoice_v2_outputs.csv](/d:/voice-cloning/audio_output/openvoice_v2/openvoice_v2_outputs.csv)

Audio output:
- [audio_output/openvoice_v2](/d:/voice-cloning/audio_output/openvoice_v2)

## Khung 8: Speaker Cosine Similarity

Khung danh gia nay so sanh:
- audio goc trong parquet
- audio output cua `openvoice_v2`

Metric:
- `speaker_cosine_similarity`

Backend uu tien:
1. `SpeechBrain`
2. fallback `OpenVoice SE`

File ket qua:
- [audio_output/openvoice_v2/openvoice_v2_first10_speaker_cosine.csv](/d:/voice-cloning/audio_output/openvoice_v2/openvoice_v2_first10_speaker_cosine.csv)

## Khung 9: ASR + CER

Khung nay danh gia do ro loi:
- dua audio output vao model ASR tieng Trung
- lay transcript du doan
- tinh `CER`
- tinh `intelligibility_score = 1 - CER`

Mac dinh:
- `openai/whisper-large-v3`

Notebook ban nay da duoc sua de:
- khong can `accelerate`
- khong can `ffmpeg`
- doc waveform bang `soundfile`
- resample bang `librosa` khi can

File ket qua:
- [audio_output/openvoice_v2/openvoice_v2_cer_eval.csv](/d:/voice-cloning/audio_output/openvoice_v2/openvoice_v2_cer_eval.csv)

## Khung 10: Tong hop ket qua

Khung cuoi merge 3 nhom ket qua:
- batch output
- speaker cosine
- ASR + CER

File tong hop cuoi:
- [audio_output/openvoice_v2/openvoice_v2_first10_full_eval.csv](/d:/voice-cloning/audio_output/openvoice_v2/openvoice_v2_first10_full_eval.csv)

## Thu Muc Output

Tat ca output cua nhanh `openvoice_v2` nam trong:
- [audio_output/openvoice_v2](/d:/voice-cloning/audio_output/openvoice_v2)

Bao gom:
- `*_openvoice_v2.wav`
- `openvoice_v2_outputs.csv`
- `openvoice_v2_first10_speaker_cosine.csv`
- `openvoice_v2_cer_eval.csv`
- `openvoice_v2_first10_full_eval.csv`

## Moi Truong Chay

Moi truong tham chieu trong repo nay:
- Python `3.10.x`
- env: `.venv310`

Neu can cai lai package:

```powershell
.venv310\Scripts\python -m pip install -r requirements.txt
```

Neu can cai them upstream package:

```powershell
.venv310\Scripts\python -m pip install git+https://github.com/myshell-ai/MeloTTS.git --no-deps
.venv310\Scripts\python -m pip install git+https://github.com/myshell-ai/OpenVoice.git --no-deps
```
