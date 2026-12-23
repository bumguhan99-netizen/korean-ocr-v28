# 한국어 사진·문서 OCR v28

2026-12-23 11:07 KST에 확정된 추론용 엔진과 가중치입니다. 사진 속 글줄을 검출하고 방향과 세로 글자 배치를 처리해 텍스트와 좌표를 반환합니다. 설치 후 CPU에서 로컬로 실행됩니다. 학습 데이터와 별도 모델 다운로드가 필요 없습니다.

## 모델 선택

기본 v28은 PP-OCRv6 Tiny 검출기와 한국어로 추가 학습한 Small 계열 인식기를 사용합니다. **[기반 모델과 사진 718장 비교 결과](docs/comparison.md)**에서 분야별 정확도, 용량, CPU 시간과 v27 대비 검증 결과를 확인할 수 있습니다.

## Windows에서 시작하기

Python 3.12 64비트와 Git을 설치하고 저장소가 비공개인 경우 접근 권한이 있는 계정으로 인증합니다. PowerShell에서 실행하세요.

```powershell
git clone https://github.com/bumguhan99-netizen/korean-ocr-v28.git
cd korean-ocr-v28
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke_test.py
```

테스트는 엔진과 모델 파일 6개의 SHA-256을 확인하고 메모리에서 만든 숫자 이미지를 읽습니다. 성공하면 `Checksums and CPU inference OK`가 출력됩니다.

## 사진 읽기

```powershell
.\.venv\Scripts\python.exe engine28.py "C:\photos\sample.jpg" --out result.jsonl
.\.venv\Scripts\python.exe engine28.py "C:\photos" --out batch.jsonl
```

경로를 실제 사진이나 폴더로 바꾸세요. 폴더 바로 아래의 PNG, JPEG, WebP, BMP, TIFF를 처리합니다. 기존 결과 파일은 덮어쓰지 않으므로 실행마다 새 출력 이름을 지정하세요. 기본값은 CPU 4스레드와 `--side 1280`입니다.

UTF-8 JSONL 한 줄이 사진 한 장입니다. `lines` 배열의 각 항목에서 `text`는 읽은 글자, `polygon`은 원본 이미지 좌표, `confidence`는 인식 신뢰도, `needs_review`는 검토 권장 여부입니다.

## HF Small 실험판 실행

같은 가상환경에서 아래 명령으로 [HF Small 실험판](experiments/hf-small/README.md)을 사용할 수 있습니다. 다국어 사진과 제품 포장에서 오류가 줄었고 공공 문서에서는 늘었습니다. 두 조합의 모델 파일은 각각 해당 폴더에 유지하세요.

```powershell
.\.venv\Scripts\python.exe experiments\hf-small\smoke_test.py
.\.venv\Scripts\python.exe experiments\hf-small\engine28.py "C:\photos\sample.jpg" --out result-hf.jsonl
```

## Python에서 사용하기

```python
from pathlib import Path
from engine28 import Reader, read_bgr

reader = Reader()
image = read_bgr(Path("sample.jpg"))
for line in reader(image, "accurate", 1280):
    print(line["text"], line["confidence"])
```

여러 이미지를 처리할 때는 Reader 객체를 재사용하세요. `models/`에는 검출기(det), 방향 판단기(direction), 세로 칸 분할기(cells), 인식기(read)와 문자 사전(vocab.json)이 있습니다. 엔진과 함께 같은 버전으로 유지하세요. 저장소는 추론용이며 학습 자료나 평가 사진을 포함하지 않습니다.
