# v28 + HF Small 실험판

v28의 검출기, 방향 판단기, 세로 칸 분할기와 후처리를 유지하고 글줄 인식기와 문자 사전을 Beeam9/korean-ppocrv6-small-rec로 교체했습니다. HF Small의 입력 폭 상한 3200과 CTC 출력에 맞춰 engine28.py의 read_rows를 변경했습니다. 신뢰도 임계값은 v28 그대로입니다. 원래 v28과 다른 폴더에서 사용하세요.

## Windows PowerShell (Python 3.12)
저장소 루트에서 두 조합의 [비교 결과](../../docs/comparison.md)를 확인할 수 있습니다. 실험판만 사용하려면 이 폴더에서 실행하세요. 사진 경로와 결과 파일명을 바꾸세요. 기존 출력 파일은 덮어쓰지 않습니다.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe smoke_test.py
    .\.venv\Scripts\python.exe engine28.py "C:\photos\sample.jpg" --out result.jsonl

사진 대신 폴더도 가능합니다. JSONL 한 줄이 사진 한 장이며 lines 배열에 text, polygon, confidence, needs_review가 있습니다.

## 비교 결과
v28 확정본과 동일 사진, accurate, side 1280. 이미 평가한 자료를 재사용한 실험입니다. 아래 값은 기존 v28 → 실험판 순서입니다.

- 다국어 사진 100장 단어 오류율 11.59% → 6.73%
- 제품 포장 100장 단어 오류율 11.24% → 7.22%
- 공공 문서 100장 단어 오류율 20.27% → 22.85%
- 세로 사진 160장 202개 중 읽힘 169 → 169, 완전 일치 92 → 89
- 기존 실사 256장 가로 완전 일치 198/339 → 187/339
- 책과 지도 2장 문자 오류율 3.69% → 5.22%

인식기 출처 https://huggingface.co/Beeam9/korean-ppocrv6-small-rec
원본 v28 https://github.com/bumguhan99-netizen/korean-ocr-v28

## 모델 출처와 라이선스

실험판의 `models/read.onnx`는 [Beeam9/korean-ppocrv6-small-rec](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec)의 원본 가중치입니다. `models/vocab.json`은 해당 모델의 `inference.yml`에서 문자 사전을 추출해 JSON으로 변환했습니다. 이 두 파일에는 모델 카드에 명시된 [Apache License 2.0](LICENSE-HF-Small.txt)이 적용됩니다. v28 엔진의 입력 처리와 CTC 디코딩은 이 모델에 맞게 수정했습니다.
