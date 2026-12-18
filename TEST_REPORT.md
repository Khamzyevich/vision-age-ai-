# VISION AGE AI — engineering smoke-test report

**Environment:** Linux x86-64, Python 3.11.14, Torch 2.6.0 CPU, Ultralytics 8.3.138, OpenCV 4.11, ONNX Runtime 1.21.1, Node.js 22.23.2. Native FastAPI server used a local SQLite database. Tests did not use fabricated detections, ages, labels, or training metrics. Chromium's test-camera input uses a real static photograph, not a simulator for any AI component.

| Area | Result | Evidence / scope |
|---|---|---|
| Production frontend | **Passed** | Next.js 15.5.12 production compilation, TypeScript verification, static rendering and `next start`. |
| Chromium end-to-end | **Passed** | Desktop sign-in, permission and capture against a repeatable upstream photograph, real tracks through production WebSocket, annotated PNG download, pause/resume and stop. A 390 px touch/mobile-emulated viewport rendered Camera Studio without horizontal overflow. |
| Backend integration suite | **7 passed** | Pytest with real Ultralytics sample images and official weight files. Includes multi-person detection, multiple faces, 5-point landmarks, blur/low-contrast rejection, continuity and reset, association ambiguity, age stabilization, invalid ZIP member, image corruption and duplicate rejection, authenticated WebSocket, report content, session deletion. |
| YOLO, YuNet and FairFace bootstrap | **Passed** | Official artifacts fetched and checked against pinned SHA-256 values. The FaceDetectorYN and YOLO both loaded and ran real images. The derived 8-output age ONNX ran a two-image test batch and matched PyTorch numerically. |
| COCO128 preparation | **Passed** | Actual official archive; 128 images, 929 annotations; disjoint structural split: 103 train, 13 validation, 12 test. COCO128 overlaps COCO pretraining and must not be used as evidence of independent accuracy. |
| Age ZIP upload via frontend proxy | **Passed** | Authenticated multipart request successfully registered and validated 12 genuinely age-labelled FairFace samples (7 train, 3 validation, 2 test). Sample images and third-party dataset content are not included in this archive. |
| Age training, resume, evaluation and ONNX | **Passed** | Real ResNet-34 training on the 12-image smoke set; one completed epoch, then continuation to epoch two using the stored optimizer and history. Separate two-image test split measured with confusion matrix/calibration. A real labelled mini-batch also passed the pinned Albumentations pipeline. Export loaded in ONNX Runtime and matched PyTorch. The test set is far too small and may overlap upstream provenance; no generalization or calibration claim. |
| YOLO training, evaluation and ONNX | **Passed** | CPU, one actual YOLO epoch on a 12-image COCO128 subset (6/3/3); native `best.pt` and `last.pt`; separate three-image evaluation with a populated confusion matrix; exported ONNX loaded and executed by ONNX Runtime. Not an independent detector benchmark. |
| Same-origin API proxy | **Passed** | Authenticated WebSocket reached live models through Next.js; the HTTP proxy preserved the session cookie and multipart upload. |
| Authenticated job API | **Passed** | A real job advanced through queued, cancelling, cancelled; a separate evaluation advanced to completed and persisted its test results. Cancellation during a completed epoch or under heavy load was not established. |
| CSV/PDF | **Passed** | Server exported aggregate results from actual tracked frames; session-specific media and biometric outputs are not present in the report. |

## Not established by these tests

- No independent, representative benchmark for production age accuracy, demographic bias, difficult occlusion, crowded-scene association, or cross-camera identity (the app does not perform identity recognition). No numerical MAE from binned labels. No guaranteed real-time FPS on arbitrary hardware.
- Windows/PowerShell, Docker Compose/PostgreSQL and NVIDIA CUDA setups are provided but were not run in this sandbox. Physical USB camera, Android phone, iPhone, Safari and Brave compatibility were not tested on real devices.
- Full COCO 2017 and full FairFace download/preparation were not run. Age fixtures are from the public [FairFace mirror](https://huggingface.co/datasets/HuggingFaceM4/FairFace); only the age column was used. COCO128 and photos are downloaded separately from upstream.
- Native YOLO resume from a partially interrupted run, cancellation under sustained training load, and browser-recorded video playback across browsers require additional verification. Do not treat the application as certified or independently security-audited.

## Reproduction

Follow `README_UZ.md` for isolated test setup. The repeatable backend integration suite is in `backend/tests/`; `python -m scripts.test_assets` fetches the real sample photos. `python -m scripts.smoke_training yolo <prepared-coco128> <new-work-folder>` runs the small CPU training/export smoke workflow; use `age` with a licensed, appropriately age-labelled directory for the age test.

For browser QA, install Playwright 1.58.2 in a disposable npm directory; install Chromium and any system libraries it needs. Start the app with a disposable admin credential. Set `QA_PASSWORD`, `QA_VIDEO` (absolute path to an upstream real image converted to Y4M) and optionally `QA_BASE`/`QA_CHROME`. Run `node tests/browser-smoke.cjs` from `frontend` with the Playwright module on `NODE_PATH`. Example fixture command: `ffmpeg -loop 1 -i backend/test-assets/zidane.jpg -t 2 -r 12 -pix_fmt yuv420p -f yuv4mpegpipe /tmp/vision-qa.y4m` from the project directory. Always use images you have permission to process.
