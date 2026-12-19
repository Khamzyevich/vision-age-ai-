# VISION AGE AI

**VISION AGE AI** — shaxsni tanimasdan, videoda odamlarni kuzatadigan va ko‘rinadigan yuzdan **taxminiy yosh oralig‘ini** chiqaradigan mahalliy kompyuter ko‘rish studiyasi. Yosh natijasi hech qachon shaxsning haqiqiy yoshi yoki hujjatdagi ma’lumot sifatida ishlatilmasligi kerak. Bu loyiha yoshga oid kirish cheklovi, huquqiy yoki ishga qabul qilish qarori uchun mo‘ljallanmagan.

## Tez ishga tushirish: Docker + PostgreSQL

Windows’da Docker Desktop, Linux’da Docker Engine va `docker compose` v2 kerak. Arxivni oching va loyiha ildizida `.env.example` faylidan `.env` nusxasini yarating:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
notepad .env
```

```bash
# Linux
cp .env.example .env
${EDITOR:-nano} .env
```

Kamida 12 belgili yangi `VISION_ADMIN_PASSWORD` va alohida, uzun, URL uchun xavfsiz (`A–Z`, `a–z`, `0–9`) `POSTGRES_PASSWORD` kiriting. Admin paroli birinchi muvaffaqiyatli ishga tushirishda ma’lumotlar bazasiga xeshlanadi; `.env`ni o‘zgartirish mavjud parolni o‘zgartirmaydi. Model va DB jildlari `data` va `pg` Docker volumelariga yoziladi.

```sh
docker compose build
docker compose run --rm --no-deps backend python -m scripts.download_models --discard-source
docker compose up -d
docker compose logs -f backend
```

Brauzerda `http://localhost:3000` ni oching. Administrator sifatida kiring, **Live camera** bo‘limini tanlang, bildirishnomani o‘qing, suratga olinayotgan odamlardan ruxsat borligini belgilang va **Start camera** tugmasini bosing. Birinchi kadrda model qizishi mumkin. Model tayyor bo‘lmasa, fayllarni yuklash bosqichi va server loglarini tekshiring. Hech qanday dataset, natija yoki videoni oldindan o‘rnatilgan deb hisoblamang.

## Mahalliy o‘rnatish: Windows PowerShell

64-bit Python 3.11 va Node.js 22 LTS kerak. Buyruqlar PowerShell uchun; virtual muhitni faollashtirish shart emas.

```powershell
# Loyiha ildizida; mavjud .env ni qayta yozmang
Copy-Item .env.example .env
notepad .env
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-cpu.txt -r backend/requirements.txt
Set-Location backend
..\.venv\Scripts\python.exe -m scripts.download_models --discard-source
..\.venv\Scripts\python.exe -m uvicorn vision.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576 --ws-max-queue 2
```

Ikkinchi PowerShell oynasida loyiha ildizidan:

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run build
npm.cmd run start -- --hostname 127.0.0.1
```

## Mahalliy o‘rnatish: Linux

Python 3.11 va `venv`, Node.js 22 LTS, shuningdek OpenCV uchun `libgl1`, `libglib2.0-0` va `libgomp1` kerak. Ubuntu/Debian misoli:

```bash
sudo apt-get install libgl1 libglib2.0-0 libgomp1
cp .env.example .env                 # faqat birinchi marta
${EDITOR:-nano} .env
python3.11 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements-cpu.txt -r backend/requirements.txt
cd backend
../.venv/bin/python -m scripts.download_models --discard-source
../.venv/bin/python -m uvicorn vision.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576 --ws-max-queue 2
```

Ikkinchi terminalda loyiha ildizidan: `cd frontend && npm ci && npm run build && npm run start -- --hostname 127.0.0.1`. Brauzer: `http://localhost:3000`. Mahalliy sozlamada ma’lumotlar `data/` ichidagi SQLite bazasida saqlanadi; PostgreSQL uchun `.env` dagi `DATABASE_URL` ni sozlang yoki yuqoridagi Compose usulidan foydalaning. Bitta API jarayonini ishga tushiring: ishlar navbati va jonli ulanish cheklovlari bir jarayonga mo‘ljallangan.

## GPU, CPU va telefon

- **GPU:** NVIDIA drayveri va CUDA 12.4 wheel’larini qo‘llaydigan mos qurilma kerak. Yangi venvda `requirements-cpu.txt` o‘rniga `requirements-gpu.txt` ni ishlating, so‘ng `.env` da `VISION_DEVICE=cuda` qilib belgilang. `python -c "import torch; print(torch.cuda.is_available())"` `True` qaytarishini tekshiring. Bu yo‘lda YOLO va PyTorch yosh modeli CUDA’da ishlaydi; YuNet OpenCV CPU’da ishlaydi. CPU’da standart yosh modeli ONNX Runtime’dan foydalanadi.
- **Docker GPU:** Linux/NVIDIA Container Toolkit yoki mos Windows WSL2/Docker GPU muhiti va Compose 2.30+ kerak. `docker compose -f compose.yaml -f compose.cuda.yaml up --build -d`. Model yuklash uchun ham shu `-f` variantlardan foydalaning.
- **CPU:** `.env` da `VISION_DEVICE=cpu`, kamerada 480 yoki 320 px va 3–6 FPS tanlang. Jonli inferensiyada CUDA topilmasa CPU ishlatiladi va ogohlantirish chiqadi; trening ishida noto‘g‘ri CUDA tanlovi rad etiladi. Kamera FPS va inferensiya vaqti real o‘lchanadi, apparatga bog‘liq.
- **Telefon:** Android Chrome/Brave va iOS Safari `getUserMedia` uchun HTTPS va qurilma ishonadigan sertifikat talab qiladi. Lokal kompyuterdagi `localhost` telefonning `localhost` manzili emas. TLS reverse-proxy’dan foydalaning, unda `/api/live` WebSocket upgrade ishlashi kerak; `VISION_ORIGINS` ga aniq `https://domen` ni kiriting va `VISION_SECURE_COOKIE=1` qiling. Xom kadrlar tanlangan serverga uzatiladi. Haqiqiy qurilmalar va Safari sinovlari uchun `TEST_REPORT.md` ga qarang.

## Modellar, ma’lumotlar va trening

`backend` ichida venv Python’dan foydalaning. Server ko‘rishi uchun tayyor jildni `../data/datasets/` ichida yarating yoki **Dataset studio** orqali ZIP yuklang. Docker’da bu yo‘l `/data/datasets/`, buyruqlarni `docker compose exec backend ...` orqali bajarish mumkin. Katta dataset fayllarini arxiv bilan tarqatmang. Yuklashdan oldin har bir dataset litsenziyasi va tasvirlardan foydalanish huquqini tekshiring.

```sh
python -m scripts.dataset_downloader coco128 ../data/datasets/coco128 --accept-terms
python -m scripts.register_dataset yolo ../data/datasets/coco128
python -m scripts.dataset_downloader fairface ../data/datasets/fairface --accept-terms
python -m scripts.register_dataset age ../data/datasets/fairface
```

COCO 2017 uchun `python -m scripts.dataset_downloader coco ../data/coco-original --accept-terms` uchta yirik rasmiy ZIP faylini yuklaydi. Rasmiy arxivlarni ishonchli vosita bilan alohida jildga oching. Keyin:

```sh
python -m scripts.dataset_preprocessor coco TRAIN2017 INSTANCES_TRAIN2017.json VAL2017 INSTANCES_VAL2017.json ../data/datasets/coco-person
python -m scripts.register_dataset yolo ../data/datasets/coco-person --license "COCO annotations CC BY 4.0; image licenses vary" --source https://cocodataset.org/#download
```

**Yosh ZIP**: `labels.csv` va haqiqiy, oldindan kesilgan yuz rasmlari. Ustunlar `file,age` yoki `file,age,split`. `age` `0-9`, `10-19`, `20-29`, `30-39`, `40-49`, `50-59`, `60-69`, `70+`, FairFace’ning `0-2` / `3-9` binlari yoki aniq ma’lum butun yosh bo‘lishi mumkin. `split`: `train`, `val`, `test`. CSV ustuni bo‘lmasa, belgilangan seed asosida stratifikatsiya qilinadi. Ishonchli manba identifikatorlari bo‘lsa, bir odamning suratlari uchta split orasida aralashib ketmasligi uchun splitni o‘zingiz belgilang; tizim shaxsiyatni aniqlamaydi. Portretlarni YuNet yordamida tekislash: `python -m scripts.dataset_preprocessor align-age SOURCE OUTPUT`. Natijadagi `rejected.json` noaniq yoki sifatsiz rasmlar sabablarini ko‘rsatadi. FairFace rasmiy importi faqat `file` va `age` ustunlarini saqlaydi.

**YOLO ZIP**: `classes.txt`, `images/{train,val,test}/` va `labels/{train,val,test}/`. Rasmga mos `.txt` faylda har qator `class x_center y_center width height` (hammasi normallashtirilgan); haqiqiy salbiy tasvir uchun bo‘sh `.txt`. Jonli rejimda ishlatish uchun sinflardan biri `person` bo‘lishi kerak. ZIP ichidagi YAML ishlatilmaydi; tekshiruv xavfsiz mahalliy YAML hosil qiladi. `python -m scripts.dataset_validator age|yolo FOLDER` va `python -m scripts.dataset_splitter INPUT.csv OUTPUT.csv --seed 42` alohida ishlatilishi mumkin.

**Age model training / YOLO training**: validatsiyadan o‘tgan datasetni va mos boshlang‘ich checkpointni tanlang. **Start actual training** tugmasi haqiqiy worker ochadi; progress worker yozgan batch/epoch natijalari asosida ko‘rsatiladi. Cancel keyingi tekshiruvda to‘xtatadi va tugagan epoch checkpointi saqlanadi. Age resume uchun avvalgi konfiguratsiyani saqlang va umumiy epoch sonini oshiring. YOLO native resume faqat tugallanmagan trening checkpointidan davom etadi; tugallangan modelni tanlab yangi fine-tuning boshlash mumkin. Bir paytda bitta ishga ruxsat beriladi. Konsoldan: `python -m vision.jobs --help`.

**Model evaluation**: metrikalar `test` bo‘limidan alohida olinadi. Yosh uchun accuracy, makro-F1, har bin uchun tayanch/precision/recall, confusion matrix va kalibratsiya (ECE) yoziladi. Binlar asosida aniq MAE hisoblanmaydi. YOLO precision, recall, mAP50, mAP50–95, confusion matrix va vaqtni chiqaradi. COCO128 upstream COCO trening to‘plamining qismi: uni COCO checkpointining mustaqil sinovi deb ishlatmang. FairFace bilan o‘qitilgan boshlang‘ich modelni uning o‘ziga yaqin to‘plamda mustaqil deb hisoblamang. Avvalgi ma’lumotlar bilan ustma-ust kelmagan litsenziyali test set kerak.

**Model library / exports**: registry checkpointlari va ish metrikalari diskda hamda DB’da saqlanadi. Age va YOLO ONNX eksporti qayta ochilib ONNX Runtime orqali ishlatiladi; age eksportida PyTorch bilan sonli moslik ham tekshiriladi. Kamerada **Download frame**, rozilikdan so‘ng **Record annotated video** (maks. 60 sekund, brauzer qo‘llaydigan WebM/MP4), **Session CSV/PDF** mavjud. History yoqilsa saqlangan seans va uning track-entry yozuvlarini **Detection history** bo‘limida o‘chirish mumkin.

## Ommaviy kamera va administrator paneli

- `https://your-domain/` — ommaviy kamera sahifasi; login talab qilinmaydi. Anonim kamera sessiyasi faqat inferensiya uchun ishlaydi, sessiya tarixi saqlanmaydi, maxsus model tanlash o‘chiriladi, FPS 5 va rasm o‘lchami 480 px bilan cheklanadi. Har bir IP uchun kamera ishga tushirish limiti bor; anonim sessiya 30 daqiqadan so‘ng uziladi.
- `https://your-domain/admin` — administrator login va barcha boshqaruv bo‘limlari. Dataset, training, model, hisobot va history API’lari autentifikatsiya/administrator tekshiruvi bilan himoyalangan.
- Deploy paytida backend muhit o‘zgaruvchisi `VISION_ORIGINS` ga frontend’ning aniq HTTPS origin manzilini kiriting, masalan `https://your-frontend.onrender.com` (protokol bilan, yo‘l va oxirgi slashsiz). HTTPS production muhitida `VISION_SECURE_COOKIE=1` ni yoqing.
- Ommaviy kamerani internetga chiqarishdan oldin TLS, trafik cheklovlari, resurs monitoringi va server xarajatlarini nazorat qiling.

## Maxfiylik, sifat va ekspluatatsiya chegaralari

- Yuz bo‘yicha etnik kelib chiqish, irq, millat, din, gender yoki shaxsiyat bashorat qilinmaydi. FairFace asl checkpointidagi boshqa bosh chiqishlari inferensiyadan **oldin** olib tashlanadi. Jonli server faqat 8 yosh ehtimoli chiqaradi.
- Jonli kadrlar yoki yuz crop’lari log, model registry yoki DB’ga yozilmaydi. Lokal video eksportidan oldin foydalanuvchi alohida ruxsat beradi. Noaniq yuz, sifatsiz kadr yoki ishonchsiz assotsiatsiya yoshni bekor qiladi. Track ID faqat ayni ulanishga tegishli. Opt-in tarixida yig‘ma hisob va seansga tegishli kirish voqealari bor; per-track yosh yoki biometrik shablon saqlanmaydi.
- YuNet sifat nazorati blur, kontrast, chegara, orientatsiya va landmark geometriyasini tekshiradi; barcha okklyuziyani aniqlaydigan alohida model emas. Olomon, keskin harakat va yuzlar ustma-ust kelishi natijaga ta’sir qiladi. PyTorch FairFace asosidagi modelning chiqish vaqtidagi crop taqsimoti asl dlib metodidan farq qilishi mumkin. Confidence real yoshi ma’lum bo‘lishining ehtimoli emas.
- ZIP ajratuvchi traversal, link, shifrlangan fayl, kolliziya va haddan oshgan o‘lchamni rad etadi. Dekodlangan piksellarning aynan bir xilligi topiladi, yaqin dublikatlar kafolatli aniqlanmaydi. Har bir checkpoint faqat rasmiy yuklash, mahalliy ishonchli konfiguratsiya yoki ushbu dasturda hosil qilingan fayldan olinadi. Noma’lum `.pt` faylini ishlatmang.
- Ommaviy joylashtirishdan avval xavfsizlik ko‘rigi, TLS, tarqatish litsenziyasi, operatsion kuzatuv, disk kvotalari va ma’lumotlarni saqlash siyosatini belgilang. Loyiha bitta lokal administrator va bitta API instance uchun mo‘ljallangan; multi-tenant SaaS yoki yashirin kuzatuv vositasi emas.

## Manbalar va litsenziya eslatmalari

- **YOLO11 / ByteTrack integratsiyasi:** [Ultralytics](https://github.com/ultralytics/ultralytics), upstream AGPL-3.0 yoki tegishli tijoriy shartnoma. Ultralytics’ning o‘z litsenziyalash shartlarini tekshiring.
- **YuNet:** [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), model katalogida MIT litsenziyasi; Shiqi Yu.
- **FairFace:** Kimmo Kärkkäinen va Jungseock Joo, WACV 2021, [mualliflar manbasi](https://github.com/joojs/fairface). Mualliflar datasetni CC BY 4.0 deb belgilagan; checkpoint va suratlarning foydalanish huquqini alohida tekshiring. Hosila checkpoint boshqa atributlarning chiqish satrlarini o‘chiradi va ikki bola yosh oralig‘i ehtimolini birlashtiradi.
- **COCO:** [foydalanish shartlari](https://cocodataset.org/#termsofuse). Annotations CC BY 4.0, individual suratlar uchun litsenziyalar farqlanadi.

## Testlarni takrorlash

Alohida test data jildidan foydalaning (real seans bazasida test ishlatmang). `backend` ichida `python -m pip install -r requirements-test.txt`, `python -m scripts.test_assets`, so‘ng `VISION_DATA=/tmp/vision-qa` kabi alohida jild sozlang, `python -m scripts.download_models --discard-source` va `python -m pytest -q` ni ishlating. PowerShell’da o‘zgaruvchini `$env:VISION_DATA = "$env:TEMP\vision-qa"` shaklida bering. `TEST_REPORT.md` da tekshirilgan va tekshirilmagan ishlar keltirilgan.
