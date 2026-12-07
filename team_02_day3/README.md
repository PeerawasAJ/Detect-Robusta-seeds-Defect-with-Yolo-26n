# Team 02 — Day 3 submission (Robust V3)

## โครงสร้าง

```text
team_02_day3/
├── README.md
├── requirements.txt
├── train.py
├── infer.py
├── client.py
└── weights/
    ├── best.pt
    ├── config.json
    ├── square_ncnn_model/
    ├── portrait_ncnn_model/
    └── landscape_ncnn_model/
```

โค้ด mask, NCNN และ resident engine รวมอยู่ใน infer.py ส่วน HTTP/MQTT รวมอยู่ใน
client.py ไม่มี dependency ต่อไฟล์ช่วยจากโฟลเดอร์พัฒนา
น้ำหนักทั้ง best.pt และ NCNN เหมือน Robust V3 เดิมทุกไบต์ ไม่ลดขนาดภาพหรือเปลี่ยน threshold

## ติดตั้งบน Raspberry Pi

ใช้ Raspberry Pi OS 64-bit และ Python 3.10 ขึ้นไป แนะนำแยก virtual environment
รันจากโฟลเดอร์ team_02_day3 หลังแตก ZIP:

```sh
python -m pip install -r requirements.txt
```

requirements.txt ใช้สำหรับ inference และ HTTP/MQTT ไม่ต้องติดตั้ง PyTorch บน Pi

## รับโฟลเดอร์ภาพในเครื่อง

```sh
python infer.py --input /path/to/test_images --weights ./weights --out ../local_outputs_001
```

รับ JPG/JPEG/PNG รวมโฟลเดอร์ย่อย ชื่อภาพและชื่อ stem ต้องไม่ซ้ำ ใช้ output ใหม่หรือโฟลเดอร์ว่าง
ผลประกอบด้วย seg_mask/<stem>.png (0=พื้น, 1..N=เม็ด), predictions.json,
mqtt/<stem>.json และ vis/<stem>.jpg
polygon ใช้พิกเซลภาพเต็มหลังแก้ EXIF orientation; id ตรงกับเลขใน mask
class เป็น black, broken, good, husk, immature, parchment, shell
MQTT มีครบ 7 counts; defect_ratio=(จำนวนทั้งหมด-good)/จำนวนทั้งหมด หรือ 0 เมื่อไม่มีเม็ด

หากต้องการ results.json พร้อม ZIP จากภาพในเครื่อง:

```sh
python client.py --input /path/to/test_images --work ../runs/offline_001
```

โหมด --input ไม่เชื่อมต่อ server และไม่ publish MQTT ไฟล์ใน outputs/mqtt เป็นผลที่เตรียมไว้เท่านั้น
client สร้าง results.json, outputs/ และ team_02_Day3.zip ใน --work ซึ่งต้องยังไม่มีอยู่

## รับภาพและส่ง HTTP + MQTT

```sh
python client.py --stats
python client.py --send --mode train --count 1 --work ../runs/train_001
```

โปรแกรมถามรหัสเข้าเว็บ tesa-score และ Generated MQTT key แบบซ่อนตัวอักษร
HTTP password และ MQTT key เป็นคนละค่า ไม่บันทึกลง ZIP หรือไฟล์ตั้งค่า
รองรับ environment variables DAY3_HTTP_PASSWORD, DAY3_MQTT_KEY,
DAY3_MQTT_USERNAME (ค่าเริ่มต้น TGR-02)

ค่าเริ่มต้นตามประกาศรอบซ้อม:
- HTTP: https://edgeai-tesa.c333m.site/
- MQTT: wss://tesa-score.c333m.site/mqtt/
- track: EdgeAI
- event: system-testing
- client ID: TGR-02:device-1 (ใช้งานพร้อมกันเพียงเครื่องเดียว)

client โหลดและ warmup โมเดลก่อน GET ภาพ ส่ง JSON HTTP และ MQTT v5 QoS1 ผ่านคนละ worker
ตรวจ PUBACK, เก็บ delivery_report.json และไม่ retry GET/POST อัตโนมัติ
HTTP ใช้ GET /api/v1/image?mode=train|test และ POST /api/v1/submit ตาม API v1:
{"img_id":"...","predictions":{"image_name":"...","objects":[...]}}

วันจริงใช้ --mode test --count ตามจำนวนที่ผู้จัดให้ และต้องเพิ่ม --event ด้วยค่าที่ผู้จัดประกาศจริง
หากยังใช้ system-testing โปรแกรมจะหยุดก่อนขอภาพ test เพื่อป้องกันส่งผิด event
--stats อ่านสถิติเท่านั้น ไม่ขอภาพ และไม่ต้องใช้ MQTT key
--config รับ JSON ตั้งค่าภายนอกได้หากผู้จัดเปลี่ยน URL/ข้อมูลเชื่อมต่อ
ห้ามใส่ไฟล์รหัสผ่านหรือ config.local.json ลงชุดส่ง

results.json เป็นรายการผลทุกภาพ ส่วน outputs/predictions.json และ ZIP รวมผลล่าสุดต่อชื่อภาพ
หลักฐานแต่ละ request รวม img_id เก็บแยกใน rounds/ ไม่รวมใน ZIP ส่งงาน
ZIP จะถูกสร้างในเครื่อง เพราะ API v1 ที่ได้รับยังไม่มี endpoint อัปโหลด ZIP
ให้ส่ง ZIP ผ่านช่องทางที่ผู้จัดกำหนดเพิ่มเติม ไม่ถือว่าการสร้าง ZIP คืออัปโหลดแล้ว

## โมเดลและการทำซ้ำ

โมเดล YOLO26n-seg 7 คลาส Robust V3 ใช้ NCNN FP32 ขนาด 640 และกราฟ portrait/landscape
train.py ทำซ้ำขั้นตอนสุดท้ายของ V3 ด้วย weight averaging ไม่ได้เพิ่ม optimizer epochs
ต้องมี baseline Robust V2 และ checkpoint ต้นทางจากการเทรนเดิม 18 epochs แยกต่างหาก
ในเครื่องฝึก ติดตั้ง dependencies สำหรับทำซ้ำเพิ่มเติม:

```sh
python -m pip install ultralytics==8.4.215 torch==2.9.1 torchvision==0.24.1
python train.py --baseline /path/to/robust_v2_best.pt --late /path/to/epoch12.pt /path/to/epoch15.pt /path/to/epoch6.pt /path/to/epoch9.pt /path/to/last.pt --ratio 0.5 --out /path/to/new_v3.pt
```

คำสั่งนี้สร้าง checkpoint ใหม่ ห้ามเขียนทับ best.pt ที่ส่งแล้ว
weights/config.json เก็บ hash ของกราฟ NCNN; inference ตรวจ hash ก่อนโหลด

## ชุด ZIP ส่งล่วงหน้าตามประกาศล่าสุด

ชุดนี้ไม่มี outputs/ หรือผลทำนายตัวอย่าง แนบเฉพาะโค้ด dependencies และน้ำหนักโมเดล
ส่ง ZIP ก่อน 12:00 ตามประกาศ ผ่านช่องทางที่ผู้จัดกำหนด ไม่แนบ ZIP ใน HTTP

เมื่อรัน โปรแกรมสร้าง results.json และ outputs/ ใหม่ในโฟลเดอร์ --work ตามคำสั่งข้างต้น
ส่งผลทำนายจริงทาง HTTPS ตาม API v1 และส่ง counts ทาง MQTT ตามเดิม
ZIP ผลลัพธ์ที่ client สร้างหลังรันมีไว้เก็บในเครื่อง ไม่ใช่ ZIP ส่งล่วงหน้าฉบับนี้

โค้ดและน้ำหนัก V3 ไม่เปลี่ยนจากรุ่นที่ทดสอบบน Pi แล้ว
