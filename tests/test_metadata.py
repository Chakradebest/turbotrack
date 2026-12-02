import sys, os; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "turbotrack"))
from engine import metadata
import tempfile; d=tempfile.mkdtemp(); os.makedirs(d, exist_ok=True)
# fake DJI clip: model id in header + SRT in current DJI caption format
open(d+"/DJI_0001.MP4","wb").write(b"\x00"*1000+b"DJI FC7303 udta"+b"\x00"*1000)
srt=[]
for i in range(90):
    t=i/30
    srt.append("%d\n00:00:%02d,%03d --> 00:00:%02d,%03d\n<font size=\"28\">FrameCnt: %d, DiffTime: 33ms\n2023-05-01 10:00:00.000\n[iso : 100] [shutter : 1/500.0] [fnum : 280] [ev : 0] [ct : 5500] [color_md : default] [focal_len : 24.00] [latitude: 52.%06d] [longitude: 4.900000] [rel_alt: %.3f abs_alt: 50.000] </font>\n" % (i+1,int(t),int(t*1000)%1000,int(t),int(t*1000+33)%1000,i+1, 370000+i*3, 30+i*0.05))
open(d+"/DJI_0001.SRT","w").write("\n".join(srt))
m=metadata.read(d+"/DJI_0001.MP4",3840,2160,30.0)
print({k:(v if k!="gps_enu" else v[[0,-1]].round(2).tolist()) for k,v in m.items()})
# fake Sony clip with embedded XML
open(d+"/C0001.MP4","wb").write(b"\x00"*500+b'<NonRealTimeMeta><Device manufacturer="Sony" modelName="ILCE-7M4"/><Lens modelName="FE 24-70mm F2.8 GM II"/></NonRealTimeMeta>')
print(metadata.read(d+"/C0001.MP4",3840,2160,25.0))
open(d+"/C0002.MP4","wb").write(b"\x00"*500)
open(d+"/C0002M01.XML","wb").write(b'<NonRealTimeMeta><Device manufacturer="Sony" modelName="ILCE-6700"/><Lens modelName="E 35mm F1.8 OSS"/></NonRealTimeMeta>')
print(metadata.read(d+"/C0002.MP4",3840,2160,25.0))
