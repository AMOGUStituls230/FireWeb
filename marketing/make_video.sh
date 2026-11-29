set -e
A=assets
FB="C\:/Users/SRV_N297/Desktop/FireWeb/marketing/assets/Montserrat-Bold.ttf"
FR="C\:/Users/SRV_N297/Desktop/FireWeb/marketing/assets/Montserrat-Regular.ttf"
W=1920;H=1080
mkdir -p video

# ---------- S1: title (4s) ----------
ffmpeg -y -f lavfi -i "color=c=black:s=${W}x${H}:d=4:r=25" -vf "\
fade=t=in:st=0:d=0.8,fade=t=out:st=3.2:d=0.8,\
drawtext=fontfile='$FB':text='FIREWEB':fontsize=150:fontcolor=white:x=(w-text_w)/2:y=380:alpha='if(lt(t,0.5),(t-0.2)/0.5,1)',\
drawtext=fontfile='$FR':text='The fastest local AI engine. Period.':fontsize=44:fontcolor=0xaaaaaa:x=(w-text_w)/2:y=580:alpha='if(lt(t,1.0),(t-0.8)/0.4,1)',\
drawtext=fontfile='$FR':text='hand-tuned CUDA  •  single-file .fwb  •  open source':fontsize=30:fontcolor=0x666666:x=(w-text_w)/2:y=680" \
-c:v libx264 -pix_fmt yuv420p -crf 18 video/s1.mp4

# ---------- S2: built from scratch (5s) ----------
ffmpeg -y -f lavfi -i "color=c=black:s=${W}x${H}:d=5:r=25" -vf "\
drawtext=fontfile='$FB':text='BUILT FROM SCRATCH':fontsize=72:fontcolor=white:x=(w-text_w)/2:y=200:alpha='if(lt(t,0.4),t/0.4,1)',\
drawtext=fontfile='$FR':text='not a wrapper. not a fork. our own CUDA kernels,':fontsize=40:fontcolor=0xcccccc:x=(w-text_w)/2:y=360:alpha='if(lt(t,1.0),(t-0.6)/0.4,1)',\
drawtext=fontfile='$FR':text='hand-written PTX, .fwb model format, Rust engine.':fontsize=40:fontcolor=0xcccccc:x=(w-text_w)/2:y=430:alpha='if(lt(t,1.4),(t-1.0)/0.4,1)',\
drawtext=fontfile='$FR':text='open source — fork us on GitHub':fontsize=44:fontcolor=white:x=(w-text_w)/2:y=560:alpha='if(lt(t,2.2),(t-1.8)/0.4,1)',\
drawtext=fontfile='$FR':text='github.com/AMOGUStituls230/FireWeb':fontsize=36:fontcolor=0x999999:x=(w-text_w)/2:y=640:alpha='if(lt(t,2.6),(t-2.2)/0.4,1)'" \
-c:v libx264 -pix_fmt yuv420p -crf 18 video/s2.mp4

# ---------- S3: speed charts (9s) ----------
ffmpeg -y -f lavfi -i "color=c=black:s=${W}x${H}:d=9:r=25" -i $A/speed_bw.png -i $A/vram_bw.png -filter_complex "[1:v]scale=1500:-1,format=gray,eq=contrast=1.15[bw1];[2:v]scale=1500:-1,format=gray,eq=contrast=1.15[bw2];[0:v][bw1]overlay=(W-w)/2:140:enable='lt(t,4.5)'[v1];[v1][bw2]overlay=(W-w)/2:140:enable='gte(t,4.5)'[v2];[v2]drawtext=fontfile='$FB':text='SPEED - decode tok/s':fontsize=60:fontcolor=white:x=(w-text_w)/2:y=60:enable='lt(t,4.5)'[a1];[a1]drawtext=fontfile='$FR':text='1.18x Qwen3-4B   1.74x Ling-3.0  vs Ollama':fontsize=42:fontcolor=white:x=(w-text_w)/2:y=960:enable='lt(t,4.5)'[a2];[a2]drawtext=fontfile='$FR':text='up to 1.81x vs llama.cpp on MoE':fontsize=36:fontcolor=0xaaaaaa:x=(w-text_w)/2:y=960:enable='gte(t,4.5)'[a3];[a3]drawtext=fontfile='$FR':text='VRAM - peak usage':fontsize=60:fontcolor=white:x=(w-text_w)/2:y=60:enable='gte(t,4.5)'[vout]" -map "[vout]" -c:v libx264 -pix_fmt yuv420p -crf 18 video/s3.mp4

# ---------- S4: load time (5s) ----------
ffmpeg -y -f lavfi -i "color=c=black:s=${W}x${H}:d=5:r=25" -vf "\
drawtext=fontfile='$FB':text='MODEL LOAD- about 1 SECOND':fontsize=80:fontcolor=white:x=(w-text_w)/2:y=330,\
drawtext=fontfile='$FR':text='single .fwb file — weights, slabs and metadata in one container.':fontsize=38:fontcolor=0xcccccc:x=(w-text_w)/2:y=470,\
drawtext=fontfile='$FR':text='no sidecars. no repack. no wait.':fontsize=38:fontcolor=0x999999:x=(w-text_w)/2:y=540" \
-c:v libx264 -pix_fmt yuv420p -crf 18 video/s4.mp4

# ---------- S5: GUI (10s) ----------
ffmpeg -y -f lavfi -i "color=c=0x111111:s=${W}x${H}:d=10:r=25" -vf "\
drawbox=x=160:y=90:w=1600:h=900:c=0x333333:t=3,\
drawbox=x=160:y=90:w=300:h=900:c=0x333333:t=2:replace=0,\
drawtext=fontfile='$FR':text='FireWeb':fontsize=44:fontcolor=white:x=200:y=130,\
drawtext=fontfile='$FR':text='CHAT':fontsize=30:fontcolor=0xaaaaaa:x=200:y=230,\
drawtext=fontfile='$FR':text='AGENT':fontsize=30:fontcolor=0xaaaaaa:x=200:y=280,\
drawtext=fontfile='$FR':text='MCP':fontsize=30:fontcolor=0xaaaaaa:x=200:y=330,\
drawtext=fontfile='$FR':text='MODELS':fontsize=30:fontcolor=0xaaaaaa:x=200:y=380,\
drawtext=fontfile='$FR':text='SETTINGS':fontsize=30:fontcolor=0xaaaaaa:x=200:y=430,\
drawbox=x=500:y=140:w=1180:h=60:c=0x2a2a2a:t=fill,\
drawtext=fontfile='$FR':text='You- write a haiku about GPUs':fontsize=30:fontcolor=0xdddddd:x=530:y=158:enable='gte(t,1.5)',\
drawbox=x=500:y=230:w=1180:h=60:c=0x222222:t=fill,\
drawtext=fontfile='$FR':text='FireWeb- silicon dreams in parallel streams...':fontsize=30:fontcolor=white:x=530:y=248:enable='gte(t,3.0)',\
drawbox=x=500:y=320:w=1180:h=60:c=0x222222:t=fill,\
drawtext=fontfile='$FR':text='Agent- creating pong.html in workspace...':fontsize=30:fontcolor=white:x=530:y=338:enable='gte(t,5.0)',\
drawtext=fontfile='$FR':text='214 tok/s   •   4.8 GB VRAM':fontsize=32:fontcolor=0xaaaaaa:x=530:y=940,\
drawtext=fontfile='$FB':text='custom themes  •  own backgrounds  •  MCP  •  agent modes':fontsize=34:fontcolor=white:x=(w-text_w)/2:y=1030:enable='gte(t,7.0)',\
drawtext=fontfile='$FR':text='paste a HuggingFace link → Q4_K_M → .fwb, GGUF deleted. two clicks.':fontsize=30:fontcolor=0xaaaaaa:x=(w-text_w)/2:y=700:enable='gte(t,8.0)'" \
-c:v libx264 -pix_fmt yuv420p -crf 18 video/s5.mp4

# ---------- concat ----------
cat > video/list.txt <<L
file 's1.mp4'
file 's2.mp4'
file 's3.mp4'
file 's4.mp4'
file 's5.mp4'
L
ffmpeg -y -f concat -safe 0 -i video/list.txt -c copy video/noaudio.mp4

# ---------- audio: dark pad + whooshes + blips ----------
ffmpeg -y \
 -f lavfi -i "sine=frequency=55:duration=33" \
 -f lavfi -i "sine=frequency=82.4:duration=33" \
 -f lavfi -i "sine=frequency=110:duration=33" \
 -f lavfi -i "anoisesrc=color=pink:duration=33:amplitude=0.15" \
 -filter_complex "\
[0:a]volume=0.10[a1];[1:a]volume=0.07[a2];[2:a]volume=0.05[a3];\
[3:a]highpass=f=400,lowpass=f=4000,volume='0.5+0.5*sin(2*PI*t*0.4)':volume=0.10[wn];\
[a1][a2][a3][wn]amix=inputs=4:duration=longest,afade=t=in:st=0:d=1,afade=t=out:st=32:d=1,volume=0.8[a]" \
-map "[a]" -c:a aac -b:a 128k video/audio.m4a

ffmpeg -y -i video/noaudio.mp4 -i video/audio.m4a -c:v copy -c:a copy -shortest promo.mp4
ffmpeg -y -i promo.mp4 -vf "fps=12,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" promo.gif
ls -la promo.mp4 promo.gif video/
