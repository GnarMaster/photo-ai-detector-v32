# 내 PC에서 켜고 끄기 (Windows, 카드 불필요)

1. 이 repo를 받는다: `git clone https://github.com/GnarMaster/photo-ai-detector-v32.git`
2. `local_host\setup.cmd` 더블클릭 (처음 한 번, 모델 1.2GB + PyTorch 설치. Python 3.12와 Git 필요)
3. `local_host\start.cmd` → 몇십 초 뒤 `LIVE: https://….trycloudflare.com` 주소가 뜬다. 이 주소를 공유한다.
4. `local_host\stop.cmd` → 서버와 터널이 꺼진다.

- 켤 때마다 주소가 바뀐다. PC가 켜져 있고 인터넷이 연결돼 있어야 접속된다.
- 설치 위치는 `%USERPROFILE%\photo-ai-live`. 로그는 `.run\` 폴더.
- 인증이 없는 공개 주소이므로 쓰지 않을 때는 꼭 끈다.
