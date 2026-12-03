@echo off
rem Low-end profile: 4 cores / 8 threads, 8 GB card, 32 GB of RAM (measured on an i7-4790 and an RX 7600).
rem Usage: scripts\play-low-end.cmd "C:\path\to\your\game.exe"
setlocal
if "%~1"=="" (
  echo Usage: %~nx0 "path to your own copy of the game executable"
  exit /b 1
)
if not exist "%~1" (
  echo Not found: "%~1"
  exit /b 1
)
set "GAME=%~f1"
set "VICTORY_GAME_DIR=%~dp1."
if not defined VICTORY_CACHE_DIR set "VICTORY_CACHE_DIR=%LOCALAPPDATA%\victory\cache"
rem Mouse and keyboard, if there is a bindings.ini here (see bindings.example.txt).
if exist "%~dp0bindings.ini" set "VICTORY_MNK_BINDINGS=%~dp0bindings.ini"
cd /d "%~dp0..\target\release" || exit /b 1
set "VICTORY_LOG=info"
rem A window that fits a 1080p monitor; the picture is 1920x1080.
set "VICTORY_WINDOW_MAX=1600x900"
rem AMD FidelityFX DLLs (upscaler and frame generation), which you supply, beside victory.exe.
set "VICTORY_FIDELITYFX_DIR=%CD%"
set "VICTORY_RT_MISS=1"
set "VICTORY_PORT_CONSTANTS=0"
set "VICTORY_THIN=1"
set "VICTORY_PORT_GUARD=1"
set "VICTORY_PORT_JOURNAL=1"
set "VICTORY_CARD_TOUCHED=1"
set "VICTORY_MEMORY_CARD_MB=512"
set "VICTORY_FSR_PC=1"
set "VICTORY_FIDELITYFX_FRAMEGEN=1"
set "VICTORY_PIPELINE_BOOK=1"
set "VICTORY_DISPLAY_MODE=1920x1080"
set "VICTORY_TEXTURE_NO_WAIT=0"
set "VICTORY_RELAY=2"
set "VICTORY_WIDE_BACK=1"
set "VICTORY_CARD_REHASH_RUNS=1"
set "VICTORY_JOIN_COPIES=1"
set "VICTORY_RELAY_COPY=1"
set "VICTORY_CARD_STEPS=2"
set "VICTORY_CARD_AWAKE=1"
set "VICTORY_SHOW_AFTER=1"
set "VICTORY_UPLOAD_AHEAD=1"
set "VICTORY_TEXTURE_MAX=1024"
set "VICTORY_LOW_EARLY_MB=0"
set "VICTORY_THIN_THREADS=6"
set "VICTORY_UNDER_THREADS=6"
set "VICTORY_LAND_THREADS=4"
set "VICTORY_MAP_THREADS=1"
set "VICTORY_PIPELINE_WORKERS=2"
set "VICTORY_PIPELINE_LOWEST=1"
set "VICTORY_CARD_COMPARE_EVERY=20"
set "VICTORY_TEXTURE_ROOM_PERCENT=65"
set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1700"
set "VICTORY_WC_NO_BACK=1"
set "VICTORY_WC_NO_BACK_MIN_KB=1024"
set "VICTORY_INDIRECT_ORDER=0"
set "VICTORY_KEPT_SWEEP=8"
set "VICTORY_INDIRECT_REST=0"
set "VICTORY_HELPER_PRIORITY=1"
set "VICTORY_TITLE_PRIORITY_MAX=0"
set "VICTORY_SUBMIT_FRAMES=2"
set "VICTORY_KEEP_SHOWN=2"
set "VICTORY_TEXTURE_AWAY_MS=10000"
set "VICTORY_LAND_SKIP=1"
set "VICTORY_CARD_BUFFERS_MIN_KB=64"
set "VICTORY_KEEP_FREED=1"
rem AMD cards: the driver keeps the command memory of lists in flight in a 2 GB aperture segment;
rem with 160 lists in the air it stays at 77-88%, and with the back-off from 80% every send waits
rem for the card (RX 6600: 6.3 fps). 96 lists and the back-off from 92%: 10.3-11.1 fps, peak 1.82-1.88 GB.
set "VICTORY_LATE_WAIT_LISTS=96"
set "VICTORY_SEGMENT_TIGHT=92"
set "VICTORY_BURY_LAG=64"
set "VICTORY_SNAPSHOT_POOL=32"
set "VICTORY_SEND_BAR=0"
set "VICTORY_PLACED_ORDER=1"
set "VICTORY_FETCH_CHECK=1"
set "VICTORY_WIDE_SPIN=100"
set "VICTORY_INDIRECT_WINDOW=1"
set "VICTORY_INDIRECT_BATCH=2"
set "VICTORY_JOIN_PARTS=16"
set "VICTORY_JOIN_LISTS=96"
set "VICTORY_TEXTURE_STAGE_MS=8"
set "VICTORY_FPS=1"
set "VICTORY_AMBIENT=estimate:1:0.06"
set "VICTORY_AMBIENT_OUTSIDE=1:0.16"
set "VICTORY_AMBIENT_KEY=0.2:8:room:air:geo"
set "VICTORY_AMBIENT_AIR=0.5"
victory.exe run "%GAME%" --console series-s --execute 1> run.out.log 2> run.err.log
set "CODE=%errorlevel%"
echo Exit code: %CODE%
exit /b %CODE%
