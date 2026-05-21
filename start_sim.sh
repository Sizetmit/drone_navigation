#!/usr/bin/env bash
# Запускает полный стек UAV навигации (Этапы 1–5).
#
# Воркфлоу:
#   1. ./start_sim.sh
#   2. Подождать ~25 с — PX4, DDS, SLAM, RViz инициализируются
#   3. Дрон автоматически взлетает и строит карту (окно [2] nav — логи SLAM)
#   4. Когда карта появится в RViz — нажать "2D Goal Pose" и кликнуть на карте
#   5. Дрон летит к цели по пути A* (пока не достигнет — зависает в воздухе)
#
# Окна tmux:
#   [0] px4   — PX4 SITL + Gazebo Classic
#   [1] dds   — MicroXRCE-DDS агент (UDP 8888)
#   [2] nav   — SLAM + A* планировщик (логи: карта, путь)
#   [3] rviz  — RViz2 (карта, TF, путь)
#   [4] fly   — mission_flight: взлёт + ожидание цели + полёт
#   [5] yolo  — YOLO детектор (только с --yolo)
#
# Использование:
#   ./start_sim.sh             — полный стек
#   ./start_sim.sh --yolo      — добавить YOLO детектор (окно 5)
#   ./start_sim.sh --slam-only — только SLAM без планировщика и полёта
#   ./start_sim.sh --no-rviz   — без RViz (экономит ресурсы)
#   ./start_sim.sh --attach    — подключиться к уже запущенному сеансуcla
#   ./start_sim.sh --kill      — остановить весь сеанс
#
# Управление tmux:
#   Ctrl-b + 0..5  — переключить окно
#   Ctrl-b + d     — отключиться (стек продолжает работать)
#   Ctrl-b + [     — режим прокрутки (q — выход)
#   В окне fly: Ctrl-c → ros2 run uav_nav mission_flight  (перезапуск)

set -euo pipefail

# ── Пути ─────────────────────────────────────────────────────────────────────
SESSION="uav"
PX4_DIR="$HOME/Navigation/PX4-Autopilot"
WS="$HOME/Navigation/ros2_ws"
ROS_SETUP="/opt/ros/humble/setup.bash"
WS_SETUP="$WS/install/setup.bash"
RVIZ_CONFIG="$WS/src/uav_nav/config/slam.rviz"

MODEL="iris_depth_camera"
WORLD_NAME="uav_diploma"
WORLD_FILE="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds/${WORLD_NAME}.world"
BUILD_DIR="$PX4_DIR/build/px4_sitl_default"

# ── Задержки (секунды от старта скрипта) ─────────────────────────────────────
# Это МИНИМАЛЬНЫЕ задержки до начала проверки готовности. После sleep ноды
# ждут реальный сигнал готовности (vehicle_status_v4 топик) через until-loop,
# а не запускаются по фиксированному таймеру. Раньше при медленном Gazebo
# (Gazebo > 15с) nav/rviz/fly стартовали до публикации топиков PX4 и
# не подхватывали данные. Теперь стек переживает медленный старт.
DELAY_DDS=8     # ждём Gazebo + PX4 (DDS-агент tolerant, может стартовать раньше)
DELAY_NAV=10    # потом ждём vehicle_status_v4
DELAY_RVIZ=10   # потом ждём vehicle_status_v4
DELAY_FLY=15    # потом ждём vehicle_status_v4
DELAY_YOLO=12   # потом ждём vehicle_status_v4

# ── Аргументы ─────────────────────────────────────────────────────────────────
SLAM_ONLY=0
USE_YOLO=0
NO_RVIZ=0
ATTACH_ONLY=0
KILL_ONLY=0

for arg in "$@"; do
    case $arg in
        --slam-only)  SLAM_ONLY=1   ;;
        --yolo)       USE_YOLO=1    ;;
        --no-rviz)    NO_RVIZ=1     ;;
        --attach)     ATTACH_ONLY=1 ;;
        --kill)       KILL_ONLY=1   ;;
    esac
done

# ── Быстрые действия ──────────────────────────────────────────────────────────
if [ $KILL_ONLY -eq 1 ]; then
    tmux kill-session -t "$SESSION" 2>/dev/null \
        && echo "Сеанс '$SESSION' остановлен." \
        || echo "Сеанс '$SESSION' не найден."
    pkill -f "gzserver|gzclient|px4 -d|MicroXRCEAgent" 2>/dev/null || true
    exit 0
fi

if [ $ATTACH_ONLY -eq 1 ]; then
    exec tmux attach-session -t "$SESSION"
fi

# ── Проверка зависимостей ─────────────────────────────────────────────────────
if ! command -v tmux &>/dev/null; then
    echo "Ошибка: tmux не установлен.  sudo apt install tmux"
    exit 1
fi
if ! command -v MicroXRCEAgent &>/dev/null; then
    echo "Ошибка: MicroXRCEAgent не найден в PATH."
    exit 1
fi
if [ ! -f "$WS_SETUP" ]; then
    echo "Ошибка: $WS_SETUP не найден. Собери пакет:"
    echo "  cd $WS && colcon build --packages-select uav_nav"
    exit 1
fi

# ── Перезапуск существующего сеанса ───────────────────────────────────────────
if tmux has-session -t "$SESSION" 2>/dev/null; then
    read -r -p "Сеанс '$SESSION' уже запущен. Перезапустить? [y/N] " ans
    [[ "$ans" =~ ^[Yy]$ ]] || { tmux attach-session -t "$SESSION"; exit 0; }
    tmux kill-session -t "$SESSION"
    pkill -9 -f "gzserver|gzclient|px4 -d" 2>/dev/null || true
    sleep 1
fi

# ── Вспомогательные функции ───────────────────────────────────────────────────
send() {
    tmux send-keys -t "$SESSION:$1" "$2" Enter
}

# ── [0] PX4 + Gazebo ──────────────────────────────────────────────────────────
tmux new-session -d -s "$SESSION" -n "px4"

send "px4" "\
pkill -9 -f 'gzserver|gzclient|px4 -d' 2>/dev/null || true && sleep 1 && \
source /usr/share/gazebo-11/setup.sh && \
source '$PX4_DIR/Tools/simulation/gazebo-classic/setup_gazebo.bash' '$PX4_DIR' '$BUILD_DIR' 2>/dev/null && \
export GAZEBO_PLUGIN_PATH=\"\$GAZEBO_PLUGIN_PATH:$BUILD_DIR/build_gazebo-classic\" && \
export GAZEBO_MODEL_PATH=\"\$GAZEBO_MODEL_PATH:$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/models\" && \
export LD_LIBRARY_PATH=\"\$LD_LIBRARY_PATH:$BUILD_DIR/build_gazebo-classic\" && \
export PX4_SIM_MODEL='gazebo-classic_$MODEL' && \
gazebo --verbose -s libgazebo_ros_init.so -s libgazebo_ros_factory.so '$WORLD_FILE' & \
sleep 5 && mkdir -p '$BUILD_DIR/rootfs' && cd '$BUILD_DIR/rootfs' && \
'$BUILD_DIR/bin/px4' '$BUILD_DIR/etc'"

# ── [1] MicroXRCE-DDS ─────────────────────────────────────────────────────────
tmux new-window -t "$SESSION" -n "dds"
send "dds" "sleep $DELAY_DDS && MicroXRCEAgent udp4 -p 8888"

# ── [2] ROS2 навигационный стек ───────────────────────────────────────────────
tmux new-window -t "$SESSION" -n "nav"
if [ $SLAM_ONLY -eq 1 ]; then
    LAUNCH_CMD="ros2 launch uav_nav slam.launch.py"
else
    LAUNCH_CMD="ros2 launch uav_nav nav.launch.py"
fi

send "nav" "\
sleep $DELAY_NAV && \
source '$ROS_SETUP' && source '$WS_SETUP' && \
echo '[nav] Жду готовности PX4 (vehicle_status_v4)...' && \
until ros2 topic list 2>/dev/null | grep -q '/fmu/out/vehicle_status_v4'; do sleep 1; done && \
echo '[nav] PX4 готов, запуск $LAUNCH_CMD' && \
$LAUNCH_CMD"

# ── [3] RViz2 ─────────────────────────────────────────────────────────────────
if [ $NO_RVIZ -eq 0 ]; then
    tmux new-window -t "$SESSION" -n "rviz"
    send "rviz" "\
sleep $DELAY_RVIZ && \
source '$ROS_SETUP' && source '$WS_SETUP' && \
echo '[rviz] Жду готовности PX4 (vehicle_status_v4)...' && \
until ros2 topic list 2>/dev/null | grep -q '/fmu/out/vehicle_status_v4'; do sleep 1; done && \
echo '[rviz] PX4 готов, запуск RViz' && \
rviz2 -d '$RVIZ_CONFIG'"
fi

# ── [4] mission_flight (автозапуск) ───────────────────────────────────────────
tmux new-window -t "$SESSION" -n "fly"

if [ $SLAM_ONLY -eq 0 ]; then
    send "fly" "\
source '$ROS_SETUP' && source '$WS_SETUP' && \
echo '' && \
echo '╔══════════════════════════════════════════════════════╗' && \
echo '║  [fly] UAV Mission Flight                            ║' && \
echo '║                                                      ║' && \
echo '║  Стек запустится через ~${DELAY_FLY} с.                    ║' && \
echo '║                                                      ║' && \
echo '║  Воркфлоу:                                           ║' && \
echo '║    1. Дрон взлетает автоматически (~25 с)            ║' && \
echo '║    2. Строится карта в RViz (окно [2])               ║' && \
echo '║    3. Нажми \"2D Goal Pose\" → клик на карте           ║' && \
echo '║    4. Дрон летит к цели                              ║' && \
echo '║                                                      ║' && \
echo '║  Окна: [0]px4 [1]dds [2]nav [3]rviz [4]fly          ║' && \
echo '║  Ctrl-b+d — отключиться не останавливая стек         ║' && \
echo '╚══════════════════════════════════════════════════════╝' && \
echo '' && \
sleep $DELAY_FLY && \
echo '[fly] Жду готовности PX4 (топик vehicle_status)...' && \
until ros2 topic list 2>/dev/null | grep -q '/fmu/out/vehicle_status_v4'; do sleep 1; done && \
echo '[fly] PX4 готов, запуск mission_flight' && \
ros2 run uav_nav mission_flight"
else
    # slam-only: интерактивный терминал для ручного запуска
    send "fly" "\
source '$ROS_SETUP' && source '$WS_SETUP' && \
echo '' && \
echo '  [fly] Режим --slam-only.' && \
echo '  Полёт не запущен. Запусти вручную:' && \
echo '    ros2 run uav_nav square_flight    # тест движения' && \
echo '    ros2 run uav_nav mission_flight   # A* миссия' && \
echo ''"
fi

# ── [5] YOLO детектор (опционально) ───────────────────────────────────────────
if [ $USE_YOLO -eq 1 ]; then
    tmux new-window -t "$SESSION" -n "yolo"
    send "yolo" "\
sleep $DELAY_YOLO && \
source '$ROS_SETUP' && source '$WS_SETUP' && \
echo '[yolo] Жду готовности PX4 (vehicle_status_v4)...' && \
until ros2 topic list 2>/dev/null | grep -q '/fmu/out/vehicle_status_v4'; do sleep 1; done && \
echo '[yolo] PX4 готов, запуск YOLO детектора' && \
ros2 run uav_nav yolo_detector"
fi

# ── Подключение ───────────────────────────────────────────────────────────────
tmux select-window -t "$SESSION:fly"

echo ""
echo "  Сеанс '$SESSION' запущен."
if [ $USE_YOLO -eq 1 ]; then
    echo "  [0]px4  [1]dds  [2]nav  [3]rviz  [4]fly  [5]yolo"
else
    echo "  [0]px4  [1]dds  [2]nav  [3]rviz  [4]fly"
fi
echo ""
echo "  Таймлайн:"
echo "    ~${DELAY_NAV} с  — SLAM + планировщик запускаются"
echo "    ~${DELAY_FLY} с  — дрон начинает взлёт"
echo "    +10–20 с  — карта готова в RViz"
echo "    → нажать '2D Goal Pose' и кликнуть на карте"
echo "    → дрон полетит к цели"
echo ""
echo "  Ctrl-b + 0..4   — переключить окно"
echo "  Ctrl-b + d      — отключиться (стек работает фоном)"
echo "  ./start_sim.sh --kill  — остановить всё"
echo ""

exec tmux attach-session -t "$SESSION"
