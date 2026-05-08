#!/bin/bash
# Прогон всех 6 тестов 3 раза подряд для baseline-метрик

TESTS=(test1_basic test2_obstacles test3_corridor 
       test4_full_route test5_stress_zigzag test6_repeatability)

# Функция возврата + ожидание стабилизации
return_to_start() {
    echo "  → возврат в (0, 0, 2.3)..."
    ros2 run uav_nav waypoint_publisher \
        --x 0.0 --y 0.0 --z 2.3 \
        --timeout 60 2>&1 | grep -E "(достигнута|таймаут)"
    
    echo "  → стабилизация 15с..."
    sleep 15
    
    # Реальная позиция дрона
    POS=$(timeout 3 ros2 topic echo /fmu/out/vehicle_local_position_v1 \
        --once 2>/dev/null | grep -E "^(x|y):" | head -2 | tr '\n' ' ')
    echo "  → позиция: $POS"
}

for run_num in 1 2 3; do
    echo ""
    echo "##########################################"
    echo "###  ПРОГОН $run_num из 3"
    echo "##########################################"
    
    for t in "${TESTS[@]}"; do
        echo ""
        echo "=== [$run_num] $t ==="
        ros2 run uav_nav waypoint_publisher \
            --file ~/Navigation/missions/${t}.yaml \
            --timeout 90
        
        return_to_start
    done
    
    echo ""
    echo "Прогон $run_num завершён"
    
    if [ "$run_num" -lt 3 ]; then
        echo "Длинная пауза перед следующим прогоном (45с)..."
        sleep 45
    fi
done

echo ""
echo "ВСЕ 3 ПРОГОНА ЗАВЕРШЕНЫ"
ls -la ~/Navigation/test_data/ | tail -20
