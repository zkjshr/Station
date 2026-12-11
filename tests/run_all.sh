#!/bin/sh
# Usage: sh tests/run_all.sh
GODOT_BIN="${GODOT_BIN:-/Applications/Godot.app/Contents/MacOS/Godot}"
cd "$(dirname "$0")/.."
set -e
"$GODOT_BIN" --headless --import --path . > /dev/null 2>&1 || true
for t in test_station_builder test_station_scene_integration test_scene_contract test_natural_evac test_exit_queue_counts test_bim_generated_layout test_g12_real_ifc_layout test_sign_visibility test_sign_seeking test_station_sign_behavior test_compliance test_evac_smoke test_semantic_registry test_station_semantics test_ifc_semantics test_rpc_scene_plane test_episode_plane test_central_dispatch test_journey_scene test_journey_tools test_journey_config test_ped_debug_panel; do
    echo "== $t =="
    out=$("$GODOT_BIN" --headless --path . --script "tests/$t.gd" 2>&1) || { echo "$out"; exit 1; }
    echo "$out"
    if echo "$out" | grep -q "SCRIPT ERROR"; then
        echo "FAILED: SCRIPT ERROR in $t"
        exit 1
    fi
done
echo "ALL TESTS PASSED"
