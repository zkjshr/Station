extends SceneTree

func _initialize() -> void:
	var scene: Node = load("res://stages/station/station_train.tscn").instantiate()
	var hud: DemoHUD = scene.get_node("DemoHUD")
	hud.autostart_cohort = false
	hud.headless_ui = true
	root.add_child(scene)
	var nav_map := root.get_world_3d().navigation_map
	while NavigationServer3D.map_get_iteration_id(nav_map) < 2:
		await physics_frame
	if hud._population_spin == null:
		push_error("CHECK FAILED: population SpinBox must exist")
		quit(1)
		return
	if int(hud._population_spin.value) != 500:
		push_error("CHECK FAILED: default population must be 500")
		quit(1)
		return
	hud._population_spin.value = 37
	hud._seed_spin.value = 123
	hud._hot_block_option.select(5)
	hud._apply_population()
	var manager: CrowdManager = scene.get_node("CrowdManager")
	if manager.alive_count == 37 and manager.max_pedestrians == 37 and manager.spawn_total == 37 \
			and manager.seed == 123 and manager.hot_block_override == 5:
		print("PASS test_demo_hud_population")
		quit(0)
	else:
		push_error("CHECK FAILED: population control must rebuild the requested cohort")
		quit(1)
