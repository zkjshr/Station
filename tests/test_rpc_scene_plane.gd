extends SceneTree

var _failed := false
var _client := RpcTestClient.new()

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: %s" % msg)

func _sign(scene: Node, sign_id: String) -> EvacSign:
	return scene.get_node("StationBuilder/%s" % sign_id)

func _initialize() -> void:
	await process_frame  # WorldRPC autoload binds the port here
	var scene: Node = load("res://stages/station/station.tscn").instantiate()
	root.add_child(scene)
	await process_frame  # StationSemantics registers sign_1..4

	_client.connect_to(SimParams.RPC_PORT)
	_check(await _client.poll_connected(self), "client connected to WorldRPC")

	# set_property changes a sign's target_exit.
	_client.send_request({"id": 1, "method": "set_property", "params": {"id": "sign_1", "key": "target_exit", "value": "exit_east"}})
	var r1: Dictionary = await _client.await_response(self)
	_check(r1.get("result", {}).get("ok", false) == true, "set_property returns ok")
	_check(_sign(scene, "sign_1").target_exit == "exit_east", "sign target_exit changed")

	# set_transform moves a node.
	_client.send_request({"id": 2, "method": "set_transform", "params": {"id": "sign_1", "pos": [5, 0, 5], "rot": [0, 0, 0]}})
	var r2: Dictionary = await _client.await_response(self)
	_check(r2.get("result", {}).get("ok", false) == true, "set_transform returns ok")
	_check(_sign(scene, "sign_1").position == Vector3(5, 0, 5), "sign moved")

	# unknown / deferred methods return an error.
	_client.send_request({"id": 3, "method": "spawn", "params": {}})
	var r3: Dictionary = await _client.await_response(self)
	_check(String(r3.get("error", "")) != "", "spawn returns not-implemented error")

	# Task 3: episode plane now answers reset with an observation.
	_client.send_request({"id": 4, "method": "reset", "params": {"seed": 1}})
	var r4: Dictionary = await _client.await_response(self)
	_check(r4.get("result", {}).has("obs"), "reset returns obs (episode plane, Task 3)")

	if _failed:
		quit(1)
	else:
		print("PASS test_rpc_scene_plane")
		quit(0)
