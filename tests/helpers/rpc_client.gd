class_name RpcTestClient extends RefCounted
## In-process NDJSON client for testing the WorldRPC server without Python.

var peer := StreamPeerTCP.new()
var _buf := ""

func connect_to(port: int) -> bool:
	return peer.connect_to_host("127.0.0.1", port) == OK

func poll_connected(tree: SceneTree, max_frames: int = 120) -> bool:
	for i in max_frames:
		peer.poll()
		if peer.get_status() == StreamPeerTCP.STATUS_CONNECTED:
			return true
		await tree.process_frame
	return false

func send_request(obj: Dictionary) -> void:
	peer.put_data((JSON.stringify(obj) + "\n").to_utf8_buffer())

## Pump physics frames while waiting so async episode steps can advance.
func await_response(tree: SceneTree, max_frames: int = 600) -> Dictionary:
	for i in max_frames:
		peer.poll()
		var avail := peer.get_available_bytes()
		if avail > 0:
			_buf += peer.get_utf8_string(avail)
			var idx := _buf.find("\n")
			if idx >= 0:
				var line := _buf.substr(0, idx)
				_buf = _buf.substr(idx + 1)
				return JSON.parse_string(line)
		await tree.physics_frame
	return {}
